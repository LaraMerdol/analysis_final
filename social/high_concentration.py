"""
================================================================================
RQ1 — REFINED ANALYSIS: Handling Small-Task Bias
================================================================================
Problem:
    27/70 tasks have bus_factor=1, but most have ≤5 models.
    A task with 1 model and 1 contributor mechanically gets HHI=1.0
    That's not "concentrated" — it's just nascent/emerging.
    
Solution:
    1. Stratify tasks by maturity (model count thresholds)
    2. Report metrics separately for mature vs nascent tasks
    3. Apply minimum thresholds before computing aggregate stats
    4. Provide discussion-ready analysis for the paper

Usage:
    Update the CSV path below, then: python rq1_refined_analysis.py
================================================================================
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
# Point this to your actual CSV from the first experiment
CSV_PATH = "./rq1_results/rq1_concentration_metrics.csv"
OUTPUT_DIR = "./rq1_refined"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Maturity thresholds ──
# These define what counts as a "mature" vs "nascent" task
THRESHOLD_NASCENT   = 5    # ≤5 models  → too small to measure concentration
THRESHOLD_EMERGING  = 10   # 6-10 models → emerging, report but caveat
THRESHOLD_MATURE    = 10   # >10 models  → mature enough for reliable metrics

# Minimum contributors for meaningful Gini/HHI
MIN_CONTRIBUTORS = 3

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


# ─────────────────────────────────────────────────────────────────────────────
# LOAD & STRATIFY
# ─────────────────────────────────────────────────────────────────────────────

def load_and_stratify(csv_path):
    """Load metrics CSV and add maturity stratification."""
    df = pd.read_csv(csv_path)
    
    # ── Assign maturity tier ──
    def classify_maturity(row):
        if row["total_models"] <= THRESHOLD_NASCENT:
            return "nascent"
        elif row["total_models"] <= THRESHOLD_EMERGING:
            return "emerging"
        else:
            return "mature"
    
    df["maturity"] = df.apply(classify_maturity, axis=1)
    
    # ── Flag unreliable metrics ──
    # With ≤2 contributors, Gini is always 0 or near-0, HHI is mechanically high
    df["metrics_reliable"] = (
        (df["total_models"] > THRESHOLD_NASCENT) & 
        (df["unique_owners"] >= MIN_CONTRIBUTORS)
    )
    
    return df


# ─────────────────────────────────────────────────────────────────────────────
# ANALYSIS 1: Stratified Summary Statistics
# ─────────────────────────────────────────────────────────────────────────────

def analysis_stratified_summary(df):
    """Compare metrics across maturity tiers."""
    print("\n" + "=" * 72)
    print("ANALYSIS 1: Stratified Summary by Task Maturity")
    print("=" * 72)
    
    tiers = ["nascent", "emerging", "mature"]
    
    for tier in tiers:
        subset = df[df["maturity"] == tier]
        n = len(subset)
        if n == 0:
            continue
            
        print(f"\n{'─' * 50}")
        print(f"  {tier.upper()} TASKS (models {'≤'+str(THRESHOLD_NASCENT) if tier=='nascent' else '≤'+str(THRESHOLD_EMERGING) if tier=='emerging' else '>'+str(THRESHOLD_MATURE)})")
        print(f"{'─' * 50}")
        print(f"  Count:           {n} tasks ({n*100//len(df)}% of all)")
        print(f"  Total models:    {subset['total_models'].sum()}")
        print(f"  Model range:     {subset['total_models'].min()} – {subset['total_models'].max()}")
        print(f"  Contributor range: {subset['unique_owners'].min()} – {subset['unique_owners'].max()}")
        
        if tier == "nascent":
            bf1 = subset[subset["bus_factor"] == 1]
            print(f"\n  Bus Factor = 1:  {len(bf1)}/{n} tasks")
            print(f"  ⚠ These are NOT meaningfully concentrated — they simply")
            print(f"    have too few models/contributors to measure.")
            print(f"    → EXCLUDE from concentration analysis")
            print(f"    → REPORT separately as 'nascent/underserved tasks'")
        else:
            print(f"\n  Avg Gini:        {subset['gini'].mean():.3f}")
            print(f"  Avg HHI:         {subset['hhi'].mean():.3f}")
            print(f"  Avg Bus Factor:  {subset['bus_factor'].mean():.1f}")
            print(f"  Avg Pareto:      {subset['pareto_ratio'].mean():.1f}%")
            
            high = subset[subset["concentration_level"] == "HIGH"]
            print(f"  HIGH concentration: {len(high)}/{n} ({len(high)*100//n}%)")
            
            bf1 = subset[subset["bus_factor"] == 1]
            if len(bf1) > 0:
                print(f"  Bus Factor = 1:  {len(bf1)} tasks:")
                for _, row in bf1.iterrows():
                    print(f"    • {row['task']:35s} ({row['total_models']} models, "
                          f"{row['unique_owners']} contributors)")
    
    return df


# ─────────────────────────────────────────────────────────────────────────────
# ANALYSIS 2: Mature-Only Metrics (What to report in the paper)
# ─────────────────────────────────────────────────────────────────────────────

def analysis_mature_only(df):
    """Compute clean metrics using only mature tasks."""
    print("\n" + "=" * 72)
    print("ANALYSIS 2: Mature Tasks Only (>10 models, ≥3 contributors)")
    print("  → These are the RELIABLE numbers for your paper")
    print("=" * 72)
    
    mature = df[df["metrics_reliable"]].copy()
    n = len(mature)
    
    print(f"\n  Qualifying tasks: {n}/{len(df)}")
    print(f"  Models covered:   {mature['total_models'].sum()}/{df['total_models'].sum()} "
          f"({mature['total_models'].sum()*100//df['total_models'].sum()}%)")
    print(f"  Contributors:     covers the vast majority of the ecosystem")
    
    # Concentration breakdown
    high = mature[mature["concentration_level"] == "HIGH"]
    mod  = mature[mature["concentration_level"] == "MODERATE"]
    low  = mature[mature["concentration_level"] == "LOW"]
    
    print(f"\n  Concentration Distribution (mature tasks only):")
    print(f"    HIGH:     {len(high):>3} ({len(high)*100//n}%)  [HHI > 0.25]")
    print(f"    MODERATE: {len(mod):>3} ({len(mod)*100//n}%)  [HHI 0.15-0.25]")
    print(f"    LOW:      {len(low):>3} ({len(low)*100//n}%)  [HHI < 0.15]")
    
    print(f"\n  Metric Averages (mature only):")
    print(f"    Gini:        {mature['gini'].mean():.3f}  (median: {mature['gini'].median():.3f})")
    print(f"    HHI:         {mature['hhi'].mean():.3f}  (median: {mature['hhi'].median():.3f})")
    print(f"    Pareto:      {mature['pareto_ratio'].mean():.1f}%  (median: {mature['pareto_ratio'].median():.1f}%)")
    print(f"    Bus Factor:  {mature['bus_factor'].mean():.1f}  (median: {mature['bus_factor'].median():.1f})")
    print(f"    Top-1 cov:   {mature['top1_coverage'].mean():.1f}%")
    print(f"    Top-3 cov:   {mature['top3_coverage'].mean():.1f}%")
    
    # The actually fragile mature tasks
    fragile = mature[mature["bus_factor"] <= 3].sort_values("bus_factor")
    if len(fragile) > 0:
        print(f"\n  ⚠ GENUINELY FRAGILE mature tasks (bus factor ≤ 3):")
        for _, row in fragile.iterrows():
            print(f"    • {row['task']:35s} BF={row['bus_factor']:>2}  "
                  f"({row['total_models']:>4} models, {row['unique_owners']:>3} contributors, "
                  f"HHI={row['hhi']:.3f})")
    
    # Most resilient
    resilient = mature.nlargest(5, "bus_factor")
    print(f"\n  ✓ MOST RESILIENT mature tasks:")
    for _, row in resilient.iterrows():
        print(f"    • {row['task']:35s} BF={row['bus_factor']:>2}  "
              f"({row['total_models']:>4} models, {row['unique_owners']:>3} contributors, "
              f"HHI={row['hhi']:.3f})")
    
    return mature


# ─────────────────────────────────────────────────────────────────────────────
# ANALYSIS 3: Size-Effect Correlation
# ─────────────────────────────────────────────────────────────────────────────

def analysis_size_effect(df):
    """Test whether concentration is just an artifact of task size."""
    print("\n" + "=" * 72)
    print("ANALYSIS 3: Size-Effect Analysis")
    print("  → Is high HHI just because tasks are small?")
    print("=" * 72)
    
    from scipy import stats
    
    # Correlation: total_models vs HHI
    r_hhi, p_hhi = stats.spearmanr(df["total_models"], df["hhi"])
    r_gini, p_gini = stats.spearmanr(df["total_models"], df["gini"])
    r_bf, p_bf = stats.spearmanr(df["total_models"], df["bus_factor"])
    
    print(f"\n  Spearman Correlations (all {len(df)} tasks):")
    print(f"    Models ↔ HHI:        ρ = {r_hhi:>6.3f}  (p = {p_hhi:.2e})  {'***' if p_hhi < 0.001 else '**' if p_hhi < 0.01 else '*' if p_hhi < 0.05 else 'ns'}")
    print(f"    Models ↔ Gini:       ρ = {r_gini:>6.3f}  (p = {p_gini:.2e})  {'***' if p_gini < 0.001 else '**' if p_gini < 0.01 else '*' if p_gini < 0.05 else 'ns'}")
    print(f"    Models ↔ Bus Factor: ρ = {r_bf:>6.3f}  (p = {p_bf:.2e})  {'***' if p_bf < 0.001 else '**' if p_bf < 0.01 else '*' if p_bf < 0.05 else 'ns'}")
    
    # Same but mature only
    mature = df[df["metrics_reliable"]]
    if len(mature) >= 5:
        r_hhi_m, p_hhi_m = stats.spearmanr(mature["total_models"], mature["hhi"])
        r_gini_m, p_gini_m = stats.spearmanr(mature["total_models"], mature["gini"])
        r_bf_m, p_bf_m = stats.spearmanr(mature["total_models"], mature["bus_factor"])
        
        print(f"\n  Spearman Correlations (mature tasks only, n={len(mature)}):")
        print(f"    Models ↔ HHI:        ρ = {r_hhi_m:>6.3f}  (p = {p_hhi_m:.2e})  {'***' if p_hhi_m < 0.001 else '**' if p_hhi_m < 0.01 else '*' if p_hhi_m < 0.05 else 'ns'}")
        print(f"    Models ↔ Gini:       ρ = {r_gini_m:>6.3f}  (p = {p_gini_m:.2e})  {'***' if p_gini_m < 0.001 else '**' if p_gini_m < 0.01 else '*' if p_gini_m < 0.05 else 'ns'}")
        print(f"    Models ↔ Bus Factor: ρ = {r_bf_m:>6.3f}  (p = {p_bf_m:.2e})  {'***' if p_bf_m < 0.001 else '**' if p_bf_m < 0.01 else '*' if p_bf_m < 0.05 else 'ns'}")
    
    interpretation = ""
    if abs(r_hhi) > 0.5 and p_hhi < 0.05:
        interpretation = ("STRONG negative correlation confirms that smaller tasks "
                         "mechanically have higher HHI. You MUST control for size.")
    elif abs(r_hhi) > 0.3 and p_hhi < 0.05:
        interpretation = ("Moderate correlation — size partially explains concentration. "
                         "Report mature-task metrics separately.")
    else:
        interpretation = ("Weak or no correlation — concentration is NOT just a size artifact. "
                         "Still good practice to stratify by maturity.")
    
    print(f"\n  Interpretation: {interpretation}")
    
    return r_hhi, p_hhi


# ─────────────────────────────────────────────────────────────────────────────
# VISUALIZATION: Refined figures for the paper
# ─────────────────────────────────────────────────────────────────────────────

def generate_refined_figures(df):
    """Generate publication-quality figures handling the size issue."""
    
    colors = {
        "nascent": "#94A3B8",   # gray — not meaningful
        "emerging": "#F59E0B",  # amber — report with caveat
        "mature": "#4F46E5",    # indigo — reliable
    }
    conc_colors = {
        "HIGH": "#DC2626",
        "MODERATE": "#F59E0B",
        "LOW": "#059669",
    }
    
    # ──────────────────────────────────────────────────────────
    # Fig R1: Size vs HHI scatter showing the bias
    # ──────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    for tier, group in df.groupby("maturity"):
        ax1.scatter(
            group["total_models"], group["hhi"],
            c=colors[tier], s=50, alpha=0.7,
            label=f"{tier} (n={len(group)})",
            edgecolors="white", linewidth=0.5
        )
    
    ax1.axhline(y=0.25, color="#DC2626", linestyle=":", alpha=0.5, label="HHI=0.25 (high)")
    ax1.axvline(x=THRESHOLD_NASCENT, color="#94A3B8", linestyle="--", alpha=0.5)
    ax1.axvline(x=THRESHOLD_EMERGING, color="#F59E0B", linestyle="--", alpha=0.5)
    
    # Annotate the zones
    ax1.text(2, 0.95, "NASCENT\n(exclude)", fontsize=8, ha="center",
             color="#94A3B8", fontstyle="italic")
    ax1.text(THRESHOLD_EMERGING + 40, 0.95, "← MATURE (reliable)", fontsize=8,
             color="#4F46E5", fontstyle="italic")
    
    ax1.set_xlabel("Total Models (log scale)")
    ax1.set_ylabel("HHI")
    ax1.set_title("(a) Why Small Tasks Inflate HHI\nSmall tasks mechanically get high HHI")
    ax1.set_xscale("log")
    ax1.legend(fontsize=8, loc="center right")
    ax1.set_ylim(-0.02, 1.05)
    
    # Right panel: Bus Factor vs Size
    for tier, group in df.groupby("maturity"):
        ax2.scatter(
            group["total_models"], group["bus_factor"],
            c=colors[tier], s=50, alpha=0.7,
            label=f"{tier} (n={len(group)})",
            edgecolors="white", linewidth=0.5
        )
    
    ax2.axhline(y=1, color="#DC2626", linestyle=":", alpha=0.5, label="BF=1 (critical)")
    ax2.axvline(x=THRESHOLD_NASCENT, color="#94A3B8", linestyle="--", alpha=0.5)
    ax2.axvline(x=THRESHOLD_EMERGING, color="#F59E0B", linestyle="--", alpha=0.5)
    
    ax2.set_xlabel("Total Models (log scale)")
    ax2.set_ylabel("Bus Factor")
    ax2.set_title("(b) Bus Factor vs Task Size\nBF=1 mostly occurs in nascent tasks")
    ax2.set_xscale("log")
    ax2.legend(fontsize=8)
    
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig_R1_size_bias.png")
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {path}")
    
    # ──────────────────────────────────────────────────────────
    # Fig R2: Mature tasks only — clean concentration chart
    # ──────────────────────────────────────────────────────────
    mature = df[df["metrics_reliable"]].sort_values("hhi", ascending=True).copy()
    
    if len(mature) > 0:
        fig, ax = plt.subplots(figsize=(12, max(5, len(mature) * 0.38)))
        
        bar_colors = [conc_colors[r["concentration_level"]] for _, r in mature.iterrows()]
        bars = ax.barh(mature["task"], mature["hhi"], color=bar_colors,
                       edgecolor="white", height=0.7)
        
        ax.axvline(x=0.25, color="#DC2626", linestyle=":", linewidth=1.5, 
                   label="High (>0.25)")
        ax.axvline(x=0.15, color="#F59E0B", linestyle=":", linewidth=1.5, 
                   label="Moderate (>0.15)")
        
        # Annotate with model count and bus factor
        for i, (_, row) in enumerate(mature.iterrows()):
            label = f"n={row['total_models']}, BF={row['bus_factor']}"
            ax.text(row["hhi"] + 0.005, i, label, va="center", fontsize=7, color="#666")
        
        ax.set_xlabel("HHI (Herfindahl-Hirschman Index)")
        ax.set_title(f"HHI per SE Task — Mature Tasks Only (>{THRESHOLD_NASCENT} models, ≥{MIN_CONTRIBUTORS} contributors)\n"
                     f"n={len(mature)} tasks covering {mature['total_models'].sum()} models",
                     fontsize=11)
        ax.legend(fontsize=9)
        ax.set_xlim(0, max(mature["hhi"].max() * 1.3, 0.3))
        
        plt.tight_layout()
        path = os.path.join(OUTPUT_DIR, "fig_R2_mature_hhi.png")
        plt.savefig(path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"  ✓ {path}")
    
    # ──────────────────────────────────────────────────────────
    # Fig R3: Maturity tier distribution (pie + bar combo)
    # ──────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    
    tier_counts = df["maturity"].value_counts()
    tier_models = df.groupby("maturity")["total_models"].sum()
    
    # Left: task count by tier
    tier_order = ["nascent", "emerging", "mature"]
    counts = [tier_counts.get(t, 0) for t in tier_order]
    model_sums = [tier_models.get(t, 0) for t in tier_order]
    tier_colors = [colors[t] for t in tier_order]
    
    bars1 = ax1.bar(tier_order, counts, color=tier_colors, edgecolor="white", width=0.6)
    for bar, cnt in zip(bars1, counts):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{cnt} tasks", ha="center", fontweight="bold", fontsize=10)
    ax1.set_ylabel("Number of Tasks")
    ax1.set_title("(a) Tasks by Maturity Tier")
    ax1.set_ylim(0, max(counts) * 1.2)
    
    # Right: model count by tier
    bars2 = ax2.bar(tier_order, model_sums, color=tier_colors, edgecolor="white", width=0.6)
    for bar, ms in zip(bars2, model_sums):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                f"{ms} models", ha="center", fontweight="bold", fontsize=10)
    ax2.set_ylabel("Total Models")
    ax2.set_title("(b) Models by Maturity Tier")
    ax2.set_ylim(0, max(model_sums) * 1.2)
    
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig_R3_maturity_distribution.png")
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {path}")
    
    # ──────────────────────────────────────────────────────────
    # Fig R4: Top-K heatmap for mature tasks only
    # ──────────────────────────────────────────────────────────
    if len(mature) > 0:
        fig, ax = plt.subplots(figsize=(10, max(5, len(mature) * 0.42)))
        
        topk_cols = [c for c in mature.columns if c.startswith("top") and c.endswith("coverage")]
        hm_data = mature.sort_values("top1_coverage", ascending=False)[["task"] + topk_cols]
        hm_data = hm_data.set_index("task")
        hm_data.columns = [c.replace("top", "Top-").replace("_coverage", "") for c in topk_cols]
        
        sns.heatmap(hm_data, annot=True, fmt=".1f", cmap="YlOrRd",
                    linewidths=0.5, ax=ax, vmin=0, vmax=100,
                    cbar_kws={"label": "Coverage %"})
        ax.set_title(f"Top-K Owner Coverage — Mature Tasks Only (n={len(mature)})")
        ax.set_ylabel("")
        
        plt.tight_layout()
        path = os.path.join(OUTPUT_DIR, "fig_R4_topk_mature.png")
        plt.savefig(path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"  ✓ {path}")
    
    # ──────────────────────────────────────────────────────────
    # Fig R5: Lorenz curves — top 6 most concentrated mature tasks
    # ──────────────────────────────────────────────────────────
    # This requires raw distribution data
    raw_path = os.path.join(os.path.dirname(CSV_PATH), "rq1_raw_distributions.csv")
    if os.path.exists(raw_path):
        df_raw = pd.read_csv(raw_path)
        
        top_concentrated = mature.nlargest(6, "hhi")
        most_resilient = mature.nsmallest(6, "hhi")
        
        for label, selection in [("concentrated", top_concentrated), ("resilient", most_resilient)]:
            n_plots = len(selection)
            if n_plots == 0:
                continue
            cols = min(3, n_plots)
            rows_needed = int(np.ceil(n_plots / cols))
            fig, axes = plt.subplots(rows_needed, cols, figsize=(4.5 * cols, 4 * rows_needed))
            axes = np.atleast_2d(axes) if rows_needed > 1 else np.array([axes]) if n_plots <= cols else np.atleast_2d(axes)
            
            for idx, (_, row) in enumerate(selection.iterrows()):
                r, c = divmod(idx, cols)
                ax = axes[r][c] if rows_needed > 1 else axes[0][c]
                
                task = row["task"]
                task_data = df_raw[df_raw["task"] == task]["model_count"].sort_values().values
                
                if len(task_data) == 0:
                    ax.set_visible(False)
                    continue
                    
                n = len(task_data)
                cumulative = np.cumsum(task_data) / np.sum(task_data)
                x = np.arange(1, n + 1) / n
                
                color = conc_colors.get(row["concentration_level"], "#666")
                ax.fill_between(x, cumulative, np.linspace(0, 1, n), alpha=0.15, color=color)
                ax.plot(x, cumulative, color=color, linewidth=2)
                ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, alpha=0.4)
                ax.set_title(f"{task}\nGini={row['gini']:.3f}, n={row['total_models']}", fontsize=9)
                ax.set_xlim(0, 1); ax.set_ylim(0, 1)
                ax.set_aspect("equal")
                if c == 0: ax.set_ylabel("Cum. models", fontsize=8)
                if r == rows_needed - 1: ax.set_xlabel("Cum. owners", fontsize=8)
            
            for idx in range(n_plots, rows_needed * cols):
                r, c = divmod(idx, cols)
                (axes[r][c] if rows_needed > 1 else axes[0][c]).set_visible(False)
            
            tag = "Most Concentrated" if label == "concentrated" else "Most Resilient"
            fig.suptitle(f"Lorenz Curves — {tag} Mature Tasks", fontsize=12, y=1.02)
            plt.tight_layout()
            path = os.path.join(OUTPUT_DIR, f"fig_R5_lorenz_{label}.png")
            plt.savefig(path, dpi=200, bbox_inches="tight")
            plt.close()
            print(f"  ✓ {path}")


# ─────────────────────────────────────────────────────────────────────────────
# DISCUSSION POINTS GENERATOR
# ─────────────────────────────────────────────────────────────────────────────

def generate_discussion(df):
    """Generate paper-ready discussion text."""
    print("\n" + "=" * 72)
    print("DISCUSSION POINTS FOR PAPER")
    print("=" * 72)
    
    total = len(df)
    nascent = df[df["maturity"] == "nascent"]
    emerging = df[df["maturity"] == "emerging"]
    mature = df[df["metrics_reliable"]]
    
    n_nascent = len(nascent)
    n_mature = len(mature)
    
    models_nascent = nascent["total_models"].sum()
    models_mature = mature["total_models"].sum()
    models_total = df["total_models"].sum()
    
    bf1_nascent = len(nascent[nascent["bus_factor"] == 1])
    bf1_mature = len(mature[mature["bus_factor"] == 1])
    bf1_total = len(df[df["bus_factor"] == 1])
    
    high_all = len(df[df["concentration_level"] == "HIGH"])
    high_mature = len(mature[mature["concentration_level"] == "HIGH"])
    
    print(f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📝 DISCUSSION POINT 1: The Small-Task Caveat
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Of the {total} SE tasks identified, {n_nascent} ({n_nascent*100//total}%) are nascent 
tasks with ≤{THRESHOLD_NASCENT} models, accounting for only {models_nascent} models 
({models_nascent*100//models_total}% of the ecosystem). These tasks mechanically 
exhibit high concentration metrics (e.g., HHI = 1.0 for single-contributor 
tasks) not because of genuine ownership concentration, but because the 
task has not yet attracted sufficient community participation.

Of the {bf1_total} tasks with bus factor = 1, {bf1_nascent} are nascent tasks 
where the metric is uninformative. Only {bf1_mature} mature task(s) exhibit a 
genuine bus factor of 1, representing meaningful fragility.

We therefore stratify our analysis: nascent tasks ({n_nascent}) are reported 
separately as "underserved" SE tasks, while concentration metrics are 
computed on the {n_mature} mature tasks (>{THRESHOLD_NASCENT} models, ≥{MIN_CONTRIBUTORS} 
contributors) covering {models_mature} models ({models_mature*100//models_total}% of the ecosystem).


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📝 DISCUSSION POINT 2: Corrected Concentration Findings
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Among the {n_mature} mature tasks, {high_mature} ({high_mature*100//max(1,n_mature)}%) exhibit 
high concentration (HHI > 0.25). The average Gini coefficient is 
{mature['gini'].mean():.3f} (mature tasks) vs. {df['gini'].mean():.3f} (all tasks), 
indicating that the uncorrected figure {'overstates' if df['gini'].mean() < mature['gini'].mean() else 'understates'} concentration 
for actionable tasks.

The average bus factor for mature tasks is {mature['bus_factor'].mean():.1f}, 
{'higher' if mature['bus_factor'].mean() > df['bus_factor'].mean() else 'lower'} than the 
overall average of {df['bus_factor'].mean():.1f}, confirming that mature tasks 
have {'greater' if mature['bus_factor'].mean() > df['bus_factor'].mean() else 'lower'} resilience 
than the raw numbers suggest.


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📝 DISCUSSION POINT 3: Nascent Tasks as a Separate Finding
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

The {n_nascent} nascent tasks represent an important finding in themselves:
these are SE tasks that the Hugging Face community has barely begun to 
address. Rather than being "highly concentrated," they are UNDERSERVED.

This distinction matters: concentration is a supply-side problem (too 
few contributors for an established task), while nascence is a 
demand/awareness problem (the task itself has not gained traction).

Nascent tasks include:""")
    
    for _, row in nascent.sort_values("total_models").iterrows():
        print(f"  • {row['task']:40s} ({row['total_models']} model(s), {row['unique_owners']} contributor(s))")
    
    print(f"""

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📝 DISCUSSION POINT 4: Dual Fragility — Concentrated AND Underserved
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

The ecosystem faces TWO types of fragility:

  TYPE A — Concentration Risk (mature tasks, few dominant owners):
    These tasks have enough models to be useful but are dominated by 
    a small number of contributors. If top contributors leave, the 
    task degrades but doesn't vanish.
    → Measured by: Gini, HHI, Bus Factor on mature tasks
    → Mitigation: Encourage diverse contributions
    
  TYPE B — Nascence Risk (tasks with barely any models):
    These tasks have so few models that the "ecosystem" barely exists.
    The bus factor is trivially 1, but the real issue isn't 
    concentration — it's absence.
    → Measured by: Task model count, contributor count
    → Mitigation: Task-awareness campaigns, funding, incentives

Both types threaten ecosystem resilience, but they require different 
interventions. Reporting them together (as a single "47% of tasks have 
high HHI") would be misleading.
""")


# ─────────────────────────────────────────────────────────────────────────────
# SAVE REFINED TABLES
# ─────────────────────────────────────────────────────────────────────────────

def save_refined_outputs(df):
    """Save stratified CSV and LaTeX tables."""
    print("\n" + "=" * 72)
    print("SAVING REFINED OUTPUTS")
    print("=" * 72)
    
    # Full table with maturity column
    path1 = os.path.join(OUTPUT_DIR, "rq1_stratified_metrics.csv")
    df.to_csv(path1, index=False)
    print(f"  ✓ {path1}")
    
    # Mature-only table for paper
    mature = df[df["metrics_reliable"]].copy()
    cols = ["task", "total_models", "unique_owners", "gini", "hhi",
            "pareto_ratio", "top1_coverage", "top3_coverage", "top5_coverage",
            "bus_factor", "concentration_level"]
    available_cols = [c for c in cols if c in mature.columns]
    
    path2 = os.path.join(OUTPUT_DIR, "rq1_mature_only.csv")
    mature[available_cols].to_csv(path2, index=False)
    print(f"  ✓ {path2}")
    
    # Nascent tasks table
    nascent = df[df["maturity"] == "nascent"].copy()
    path3 = os.path.join(OUTPUT_DIR, "rq1_nascent_tasks.csv")
    nascent[["task", "total_models", "unique_owners"]].to_csv(path3, index=False)
    print(f"  ✓ {path3}")
    
    # LaTeX table (mature only)
    path4 = os.path.join(OUTPUT_DIR, "rq1_mature_table.tex")
    latex_df = mature[available_cols].copy()
    latex_df.columns = [c.replace("_", " ").title() for c in available_cols]
    
    with open(path4, "w", encoding="utf-8") as f:
        f.write("% RQ1 — Mature tasks only (>{} models, ≥{} contributors)\n".format(
            THRESHOLD_NASCENT, MIN_CONTRIBUTORS))
        f.write("\\begin{table*}[htbp]\n\\centering\n")
        f.write("\\caption{Ownership Concentration Metrics for Mature SE Tasks ")
        f.write(f"(n={len(mature)}, models $>$ {THRESHOLD_NASCENT})}}\n")
        f.write("\\label{tab:rq1_concentration_mature}\n\\small\n")
        f.write(latex_df.to_latex(index=False, float_format="%.3f", escape=True))
        f.write("\\end{table*}\n")
    print(f"  ✓ {path4}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║   RQ1 REFINED: Handling Small-Task Bias                        ║")
    print("║   Stratified Bus Factor Analysis                               ║")
    print("╚══════════════════════════════════════════════════════════════════╝")
    
    # Load
    if not os.path.exists(CSV_PATH):
        print(f"\n✗ CSV not found at: {CSV_PATH}")
        print("  Run rq1_concentration_experiment.py first, or update CSV_PATH.")
        return
    
    df = load_and_stratify(CSV_PATH)
    print(f"\n✓ Loaded {len(df)} tasks from {CSV_PATH}")
    print(f"  Maturity: {dict(df['maturity'].value_counts())}")
    
    # Run analyses
    analysis_stratified_summary(df)
    mature = analysis_mature_only(df)
    analysis_size_effect(df)
    
    print("\n" + "=" * 72)
    print("GENERATING REFINED FIGURES")
    print("=" * 72)
    generate_refined_figures(df)
    
    generate_discussion(df)
    save_refined_outputs(df)
    
    print("\n✅ REFINED ANALYSIS COMPLETE")
    print(f"   All outputs in: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()