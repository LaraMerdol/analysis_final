"""
RQ-L1.2: Dominant Ancestor Models
===================================
Which foundation models act as the dominant ancestors in the SE model ecosystem?

Analysis levels:
  Level 1 — Global: Top base models across ALL SE models + HHI + Top-k coverage
  Level 2 — Per SE Task: Top base models per task + HHI per task + Top-k per task
  Level 3 — Per SE Activity: Aggregated view at activity level
    Extra outputs: top-3 base models per task and per activity

Metrics:
  - Herfindahl-Hirschman Index (HHI): concentration of base model usage
      HHI = Σ(share_i²), where share_i = n_i / N
      HHI < 0.15 = unconcentrated, 0.15-0.25 = moderate, > 0.25 = highly concentrated
  - Top-k ancestor coverage: % of models covered by top 1, 3, 5, 10 ancestors

Requirements:
  pip install pandas matplotlib seaborn numpy
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
INPUT_CSV = os.getenv("INPUT_CSV", "lineage_table_output/se_model_lineage_table.csv")
OUTPUT_DIR = "rq_l1_2_dominant_ancestors"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ═════════════════════════════════════════════
# STEP 0: Load & prepare
# ═════════════════════════════════════════════

def load_and_prepare(path):
    """Load lineage table and prepare for base model analysis."""
    df = pd.read_csv(path, dtype=str)
    df["max_lineage_length"] = pd.to_numeric(df["max_lineage_length"], errors="coerce").fillna(0).astype(int)

    # Keep only models WITH a base model (lineage > 0)
    df_derived = df[df["base_model"].notna() & (df["base_model"].str.strip() != "")].copy()

    # Also keep the full set (including originals) for coverage calculations
    df_all = df.copy()

    # Explode base_model (semicolon-separated)
    df_derived["base_model_list"] = df_derived["base_model"].str.split("; ")
    df_exploded = df_derived.explode("base_model_list")
    df_exploded["base_model_clean"] = df_exploded["base_model_list"].str.strip()

    # Explode tasks
    df_exploded["se_task_list"] = df_exploded["se_task"].str.split("; ")
    df_exploded = df_exploded.explode("se_task_list")
    df_exploded["se_task_clean"] = df_exploded["se_task_list"].str.strip()

    # Explode activities
    df_exploded["se_activity_list"] = df_exploded["se_activity"].str.split("; ")
    df_exploded = df_exploded.explode("se_activity_list")
    df_exploded["se_activity_clean"] = df_exploded["se_activity_list"].str.strip()

    # Drop rows with missing values
    df_exploded = df_exploded.dropna(subset=["base_model_clean", "se_task_clean"])

    return df_all, df_derived, df_exploded


# ═════════════════════════════════════════════
# STEP 1: HHI & Top-k helpers
# ═════════════════════════════════════════════

def compute_hhi(counts_series):
    """
    Compute HHI from a Series of counts.
    HHI = Σ(share_i²), where share_i = count_i / total
    """
    total = counts_series.sum()
    if total == 0:
        return 0.0
    shares = counts_series / total
    hhi = (shares ** 2).sum()
    return hhi


def classify_hhi(hhi):
    """Classify HHI concentration level."""
    if hhi < 0.15:
        return "Unconcentrated"
    elif hhi < 0.25:
        return "Moderately concentrated"
    else:
        return "Highly concentrated"


def compute_top_k_coverage(counts_series, k_values=[1, 3, 5, 10]):
    """
    Compute cumulative coverage of top-k items.
    Returns dict: {k: coverage_percentage}
    """
    total = counts_series.sum()
    if total == 0:
        return {k: 0.0 for k in k_values}
    sorted_counts = counts_series.sort_values(ascending=False)
    result = {}
    for k in k_values:
        top_k_sum = sorted_counts.head(k).sum()
        result[k] = round(top_k_sum / total * 100, 2)
    return result


# ═════════════════════════════════════════════
# LEVEL 1: Global analysis
# ═════════════════════════════════════════════

def global_analysis(df_exploded, df_all):
    """Global base model analysis across all SE models."""
    print("\n" + "─" * 60)
    print("LEVEL 1: GLOBAL BASE MODEL ANALYSIS")
    print("─" * 60)

    # Count unique derived models per base model
    global_counts = (
        df_exploded.groupby("base_model_clean")["se_model_id"]
        .nunique()
        .sort_values(ascending=False)
        .rename("n_derived_models")
    )

    total_derived = df_exploded["se_model_id"].nunique()
    total_all = df_all["se_model_id"].nunique()

    # Add metadata
    global_df = global_counts.reset_index()
    global_df.columns = ["base_model", "n_derived_models"]
    global_df["share_pct"] = (global_df["n_derived_models"] / total_derived * 100).round(2)
    global_df["cumulative_pct"] = global_df["share_pct"].cumsum().round(2)
    global_df["rank"] = range(1, len(global_df) + 1)

    # Tasks per base model
    tasks_per_base = (
        df_exploded.groupby("base_model_clean")["se_task_clean"]
        .nunique()
        .rename("n_tasks")
    )
    activities_per_base = (
        df_exploded.groupby("base_model_clean")["se_activity_clean"]
        .nunique()
        .rename("n_activities")
    )
    task_list_per_base = (
        df_exploded.groupby("base_model_clean")["se_task_clean"]
        .apply(lambda x: "; ".join(sorted(x.unique())))
        .rename("tasks")
    )

    global_df = global_df.merge(tasks_per_base, left_on="base_model", right_index=True, how="left")
    global_df = global_df.merge(activities_per_base, left_on="base_model", right_index=True, how="left")
    global_df = global_df.merge(task_list_per_base, left_on="base_model", right_index=True, how="left")

    # HHI
    hhi = compute_hhi(global_counts)
    hhi_class = classify_hhi(hhi)

    # Top-k coverage
    top_k = compute_top_k_coverage(global_counts, [1, 3, 5, 10, 15, 20])

    # Print results
    print(f"\n  Total unique base models   : {len(global_counts)}")
    print(f"  Total derived SE models    : {total_derived}")
    print(f"  Total SE models (incl orig): {total_all}")
    print(f"\n  HHI = {hhi:.4f} → {hhi_class}")
    print(f"\n  Top-k ancestor coverage:")
    for k, cov in top_k.items():
        print(f"    Top-{k:2d}: {cov:.1f}%")

    print(f"\n  Top 15 base models:")
    print(global_df[["rank", "base_model", "n_derived_models", "share_pct",
                      "cumulative_pct", "n_tasks"]].head(15).to_string(index=False))

    # Add a final column `SEmodels` listing all descendant SE models for each base model
    semodels_per_base = (
        df_exploded.groupby("base_model_clean")["se_model_id"]
        .apply(lambda x: "; ".join(sorted(x.unique())))
        .rename("SEmodels")
    )
    global_df = global_df.merge(semodels_per_base, left_on="base_model", right_index=True, how="left")

    # Ensure `SEmodels` is the last column when saved
    cols = [c for c in global_df.columns if c != "SEmodels"] + ["SEmodels"]
    global_df = global_df[cols]

    # Save
    global_df.to_csv(os.path.join(OUTPUT_DIR, "global_base_model_ranking.csv"), index=False)

    concentration_summary = {
        "level": "Global",
        "n_base_models": len(global_counts),
        "n_derived_models": total_derived,
        "HHI": round(hhi, 4),
        "HHI_classification": hhi_class,
    }
    for k, cov in top_k.items():
        concentration_summary[f"top_{k}_coverage_pct"] = cov

    return global_df, global_counts, concentration_summary, top_k


# ═════════════════════════════════════════════
# LEVEL 2: Per-task analysis
# ═════════════════════════════════════════════

def per_task_analysis(df_exploded):
    """Base model analysis per SE task."""
    print("\n" + "─" * 60)
    print("LEVEL 2: PER-TASK BASE MODEL ANALYSIS")
    print("─" * 60)

    tasks = sorted(df_exploded["se_task_clean"].unique())
    task_results = []
    task_top_models = []

    for task in tasks:
        task_data = df_exploded[df_exploded["se_task_clean"] == task]
        counts = (
            task_data.groupby("base_model_clean")["se_model_id"]
            .nunique()
            .sort_values(ascending=False)
        )
        total = task_data["se_model_id"].nunique()

        hhi = compute_hhi(counts)
        top_k = compute_top_k_coverage(counts, [1, 3, 5, 10])

        task_results.append({
            "se_task": task,
            "n_derived_models": total,
            "n_base_models": len(counts),
            "HHI": round(hhi, 4),
            "HHI_classification": classify_hhi(hhi),
            "top_1_model": counts.index[0] if len(counts) > 0 else None,
            "top_1_count": int(counts.iloc[0]) if len(counts) > 0 else 0,
            "top_1_pct": round(counts.iloc[0] / total * 100, 1) if total > 0 and len(counts) > 0 else 0,
            **{f"top_{k}_coverage_pct": v for k, v in top_k.items()},
        })

        # Top 5 base models per task
        for rank, (base_model, count) in enumerate(counts.head(5).items(), 1):
            task_top_models.append({
                "se_task": task,
                "rank": rank,
                "base_model": base_model,
                "n_derived_models": count,
                "share_pct": round(count / total * 100, 1),
            })

    task_df = pd.DataFrame(task_results).sort_values("HHI", ascending=False)
    top_models_df = pd.DataFrame(task_top_models)

    # Print summary
    print(f"\n  Tasks analyzed: {len(tasks)}")
    print(f"\n  HHI distribution across tasks:")
    for cls in ["Highly concentrated", "Moderately concentrated", "Unconcentrated"]:
        n = (task_df["HHI_classification"] == cls).sum()
        print(f"    {cls:30s}: {n} tasks")

    print(f"\n  Top 10 most concentrated tasks:")
    print(task_df[["se_task", "n_derived_models", "n_base_models", "HHI",
                    "HHI_classification", "top_1_model", "top_1_pct"]]
          .head(10).to_string(index=False))

    print(f"\n  Top 10 least concentrated (most diverse) tasks:")
    print(task_df[["se_task", "n_derived_models", "n_base_models", "HHI",
                    "HHI_classification", "top_1_model", "top_1_pct"]]
          .tail(10).to_string(index=False))

    # Save
    task_df.to_csv(os.path.join(OUTPUT_DIR, "per_task_concentration.csv"), index=False)
    top_models_df.to_csv(os.path.join(OUTPUT_DIR, "top5_base_models_per_task.csv"), index=False)
    top_models_df[top_models_df["rank"] <= 3].to_csv(
        os.path.join(OUTPUT_DIR, "top3_base_models_per_task.csv"),
        index=False,
    )

    return task_df, top_models_df


# ═════════════════════════════════════════════
# LEVEL 3: Per-activity analysis
# ═════════════════════════════════════════════

def per_activity_analysis(df_exploded):
    """Base model analysis per SE activity."""
    print("\n" + "─" * 60)
    print("LEVEL 3: PER-ACTIVITY BASE MODEL ANALYSIS")
    print("─" * 60)

    activities = sorted(df_exploded["se_activity_clean"].dropna().unique())
    activity_results = []
    activity_top_models = []

    for activity in activities:
        act_data = df_exploded[df_exploded["se_activity_clean"] == activity]
        counts = (
            act_data.groupby("base_model_clean")["se_model_id"]
            .nunique()
            .sort_values(ascending=False)
        )
        total = act_data["se_model_id"].nunique()

        hhi = compute_hhi(counts)
        top_k = compute_top_k_coverage(counts, [1, 3, 5, 10])

        activity_results.append({
            "se_activity": activity,
            "n_derived_models": total,
            "n_base_models": len(counts),
            "HHI": round(hhi, 4),
            "HHI_classification": classify_hhi(hhi),
            "top_1_model": counts.index[0] if len(counts) > 0 else None,
            "top_1_pct": round(counts.iloc[0] / total * 100, 1) if total > 0 and len(counts) > 0 else 0,
            **{f"top_{k}_coverage_pct": v for k, v in top_k.items()},
        })

        # Top 10 base models per activity
        for rank, (base_model, count) in enumerate(counts.head(10).items(), 1):
            activity_top_models.append({
                "se_activity": activity,
                "rank": rank,
                "base_model": base_model,
                "n_derived_models": count,
                "share_pct": round(count / total * 100, 1),
            })

    activity_df = pd.DataFrame(activity_results).sort_values("HHI", ascending=False)
    top_models_act_df = pd.DataFrame(activity_top_models)

    print(f"\n  Per-activity concentration:")
    print(activity_df[["se_activity", "n_derived_models", "n_base_models",
                        "HHI", "HHI_classification", "top_1_model", "top_1_pct"]]
          .to_string(index=False))

    # Save
    activity_df.to_csv(os.path.join(OUTPUT_DIR, "per_activity_concentration.csv"), index=False)
    top_models_act_df.to_csv(os.path.join(OUTPUT_DIR, "top10_base_models_per_activity.csv"), index=False)
    top_models_act_df[top_models_act_df["rank"] <= 3].to_csv(
        os.path.join(OUTPUT_DIR, "top3_base_models_per_activity.csv"),
        index=False,
    )

    return activity_df, top_models_act_df


# ═════════════════════════════════════════════
# VISUALIZATIONS
# ═════════════════════════════════════════════

def plot_global_top_ancestors(global_df, top_n, output_path):
    """Horizontal bar chart of top N base models globally."""
    top = global_df.head(top_n).copy().sort_values("n_derived_models", ascending=True)

    fig, ax = plt.subplots(figsize=(12, max(6, top_n * 0.4)))
    bars = ax.barh(top["base_model"], top["n_derived_models"],
                    color="#4C72B0", edgecolor="white")

    for i, (_, row) in enumerate(top.iterrows()):
        ax.text(row["n_derived_models"] + 2, i,
                f"{row['share_pct']:.1f}%  ({int(row['n_tasks'])} tasks)",
                va="center", fontsize=8, color="#555")

    ax.set_xlabel("Number of Derived SE Models", fontsize=12)
    ax.set_ylabel("Base (Root Ancestor) Model", fontsize=12)
    ax.set_title(f"Top {top_n} Dominant Ancestor Models in the SE Ecosystem", fontsize=14)
    ax.tick_params(axis="y", labelsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {output_path}")


def plot_cumulative_coverage(global_df, output_path):
    """Line chart showing cumulative coverage of top-k ancestors."""
    fig, ax = plt.subplots(figsize=(10, 6))

    x = global_df["rank"].values[:50]  # top 50
    y = global_df["cumulative_pct"].values[:50]

    ax.plot(x, y, "o-", color="#4C72B0", markersize=4, linewidth=2)
    ax.fill_between(x, y, alpha=0.15, color="#4C72B0")

    # Mark key thresholds
    for threshold in [50, 75, 90]:
        idx = np.argmax(y >= threshold)
        if y[idx] >= threshold:
            ax.axhline(threshold, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
            ax.annotate(f"Top-{x[idx]}: {y[idx]:.1f}%",
                        xy=(x[idx], y[idx]),
                        xytext=(x[idx] + 3, y[idx] - 3),
                        fontsize=9, color="#C44E52",
                        arrowprops=dict(arrowstyle="->", color="#C44E52", lw=1))

    ax.set_xlabel("Number of Top Ancestor Models (k)", fontsize=12)
    ax.set_ylabel("Cumulative Coverage (%)", fontsize=12)
    ax.set_title("Cumulative Ancestor Coverage: How Many Base Models Cover the Ecosystem?", fontsize=13)
    ax.set_ylim(0, 105)
    ax.set_xlim(0, min(51, len(x) + 1))
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {output_path}")


def plot_task_hhi_distribution(task_df, output_path):
    """Bar chart of HHI per task, colored by concentration level."""
    task_sorted = task_df.sort_values("HHI", ascending=True).copy()

    color_map = {
        "Highly concentrated": "#C44E52",
        "Moderately concentrated": "#CCB974",
        "Unconcentrated": "#55A868",
    }
    colors = [color_map.get(c, "#999") for c in task_sorted["HHI_classification"]]

    fig, ax = plt.subplots(figsize=(14, max(6, len(task_sorted) * 0.35)))
    ax.barh(task_sorted["se_task"], task_sorted["HHI"], color=colors, edgecolor="white")

    # Threshold lines
    ax.axvline(0.15, color="orange", linestyle="--", linewidth=1.2, label="Moderate (0.15)")
    ax.axvline(0.25, color="red", linestyle="--", linewidth=1.2, label="High (0.25)")

    ax.set_xlabel("HHI (Herfindahl-Hirschman Index)", fontsize=12)
    ax.set_ylabel("SE Task", fontsize=12)
    ax.set_title("Base Model Concentration per SE Task (HHI)", fontsize=14)
    ax.tick_params(axis="y", labelsize=7)

    legend_elements = [
        Patch(facecolor="#55A868", label="Unconcentrated (< 0.15)"),
        Patch(facecolor="#CCB974", label="Moderate (0.15–0.25)"),
        Patch(facecolor="#C44E52", label="Highly concentrated (> 0.25)"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {output_path}")


def plot_activity_concentration(activity_df, output_path):
    """Grouped bar chart: HHI + Top-1 coverage per activity."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # HHI
    act_sorted = activity_df.sort_values("HHI", ascending=True)
    color_map = {
        "Highly concentrated": "#C44E52",
        "Moderately concentrated": "#CCB974",
        "Unconcentrated": "#55A868",
    }
    colors = [color_map.get(c, "#999") for c in act_sorted["HHI_classification"]]
    ax1.barh(act_sorted["se_activity"], act_sorted["HHI"], color=colors, edgecolor="white")
    ax1.axvline(0.15, color="orange", linestyle="--", linewidth=1)
    ax1.axvline(0.25, color="red", linestyle="--", linewidth=1)
    ax1.set_xlabel("HHI", fontsize=11)
    ax1.set_title("Base Model Concentration (HHI)", fontsize=12)

    # Top-1 dominance
    ax2.barh(act_sorted["se_activity"], act_sorted["top_1_pct"], color="#4C72B0", edgecolor="white")
    for i, (_, row) in enumerate(act_sorted.iterrows()):
        label = str(row["top_1_model"])
        if len(label) > 30:
            label = label[:27] + "..."
        ax2.text(row["top_1_pct"] + 0.5, i, label, va="center", fontsize=7, color="#555")
    ax2.set_xlabel("Top-1 Base Model Coverage (%)", fontsize=11)
    ax2.set_title("Dominance of Top Base Model", fontsize=12)

    plt.suptitle("Base Model Concentration by SE Activity", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {output_path}")


def plot_top_base_model_task_heatmap(df_exploded, global_df, output_path,
                                      top_base=15, min_task_models=20):
    """Heatmap: top base models × tasks with enough models."""
    # Filter tasks with enough models
    task_counts = df_exploded.groupby("se_task_clean")["se_model_id"].nunique()
    big_tasks = task_counts[task_counts >= min_task_models].index.tolist()

    top_bases = global_df.head(top_base)["base_model"].tolist()

    subset = df_exploded[
        df_exploded["base_model_clean"].isin(top_bases) &
        df_exploded["se_task_clean"].isin(big_tasks)
    ]

    pivot = (
        subset.groupby(["se_task_clean", "base_model_clean"])["se_model_id"]
        .nunique()
        .unstack(fill_value=0)
    )
    pivot = pivot.reindex(columns=top_bases, fill_value=0)

    # Normalize to percentages per task
    pivot_pct = pivot.div(pivot.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(figsize=(max(12, top_base * 0.8),
                                     max(8, len(big_tasks) * 0.4)))
    sns.heatmap(
        pivot_pct,
        cmap="YlOrRd",
        annot=True,
        fmt=".0f",
        linewidths=0.5,
        cbar_kws={"label": "% of Derived Models"},
        ax=ax,
    )
    ax.set_title("Base Model Share (%) Across SE Tasks", fontsize=13)
    ax.set_ylabel("SE Task", fontsize=11)
    ax.set_xlabel("Base Model", fontsize=11)
    ax.tick_params(axis="x", labelsize=7, rotation=45)
    ax.tick_params(axis="y", labelsize=8)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {output_path}")


# ═════════════════════════════════════════════
# LaTeX TABLES
# ═════════════════════════════════════════════

def generate_latex_global_top(global_df, hhi, hhi_class, top_k, top_n=15):
    """LaTeX table of top N ancestor models globally."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Top " + str(top_n) + r" root ancestor models ranked by number of descendant SE models.}",
        r"\label{tab:dominant_ancestors}",
        r"\footnotesize",
        r"\begin{tabular}{rlrrr}",
        r"\toprule",
        r"Rank & Base Model & Descendants & Share (\%) & Tasks \\",
        r"\midrule",
    ]
    for _, row in global_df.head(top_n).iterrows():
        name = row["base_model"]
        if len(str(name)) > 35:
            name = str(name)[:32] + "..."
        lines.append(
            f"  {int(row['rank'])} & \\texttt{{{name}}} & "
            f"{int(row['n_derived_models'])} & {row['share_pct']:.1f} & "
            f"{int(row['n_tasks'])} \\\\"
        )
    lines.append(r"\midrule")
    lines.append(
        f"  \\multicolumn{{5}}{{l}}"
        f"{{HHI $= {hhi:.4f}$ ({hhi_class}); "
        f"Top-1: {top_k[1]:.1f}\\%, "
        f"Top-5: {top_k[5]:.1f}\\%, "
        f"Top-10: {top_k[10]:.1f}\\%}} \\\\"
    )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def generate_latex_task_concentration(task_df):
    """LaTeX table of per-task HHI and top-1 dominance."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Base model concentration per SE task (HHI and top ancestor coverage).}",
        r"\label{tab:task_concentration}",
        r"\footnotesize",
        r"\begin{tabular}{lrrrrl}",
        r"\toprule",
        r"SE Task & $n$ & Bases & HHI & Top-1 (\%) & Concentration \\",
        r"\midrule",
    ]
    for _, row in task_df.iterrows():
        name = str(row["se_task"])
        if len(name) > 28:
            name = name[:25] + "..."
        lines.append(
            f"  {name} & {int(row['n_derived_models'])} & "
            f"{int(row['n_base_models'])} & {row['HHI']:.3f} & "
            f"{row['top_1_pct']:.1f} & {row['HHI_classification']} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def generate_latex_activity_concentration(activity_df):
    """LaTeX table of per-activity concentration."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Base model concentration per SE activity.}",
        r"\label{tab:activity_ancestor_concentration}",
        r"\begin{tabular}{lrrrrrl}",
        r"\toprule",
        r"Activity & $n$ & Bases & HHI & Top-1\% & Top-5\% & Level \\",
        r"\midrule",
    ]
    for _, row in activity_df.iterrows():
        lines.append(
            f"  {row['se_activity']} & {int(row['n_derived_models'])} & "
            f"{int(row['n_base_models'])} & {row['HHI']:.4f} & "
            f"{row['top_1_pct']:.1f} & {row['top_5_coverage_pct']:.1f} & "
            f"{row['HHI_classification']} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


# ═════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════

def main():
    print("=" * 60)
    print("RQ-L1.2: Dominant Ancestor Models")
    print("=" * 60)

    # ── Load ──
    print(f"\n[1/6] Loading data from {INPUT_CSV}...")
    if not os.path.exists(INPUT_CSV):
        print(f"  ✗ Not found: {INPUT_CSV}")
        print(f"    Run query_lineage_table.py first.")
        return

    df_all, df_derived, df_exploded = load_and_prepare(INPUT_CSV)
    print(f"  ✓ {len(df_all)} total models")
    print(f"  ✓ {len(df_derived)} with lineage (before explode)")
    print(f"  ✓ {len(df_exploded)} exploded records")
    print(f"  ✓ {df_exploded['base_model_clean'].nunique()} unique base models")
    print(f"  ✓ {df_exploded['se_task_clean'].nunique()} SE tasks")

    # ── Level 1: Global ──
    print("\n[2/6] Level 1: Global analysis...")
    global_df, global_counts, global_conc, top_k = global_analysis(df_exploded, df_all)

    # ── Level 2: Per-task ──
    print("\n[3/6] Level 2: Per-task analysis...")
    task_df, top_models_df = per_task_analysis(df_exploded)

    # ── Level 3: Per-activity ──
    print("\n[4/6] Level 3: Per-activity analysis...")
    activity_df, top_models_act_df = per_activity_analysis(df_exploded)

    # ── Visualizations ──
    print("\n[5/6] Generating visualizations...")
    plot_global_top_ancestors(global_df, 15,
                              os.path.join(OUTPUT_DIR, "top15_ancestors_global.png"))
    plot_cumulative_coverage(global_df,
                             os.path.join(OUTPUT_DIR, "cumulative_ancestor_coverage.png"))
    plot_task_hhi_distribution(task_df,
                               os.path.join(OUTPUT_DIR, "hhi_per_task.png"))
    plot_activity_concentration(activity_df,
                                os.path.join(OUTPUT_DIR, "activity_concentration.png"))
    plot_top_base_model_task_heatmap(df_exploded, global_df,
                                      os.path.join(OUTPUT_DIR, "base_model_task_heatmap.png"))

    # ── LaTeX ──
    print("\n[6/6] Generating LaTeX tables...")
    hhi_val = global_conc["HHI"]
    hhi_cls = global_conc["HHI_classification"]

    top3_task_df = top_models_df[top_models_df["rank"] <= 3].copy()
    top3_activity_df = top_models_act_df[top_models_act_df["rank"] <= 3].copy()

    top3_task_df = top3_task_df.rename(columns={"se_task": "se_group"})
    top3_task_df.insert(0, "analysis_level", "SE Task")
    top3_task_df = top3_task_df[["analysis_level", "se_group", "rank", "base_model", "n_derived_models", "share_pct"]]

    top3_activity_df = top3_activity_df.rename(columns={"se_activity": "se_group"})
    top3_activity_df.insert(0, "analysis_level", "SE Activity")
    top3_activity_df = top3_activity_df[["analysis_level", "se_group", "rank", "base_model", "n_derived_models", "share_pct"]]

    pd.concat([top3_task_df, top3_activity_df], ignore_index=True).to_csv(
        os.path.join(OUTPUT_DIR, "top3_base_models_combined.csv"),
        index=False,
    )

    with open(os.path.join(OUTPUT_DIR, "table_top_ancestors.tex"), "w") as f:
        f.write(generate_latex_global_top(global_df, hhi_val, hhi_cls, top_k))

    with open(os.path.join(OUTPUT_DIR, "table_task_concentration.tex"), "w") as f:
        f.write(generate_latex_task_concentration(task_df))

    with open(os.path.join(OUTPUT_DIR, "table_activity_concentration.tex"), "w") as f:
        f.write(generate_latex_activity_concentration(activity_df))

    print("  → Saved LaTeX tables")

    # ── Consolidated summary ──
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"\n  GLOBAL:")
    print(f"    {df_exploded['base_model_clean'].nunique()} base models serve "
          f"{df_exploded['se_model_id'].nunique()} derived SE models")
    print(f"    HHI = {hhi_val:.4f} ({hhi_cls})")
    print(f"    Top-1 covers {top_k[1]:.1f}%, Top-5 covers {top_k[5]:.1f}%, "
          f"Top-10 covers {top_k[10]:.1f}%")

    print(f"\n  PER-TASK:")
    for cls in ["Highly concentrated", "Moderately concentrated", "Unconcentrated"]:
        n = (task_df["HHI_classification"] == cls).sum()
        print(f"    {cls}: {n} tasks")

    print(f"\n  PER-ACTIVITY:")
    for _, row in activity_df.iterrows():
        print(f"    {row['se_activity']:30s}: HHI={row['HHI']:.4f} "
              f"({row['HHI_classification']}), Top-1={row['top_1_pct']:.1f}%")

    print(f"\nAll outputs in: {OUTPUT_DIR}/")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        print(f"  - {f}")


if __name__ == "__main__":
    main()
