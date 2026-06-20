"""
RQ: Model Lineage Length Distribution (Activity Level)
=======================================================
How does model lineage length vary across SE activities,
and are the differences statistically significant?

This script aggregates models by SEActivity (5 high-level categories)
instead of individual SETask.

Experiment pipeline:
  1. Extract lineage length per SEModel from Neo4j, mapped to SEActivity
  2. Descriptive statistics per activity
  3. Kruskal-Wallis omnibus test
  4. Dunn's post-hoc pairwise tests (Bonferroni correction)
  5. Cliff's delta for ALL activity pairs (only 5 activities → 10 pairs)
  6. Mann-Whitney U for each pair (detailed pairwise breakdown)
  7. Visualizations (box plot, violin plot, ridge plot, heatmap)

Requirements:
  pip install neo4j pandas scipy scikit-posthocs matplotlib seaborn
"""

import os
import warnings
import itertools
import numpy as np
import pandas as pd
from neo4j import GraphDatabase
from scipy import stats
import scikit_posthocs as sp
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "01234567")
ALPHA = 0.05
OUTPUT_DIR = "rq_lineage_activity_results"
LINEAGE_LONG_THRESHOLD = 2  # threshold (inclusive) for considering a lineage "long"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ═════════════════════════════════════════════
# STEP 0: Neo4j data extraction
# ═════════════════════════════════════════════

def get_lineage_data_by_activity(driver):
    """
    For each SEModel, compute lineage length and map to SEActivity
    via SEModel -> SUITABLE_FOR -> SETask -> USED_FOR -> SEActivity.
    """
    query = """
    MATCH (m:SEModel)-[:SUITABLE_FOR]->(t:SETask)-[:USED_FOR]->(a:SEActivity)

    // Compute lineage length: longest chain to a root ancestor
    OPTIONAL MATCH path = (m)-[:IS_FINETUNED_FROM|IS_QUANTIZED_FROM|IS_ADAPTER_OF|IS_MERGE_OF*]->(ancestor)
    WHERE NOT (ancestor)-[:IS_FINETUNED_FROM|IS_QUANTIZED_FROM|IS_ADAPTER_OF|IS_MERGE_OF]->()

    WITH m, t, a, COALESCE(MAX(length(path)), 0) AS lineage_length

    RETURN
        m.id        AS model_id,
        t.id        AS task_id,
        t.id      AS task_name,
        a.id        AS activity_id,
        a.id      AS activity_name,
        lineage_length
    """
    records = []
    with driver.session() as session:
        result = session.run(query)
        for record in result:
            records.append({
                "model_id": record["model_id"],
                "task_id": record["task_id"],
                "task_name": record["task_name"],
                "activity_id": record["activity_id"],
                "activity_name": record["activity_name"],
                "lineage_length": record["lineage_length"],
            })
    return pd.DataFrame(records)


# ═════════════════════════════════════════════
# STEP 1: Statistical helpers
# ═════════════════════════════════════════════

def cliffs_delta(x, y):
    """Compute Cliff's delta effect size between two samples."""
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return 0.0, "negligible"
    more = np.sum(np.array(x)[:, None] > np.array(y)[None, :])
    less = np.sum(np.array(x)[:, None] < np.array(y)[None, :])
    delta = (more - less) / (n1 * n2)
    abs_delta = abs(delta)
    if abs_delta < 0.147:
        magnitude = "negligible"
    elif abs_delta < 0.33:
        magnitude = "small"
    elif abs_delta < 0.474:
        magnitude = "medium"
    else:
        magnitude = "large"
    return delta, magnitude


def kruskal_wallis_eta_squared(h_stat, n, k):
    """Compute eta-squared effect size for Kruskal-Wallis."""
    return (h_stat - k + 1) / (n - k)


# ═════════════════════════════════════════════
# STEP 2: Descriptive statistics
# ═════════════════════════════════════════════

def compute_descriptive_stats(df):
    """Descriptive stats for lineage length per SEActivity."""
    grouped = df.groupby("activity_name")["lineage_length"]
    stats_df = grouped.agg(
        n="count",
        mean="mean",
        median="median",
        std="std",
        min="min",
        max="max",
        q25=lambda x: x.quantile(0.25),
        q75=lambda x: x.quantile(0.75),
        skew=lambda x: x.skew(),
        pct_zero=lambda x: (x == 0).mean() * 100,
    ).reset_index()
    stats_df["iqr"] = stats_df["q75"] - stats_df["q25"]
    return stats_df.sort_values("median", ascending=False)


def compute_task_breakdown(df):
    """Show how many tasks and models each activity contains."""
    breakdown = df.groupby("activity_name").agg(
        n_models=("model_id", "nunique"),
        n_tasks=("task_id", "nunique"),
        tasks=("task_name", lambda x: ", ".join(sorted(x.unique()))),
    ).reset_index()
    return breakdown.sort_values("n_models", ascending=False)


# ═════════════════════════════════════════════
# STEP 2b: Comprehensive Lineage Depth Analysis
# ═════════════════════════════════════════════

def compute_lineage_depth_analysis(df):
    """
    Comprehensive analysis of lineage depth distribution:
    - Overall statistics (mean, median, max)
    - Proportions at each depth level
    - Distribution shape assessment
    - Per-activity breakdown
    """
    lineage_data = df["lineage_length"].values
    
    # === OVERALL STATISTICS ===
    overall_stats = {
        "n_total": len(lineage_data),
        "mean": np.mean(lineage_data),
        "median": np.median(lineage_data),
        "std": np.std(lineage_data),
        "min": int(np.min(lineage_data)),
        "max": int(np.max(lineage_data)),
        "q25": np.percentile(lineage_data, 25),
        "q75": np.percentile(lineage_data, 75),
        "skewness": stats.skew(lineage_data),
        "kurtosis": stats.kurtosis(lineage_data),
    }
    
    # === DEPTH CATEGORIES ===
    depth_0 = (lineage_data == 0).sum()
    depth_1 = (lineage_data == 1).sum()
    depth_2_to_5 = ((lineage_data >= 2) & (lineage_data <= 5)).sum()
    depth_5_plus = (lineage_data > 5).sum()
    
    depth_categories = {
        "depth_0_count": int(depth_0),
        "depth_0_pct": float((depth_0 / len(lineage_data)) * 100),
        "depth_1_count": int(depth_1),
        "depth_1_pct": float((depth_1 / len(lineage_data)) * 100),
        "depth_2_to_5_count": int(depth_2_to_5),
        "depth_2_to_5_pct": float((depth_2_to_5 / len(lineage_data)) * 100),
        "depth_5_plus_count": int(depth_5_plus),
        "depth_5_plus_pct": float((depth_5_plus / len(lineage_data)) * 100),
    }
    
    # === DISTRIBUTION CHARACTERISTICS ===
    # Heavy-tailed: check if > 20% of data in top 10% of values
    top_10_pct_threshold = np.percentile(lineage_data, 90)
    heavy_tail_pct = ((lineage_data > top_10_pct_threshold).sum() / len(lineage_data)) * 100
    
    # Concentrated: check if > 50% within 1 SD of mean
    mean_val = np.mean(lineage_data)
    std_val = np.std(lineage_data)
    concentrated_pct = (
        ((lineage_data >= mean_val - std_val) & (lineage_data <= mean_val + std_val)).sum() 
        / len(lineage_data)
    ) * 100
    
    distribution_shape = {
        "heavy_tail_pct": float(heavy_tail_pct),
        "concentrated_within_1sd_pct": float(concentrated_pct),
        "skewness_interpretation": "right-skewed" if overall_stats["skewness"] > 0.5 else 
                                   "left-skewed" if overall_stats["skewness"] < -0.5 else "symmetric",
        "kurtosis_interpretation": "heavy-tailed" if overall_stats["kurtosis"] > 1 else 
                                   "light-tailed" if overall_stats["kurtosis"] < -1 else "normal-like",
    }
    
    # === PER-ACTIVITY BREAKDOWN ===
    activity_breakdown = df.groupby("activity_name")["lineage_length"].agg([
        ("count", "count"),
        ("mean", "mean"),
        ("median", "median"),
        ("max", "max"),
        ("depth_0_pct", lambda x: ((x == 0).sum() / len(x)) * 100),
        ("depth_1_pct", lambda x: ((x == 1).sum() / len(x)) * 100),
        ("depth_2plus_pct", lambda x: ((x >= 2).sum() / len(x)) * 100),
    ]).reset_index()
    activity_breakdown.columns = ["activity_name", "n_models", "mean_depth", "median_depth", 
                                   "max_depth", "pct_depth_0", "pct_depth_1", "pct_depth_2plus"]
    
    return {
        "overall_stats": overall_stats,
        "depth_categories": depth_categories,
        "distribution_shape": distribution_shape,
        "activity_breakdown": activity_breakdown,
    }


# ═════════════════════════════════════════════
# STEP 3: Kruskal-Wallis omnibus test
# ═════════════════════════════════════════════

def run_kruskal_wallis(df):
    """Run Kruskal-Wallis H test across activities."""
    groups = [g["lineage_length"].values for _, g in df.groupby("activity_name")]
    k = len(groups)
    n = sum(len(g) for g in groups)

    h_stat, p_value = stats.kruskal(*groups)
    eta_sq = kruskal_wallis_eta_squared(h_stat, n, k)

    if eta_sq < 0.01:
        magnitude = "negligible"
    elif eta_sq < 0.06:
        magnitude = "small"
    elif eta_sq < 0.14:
        magnitude = "medium"
    else:
        magnitude = "large"

    return {
        "H_statistic": h_stat,
        "p_value": p_value,
        "k_groups": k,
        "n_total": n,
        "eta_squared": eta_sq,
        "eta_magnitude": magnitude,
        "significant": p_value < ALPHA,
    }


# ═════════════════════════════════════════════
# STEP 4: Dunn's post-hoc test
# ═════════════════════════════════════════════

def run_dunns_test(df):
    """Dunn's test with Bonferroni correction."""
    return sp.posthoc_dunn(
        df,
        val_col="lineage_length",
        group_col="activity_name",
        p_adjust="bonferroni",
    )


# ═════════════════════════════════════════════
# STEP 5: Full pairwise analysis (Mann-Whitney U + Cliff's δ)
# ═════════════════════════════════════════════

def run_all_pairwise(df, dunn_matrix):
    """
    For ALL activity pairs (only 10 with 5 activities),
    compute Mann-Whitney U, Dunn's corrected p-value, and Cliff's delta.
    """
    activities = sorted(df["activity_name"].unique())
    rows = []

    for a1, a2 in itertools.combinations(activities, 2):
        x = df[df["activity_name"] == a1]["lineage_length"].values
        y = df[df["activity_name"] == a2]["lineage_length"].values

        # Mann-Whitney U (uncorrected, for reference)
        u_stat, mw_p = stats.mannwhitneyu(x, y, alternative="two-sided")

        # Dunn's corrected p-value
        dunn_p = dunn_matrix.loc[a1, a2]

        # Cliff's delta
        delta, magnitude = cliffs_delta(x, y)

        # Medians for context
        med_a1 = np.median(x)
        med_a2 = np.median(y)

        rows.append({
            "activity_1": a1,
            "activity_2": a2,
            "n_1": len(x),
            "n_2": len(y),
            "median_1": med_a1,
            "median_2": med_a2,
            "U_statistic": u_stat,
            "mw_p_value": mw_p,
            "dunn_p_bonferroni": dunn_p,
            "significant_dunn": dunn_p < ALPHA,
            "cliffs_delta": delta,
            "effect_magnitude": magnitude,
        })

    return pd.DataFrame(rows)


# ═════════════════════════════════════════════
# STEP 6: Visualizations
# ═════════════════════════════════════════════

def plot_boxplot(df, stats_df, output_path):
    """Box plot of lineage length by SE activity."""
    order = stats_df.sort_values("median", ascending=False)["activity_name"].tolist()

    fig, ax = plt.subplots(figsize=(12, 7))
    bp = sns.boxplot(
        data=df,
        x="activity_name",
        y="lineage_length",
        order=order,
        palette="viridis",
        fliersize=2,
        ax=ax,
    )
    # Add sample size annotations
    for i, activity in enumerate(order):
        n = stats_df[stats_df["activity_name"] == activity]["n"].values[0]
        med = stats_df[stats_df["activity_name"] == activity]["median"].values[0]
        ax.text(i, ax.get_ylim()[1] * 0.95, f"n={n}",
                ha="center", va="top", fontsize=9, fontstyle="italic")

    ax.set_xlabel("SE Activity", fontsize=13)
    ax.set_ylabel("Lineage Length", fontsize=13)
    ax.set_title("Distribution of Model Lineage Length by SE Activity", fontsize=14)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {output_path}")


def plot_violin(df, stats_df, output_path):
    """Violin plot with embedded box plot."""
    order = stats_df.sort_values("median", ascending=False)["activity_name"].tolist()

    fig, ax = plt.subplots(figsize=(12, 7))
    sns.violinplot(
        data=df,
        x="activity_name",
        y="lineage_length",
        order=order,
        palette="mako",
        inner="box",
        cut=0,
        ax=ax,
    )
    ax.set_xlabel("SE Activity", fontsize=13)
    ax.set_ylabel("Lineage Length", fontsize=13)
    ax.set_title("Violin Plot of Model Lineage Length by SE Activity", fontsize=14)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {output_path}")


def plot_significance_heatmap(pairwise_df, output_path):
    """Heatmap showing Cliff's delta for all activity pairs with significance markers."""
    activities = sorted(set(pairwise_df["activity_1"]) | set(pairwise_df["activity_2"]))
    n = len(activities)

    # Build matrices
    delta_matrix = pd.DataFrame(0.0, index=activities, columns=activities)
    sig_matrix = pd.DataFrame("", index=activities, columns=activities)

    for _, row in pairwise_df.iterrows():
        a1, a2 = row["activity_1"], row["activity_2"]
        delta_matrix.loc[a1, a2] = row["cliffs_delta"]
        delta_matrix.loc[a2, a1] = -row["cliffs_delta"]  # symmetric
        marker = "***" if row["dunn_p_bonferroni"] < 0.001 else \
                 "**" if row["dunn_p_bonferroni"] < 0.01 else \
                 "*" if row["dunn_p_bonferroni"] < 0.05 else "ns"
        sig_matrix.loc[a1, a2] = marker
        sig_matrix.loc[a2, a1] = marker

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        delta_matrix,
        annot=sig_matrix,
        fmt="s",
        cmap="RdBu_r",
        center=0,
        vmin=-1, vmax=1,
        square=True,
        linewidths=1,
        cbar_kws={"label": "Cliff's δ", "shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Pairwise Cliff's δ with Significance\n(* p<.05, ** p<.01, *** p<.001, ns = not significant)",
                 fontsize=13)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {output_path}")


def plot_lineage_distribution(df, output_path):
    """Stacked histogram showing lineage length distribution per activity."""
    activities = df["activity_name"].unique()
    max_len = int(df["lineage_length"].max())

    fig, axes = plt.subplots(len(activities), 1, figsize=(12, 3 * len(activities)),
                              sharex=True)
    if len(activities) == 1:
        axes = [axes]

    for ax, activity in zip(axes, sorted(activities)):
        subset = df[df["activity_name"] == activity]["lineage_length"]
        ax.hist(subset, bins=range(0, max_len + 2), color=sns.color_palette("viridis", len(activities))[
            sorted(activities).index(activity)], edgecolor="white", alpha=0.85)
        ax.set_ylabel("Count", fontsize=10)
        ax.set_title(f"{activity}  (n={len(subset)}, median={subset.median():.0f})",
                     fontsize=11, loc="left")
        ax.axvline(subset.median(), color="red", linestyle="--", linewidth=1.5, label="median")
        ax.legend(fontsize=8)

    axes[-1].set_xlabel("Lineage Length", fontsize=12)
    plt.suptitle("Lineage Length Distribution per SE Activity", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {output_path}")


def plot_task_within_activity(df, output_path):
    """Nested box plot: tasks within each activity, to show within-activity variance."""
    # Limit to top-3 tasks per activity by model count
    top_tasks = (
        df.groupby(["activity_name", "task_id"])
        .size()
        .reset_index(name="count")
        .sort_values(["activity_name", "count"], ascending=[True, False])
        .groupby("activity_name")
        .head(3)
    )
    filtered = df[df["task_id"].isin(top_tasks["task_id"])]

    activities = sorted(filtered["activity_name"].unique())
    n_activities = len(activities)

    fig, axes = plt.subplots(1, n_activities, figsize=(5 * n_activities, 6), sharey=True)
    if n_activities == 1:
        axes = [axes]

    for ax, activity in zip(axes, activities):
        subset = filtered[filtered["activity_name"] == activity]
        task_order = (subset.groupby("task_name")["lineage_length"]
                      .median().sort_values(ascending=False).index.tolist())
        sns.boxplot(
            data=subset,
            y="task_name",
            x="lineage_length",
            order=task_order,
            palette="pastel",
            fliersize=2,
            ax=ax,
        )
        ax.set_title(activity, fontsize=12, fontweight="bold")
        ax.set_xlabel("Lineage Length", fontsize=10)
        ax.set_ylabel("")

    plt.suptitle("Top-3 Tasks per Activity: Lineage Length", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {output_path}")


def group_tasks_by_lineage(df, threshold=LINEAGE_LONG_THRESHOLD):
    """Group tasks into 'short' and 'long' lineage categories by median lineage length.

    Returns a DataFrame with columns: task_id, task_name, activity_name, n_models,
    median_lineage, category ('short'|'long').
    """
    task_stats = (
        df.groupby(["task_id", "task_name", "activity_name"])["lineage_length"]
        .agg(n_models="count", median_lineage="median")
        .reset_index()
    )
    task_stats["category"] = np.where(task_stats["median_lineage"] >= threshold, "long", "short")
    return task_stats


def plot_task_groupings(task_stats, output_path):
    """Plot counts of short vs long tasks per activity and overall proportions."""
    # Per-activity stacked bar: counts of short/long tasks
    per_activity = (
        task_stats.groupby(["activity_name", "category"])['task_id']
        .nunique()
        .unstack(fill_value=0)
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [2, 1]})

    per_activity.plot(kind="bar", stacked=True, ax=axes[0], colormap="Set2")
    axes[0].set_xlabel("SE Activity")
    axes[0].set_ylabel("Number of Tasks")
    axes[0].set_title("Tasks by Lineage Category (per Activity)")
    axes[0].legend(title="Category", fontsize=10)

    # Overall proportions pie
    overall_counts = task_stats["category"].value_counts()
    axes[1].pie(overall_counts, labels=overall_counts.index, autopct="%.1f%%", colors=["#66c2a5", "#fc8d62"])
    axes[1].set_title("Overall Task Proportions: Short vs Long")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {output_path}")


def plot_overall_distribution(df, output_path):
    """Overall distribution of lineage depths across all SE models."""
    lineage_data = df["lineage_length"].values
    max_len = int(df["lineage_length"].max())

    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Create histogram with activity-based coloring overlay
    ax.hist(lineage_data, bins=range(0, max_len + 2), color="steelblue", 
            edgecolor="white", alpha=0.75, linewidth=1.2)
    
    # Add statistics to the plot
    mean_val = np.mean(lineage_data)
    median_val = np.median(lineage_data)
    std_val = np.std(lineage_data)
    
    ax.axvline(mean_val, color="red", linestyle="--", linewidth=2.5, label=f"Mean = {mean_val:.2f}")
    ax.axvline(median_val, color="orange", linestyle="--", linewidth=2.5, label=f"Median = {median_val:.1f}")
    
    # Add text box with statistics
    stats_text = f"Mean = {mean_val:.2f}\nMedian = {median_val:.1f}\nSD = {std_val:.2f}\nMin = {int(lineage_data.min())}\nMax = {int(lineage_data.max())}"
    ax.text(0.98, 0.97, stats_text, transform=ax.transAxes, 
            fontsize=11, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.85, pad=0.7))
    
    ax.set_xlabel("Lineage Depth (Length)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Frequency", fontsize=13, fontweight="bold")
    ax.set_title("Distribution of Lineage Depths Across All SE Models", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, loc="upper left", framealpha=0.95)
    ax.grid(axis="y", alpha=0.3, linestyle=":")
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {output_path}")


def print_lineage_depth_analysis(analysis_results):
    """Print comprehensive lineage depth analysis results."""
    overall = analysis_results["overall_stats"]
    depths = analysis_results["depth_categories"]
    shape = analysis_results["distribution_shape"]
    activities = analysis_results["activity_breakdown"]
    
    print("\n" + "─" * 70)
    print("OVERALL LINEAGE DEPTH STATISTICS")
    print("─" * 70)
    print(f"  Total models (deduplicated)  : {overall['n_total']}")
    print(f"  Mean lineage depth           : {overall['mean']:.2f}")
    print(f"  Median lineage depth         : {overall['median']:.1f}")
    print(f"  Std Dev                      : {overall['std']:.2f}")
    print(f"  Range                        : [{overall['min']}, {overall['max']}]")
    print(f"  IQR (Q25-Q75)                : {overall['q25']:.1f} - {overall['q75']:.1f}")
    
    print("\n" + "─" * 70)
    print("DEPTH CATEGORY BREAKDOWN")
    print("─" * 70)
    print(f"  Depth 0 (Original models)    : {depths['depth_0_count']:>6} ({depths['depth_0_pct']:>5.1f}%)")
    print(f"  Depth 1 (Single-step derived): {depths['depth_1_count']:>6} ({depths['depth_1_pct']:>5.1f}%)")
    print(f"  Depth 2-5 (Multi-step)       : {depths['depth_2_to_5_count']:>6} ({depths['depth_2_to_5_pct']:>5.1f}%)")
    print(f"  Depth 5+ (Deep lineage)      : {depths['depth_5_plus_count']:>6} ({depths['depth_5_plus_pct']:>5.1f}%)")
    
    print("\n" + "─" * 70)
    print("DISTRIBUTION CHARACTERISTICS")
    print("─" * 70)
    print(f"  Skewness                     : {overall['skewness']:.3f} ({shape['skewness_interpretation']})")
    print(f"  Kurtosis                     : {overall['kurtosis']:.3f} ({shape['kurtosis_interpretation']})")
    print(f"  Heavy-tailed (top 10%)       : {shape['heavy_tail_pct']:.1f}% of values")
    print(f"  Concentrated (±1 SD)         : {shape['concentrated_within_1sd_pct']:.1f}% of values")
    
    print("\n" + "─" * 70)
    print("PER-ACTIVITY LINEAGE DEPTH SUMMARY")
    print("─" * 70)
    print(f"\n{activities[['activity_name', 'n_models', 'mean_depth', 'median_depth', 'max_depth', 'pct_depth_0', 'pct_depth_1', 'pct_depth_2plus']].to_string(index=False)}")


# ═════════════════════════════════════════════
# MAIN PIPELINE
# ═════════════════════════════════════════════

def main():
    print("=" * 60)
    print("RQ: Lineage Length by SE Activity — Experiment")
    print("=" * 60)

    # ── Connect & extract ──
    print("\n[1/7] Connecting to Neo4j and extracting data...")
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    try:
        driver.verify_connectivity()
        print("  ✓ Connected")
    except Exception as e:
        print(f"  ✗ Connection failed: {e}")
        return

    df = get_lineage_data_by_activity(driver)
    driver.close()

    print(f"  ✓ {len(df)} model-task-activity records")
    print(f"  ✓ {df['model_id'].nunique()} unique models")
    print(f"  ✓ {df['task_id'].nunique()} SE tasks")
    print(f"  ✓ {df['activity_name'].nunique()} SE activities")

    # Deduplicate: a model mapped to multiple tasks in the same activity
    # should only count once per activity for the omnibus test
    df_dedup = df.drop_duplicates(subset=["model_id", "activity_name"])
    print(f"  ✓ {len(df_dedup)} records after dedup (model × activity)")

    # ── Task breakdown ──
    print("\n[2/7] Activity composition breakdown...")
    breakdown = compute_task_breakdown(df)
    breakdown_path = os.path.join(OUTPUT_DIR, "activity_task_breakdown.csv")
    breakdown[["activity_name", "n_models", "n_tasks"]].to_csv(breakdown_path, index=False)
    print(f"  → Saved: {breakdown_path}")
    print(f"\n{breakdown[['activity_name', 'n_models', 'n_tasks']].to_string(index=False)}")

    # ── Descriptive stats ──
    print("\n[3/7] Descriptive statistics per activity...")
    stats_df = compute_descriptive_stats(df_dedup)
    stats_path = os.path.join(OUTPUT_DIR, "descriptive_stats_activity.csv")
    stats_df.to_csv(stats_path, index=False, float_format="%.3f")
    print(f"  → Saved: {stats_path}")
    print(f"\n{stats_df[['activity_name', 'n', 'median', 'mean', 'std', 'iqr', 'pct_zero']].to_string(index=False)}")

    # ── Comprehensive lineage depth analysis ──
    print("\n[3b/7] Comprehensive lineage depth analysis...")
    depth_analysis = compute_lineage_depth_analysis(df_dedup)
    depth_analysis_path = os.path.join(OUTPUT_DIR, "lineage_depth_analysis.csv")
    depth_analysis["activity_breakdown"].to_csv(depth_analysis_path, index=False, float_format="%.2f")
    print_lineage_depth_analysis(depth_analysis)

    # ── Kruskal-Wallis ──
    print("\n[4/7] Kruskal-Wallis H test across activities...")
    kw = run_kruskal_wallis(df_dedup)
    print(f"  H statistic : {kw['H_statistic']:.4f}")
    print(f"  p-value     : {kw['p_value']:.2e}")
    print(f"  η²          : {kw['eta_squared']:.4f} ({kw['eta_magnitude']})")
    print(f"  k groups    : {kw['k_groups']}")
    print(f"  n total     : {kw['n_total']}")
    print(f"  Significant : {'YES' if kw['significant'] else 'NO'} (α={ALPHA})")

    kw_path = os.path.join(OUTPUT_DIR, "kruskal_wallis_activity.csv")
    pd.DataFrame([kw]).to_csv(kw_path, index=False)

    # ── Post-hoc ──
    if kw["significant"]:
        print("\n[5/7] Dunn's post-hoc + Mann-Whitney U + Cliff's δ (all pairs)...")
        dunn_matrix = run_dunns_test(df_dedup)
        dunn_path = os.path.join(OUTPUT_DIR, "dunn_matrix_activity.csv")
        dunn_matrix.to_csv(dunn_path, float_format="%.4e")

        pairwise_df = run_all_pairwise(df_dedup, dunn_matrix)
        pairwise_path = os.path.join(OUTPUT_DIR, "pairwise_all_activity.csv")
        pairwise_df.to_csv(pairwise_path, index=False, float_format="%.4f")
        print(f"  → Saved: {pairwise_path}")

        sig_count = pairwise_df["significant_dunn"].sum()
        total_pairs = len(pairwise_df)
        print(f"  ✓ {sig_count}/{total_pairs} pairs significant after Bonferroni")
        print(f"\n{pairwise_df[['activity_1', 'activity_2', 'median_1', 'median_2', 'dunn_p_bonferroni', 'cliffs_delta', 'effect_magnitude']].to_string(index=False)}")
    else:
        print("\n[5/7] Skipping post-hoc (omnibus not significant)")
        pairwise_df = None

    # ── Visualizations ──
    print("\n[6/7] Generating visualizations...")
    plot_boxplot(df_dedup, stats_df, os.path.join(OUTPUT_DIR, "boxplot_activity.png"))
    plot_violin(df_dedup, stats_df, os.path.join(OUTPUT_DIR, "violin_activity.png"))
    plot_lineage_distribution(df_dedup, os.path.join(OUTPUT_DIR, "histogram_activity.png"))
    plot_task_within_activity(df, os.path.join(OUTPUT_DIR, "nested_task_activity.png"))
    plot_overall_distribution(df_dedup, os.path.join(OUTPUT_DIR, "overall_lineage_distribution.png"))

    # Group tasks into short vs long and visualize
    print("\n[6b/7] Grouping tasks by lineage length and plotting...")
    task_stats = group_tasks_by_lineage(df_dedup, threshold=LINEAGE_LONG_THRESHOLD)
    task_stats_path = os.path.join(OUTPUT_DIR, "task_groupings_by_lineage.csv")
    task_stats.to_csv(task_stats_path, index=False)
    print(f"  → Saved: {task_stats_path}")
    plot_task_groupings(task_stats, os.path.join(OUTPUT_DIR, "task_groupings_activity.png"))

    if pairwise_df is not None:
        plot_significance_heatmap(pairwise_df, os.path.join(OUTPUT_DIR, "cliffs_delta_heatmap.png"))

    # ── LaTeX-ready summary table ──
    print("\n[7/7] Generating LaTeX table...")
    latex = generate_latex_table(stats_df, kw, pairwise_df)
    latex_path = os.path.join(OUTPUT_DIR, "table_activity_summary.tex")
    with open(latex_path, "w") as f:
        f.write(latex)
    print(f"  → Saved: {latex_path}")

    # ── Done ──
    print("\n" + "=" * 60)
    print("EXPERIMENT COMPLETE")
    print("=" * 60)
    print(f"All outputs in: {OUTPUT_DIR}/")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        print(f"  - {f}")


def generate_latex_table(stats_df, kw, pairwise_df):
    """Generate a LaTeX table summarizing descriptive stats."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Lineage length distribution by SE activity.}",
        r"\label{tab:lineage_activity}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Activity & $n$ & Median & Mean & SD & IQR & \% Zero \\",
        r"\midrule",
    ]
    for _, row in stats_df.iterrows():
        lines.append(
            f"  {row['activity_name']} & {int(row['n'])} & "
            f"{row['median']:.1f} & {row['mean']:.2f} & {row['std']:.2f} & "
            f"{row['iqr']:.1f} & {row['pct_zero']:.1f}\\% \\\\"
        )
    lines.append(r"\midrule")
    lines.append(
        f"  \\multicolumn{{7}}{{l}}{{Kruskal--Wallis: "
        f"$H={kw['H_statistic']:.2f}$, $p={kw['p_value']:.2e}$, "
        f"$\\eta^2={kw['eta_squared']:.4f}$ ({kw['eta_magnitude']})}} \\\\"
    )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


if __name__ == "__main__":
    main()