"""
RQ: Model Lineage Length Distribution
======================================
How does model lineage length vary across SE tasks,
and are the differences statistically significant?

Experiment pipeline:
  1. Extract lineage length per SEModel from Neo4j
  2. Filter to tasks with > 20 models
  3. Descriptive statistics per task
  4. Kruskal-Wallis omnibus test
  5. Dunn's post-hoc pairwise tests (Bonferroni correction)
  6. Cliff's delta effect sizes for key pairs
  7. Visualizations (box plots, violin plots, heatmap)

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
# CONFIG — adjust these to your environment
# ─────────────────────────────────────────────4
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "01234567")
MIN_MODELS_PER_TASK = 0
ALPHA = 0.05
OUTPUT_DIR = "rq_lineage_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)
LINEAGE_LONG_THRESHOLD = 2  # median lineage >= this considered 'long'


# ═════════════════════════════════════════════
# STEP 0: Neo4j connection & data extraction
# ═════════════════════════════════════════════

def get_lineage_data(driver):
    """
    For each SEModel, compute lineage length (longest path to root ancestor)
    and return it alongside the SE task(s) it is suitable for.
    """
    query = """
    // First, get all SE tasks with more than 5 models
    MATCH (m:SEModel)-[:SUITABLE_FOR]->(t:SETask)
    WITH t, count(m) AS model_count
    WHERE model_count > 5

    // For each qualifying task, get models and their lineage lengths
    WITH collect(t) AS qualifying_tasks
    UNWIND qualifying_tasks AS t
    MATCH (m:SEModel)-[:SUITABLE_FOR]->(t)

    // Compute lineage length: longest chain to a root ancestor
    OPTIONAL MATCH path = (m)-[:IS_FINETUNED_FROM|IS_QUANTIZED_FROM|IS_ADAPTER_OF|IS_MERGE_OF*]->(ancestor)
    WHERE NOT (ancestor)-[:IS_FINETUNED_FROM|IS_QUANTIZED_FROM|IS_ADAPTER_OF|IS_MERGE_OF]->()

    WITH m, t, COALESCE(MAX(length(path)), 0) AS lineage_length

    RETURN
        m.id AS model_id,
        t.id AS task_id,
        t.id AS task_name,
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
                "lineage_length": record["lineage_length"],
            })
    return pd.DataFrame(records)


def get_task_activities(driver):
    """Get the SEActivity mapping for each SETask (for grouped analysis)."""
    query = """
    MATCH (t:SETask)-[:USED_FOR]->(a:SEActivity)
    RETURN t.id AS task_id, a.id AS activity_name
    """
    records = []
    with driver.session() as session:
        result = session.run(query)
        for record in result:
            records.append({
                "task_id": record["task_id"],
                "activity_name": record["activity_name"],
            })
    return pd.DataFrame(records)


# ═════════════════════════════════════════════
# STEP 1: Statistical helper functions
# ═════════════════════════════════════════════

def cliffs_delta(x, y):
    """Compute Cliff's delta effect size between two samples."""
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return 0.0, "negligible"
    # Vectorized computation
    more = np.sum(np.array(x)[:, None] > np.array(y)[None, :])
    less = np.sum(np.array(x)[:, None] < np.array(y)[None, :])
    delta = (more - less) / (n1 * n2)
    # Interpret magnitude (Romano et al. 2006)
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
    """Compute eta-squared effect size for Kruskal-Wallis test."""
    return (h_stat - k + 1) / (n - k)


# ═════════════════════════════════════════════
# STEP 2: Descriptive statistics
# ═════════════════════════════════════════════

def compute_descriptive_stats(df):
    """Compute descriptive stats for lineage length per task."""
    stats_df = df.groupby("task_id")["lineage_length"].agg(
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

    # Add IQR
    stats_df["iqr"] = stats_df["q75"] - stats_df["q25"]

    # Merge task names
    task_names = df[["task_id", "task_name"]].drop_duplicates()
    stats_df = stats_df.merge(task_names, on="task_id")

    return stats_df.sort_values("median", ascending=False)


# ═════════════════════════════════════════════
# STEP 3: Omnibus test (Kruskal-Wallis)
# ═════════════════════════════════════════════

def run_kruskal_wallis(df):
    """Run Kruskal-Wallis H test across tasks."""
    groups = [group["lineage_length"].values for _, group in df.groupby("task_id")]
    k = len(groups)
    n = sum(len(g) for g in groups)

    h_stat, p_value = stats.kruskal(*groups)
    eta_sq = kruskal_wallis_eta_squared(h_stat, n, k)

    # Interpret eta-squared (Cohen's benchmarks adapted)
    if eta_sq < 0.01:
        eta_magnitude = "negligible"
    elif eta_sq < 0.06:
        eta_magnitude = "small"
    elif eta_sq < 0.14:
        eta_magnitude = "medium"
    else:
        eta_magnitude = "large"

    result = {
        "H_statistic": h_stat,
        "p_value": p_value,
        "k_groups": k,
        "n_total": n,
        "eta_squared": eta_sq,
        "eta_magnitude": eta_magnitude,
        "significant": p_value < ALPHA,
    }
    return result


# ═════════════════════════════════════════════
# STEP 4: Post-hoc pairwise (Dunn's test)
# ═════════════════════════════════════════════

def run_dunns_test(df):
    """Run Dunn's test with Bonferroni correction."""
    dunn_result = sp.posthoc_dunn(
        df,
        val_col="lineage_length",
        group_col="task_id",
        p_adjust="bonferroni",
    )
    return dunn_result


# ═════════════════════════════════════════════
# STEP 5: Cliff's delta for top pairs
# ═════════════════════════════════════════════

def compute_pairwise_cliffs_delta(df, dunn_matrix, top_n=20):
    """Compute Cliff's delta for the top-N most significant pairs from Dunn's test."""
    tasks = dunn_matrix.index.tolist()
    pairs = []

    for t1, t2 in itertools.combinations(tasks, 2):
        p_val = dunn_matrix.loc[t1, t2]
        if p_val < ALPHA:
            x = df[df["task_id"] == t1]["lineage_length"].values
            y = df[df["task_id"] == t2]["lineage_length"].values
            delta, magnitude = cliffs_delta(x, y)
            pairs.append({
                "task_1": t1,
                "task_2": t2,
                "p_value_dunn": p_val,
                "cliffs_delta": delta,
                "magnitude": magnitude,
            })

    pairs_df = pd.DataFrame(pairs)
    if len(pairs_df) > 0:
        pairs_df = pairs_df.sort_values("p_value_dunn").head(top_n)
    return pairs_df


# ═════════════════════════════════════════════
# STEP 6: Activity-level analysis
# ═════════════════════════════════════════════

def run_activity_level_analysis(df):
    """Run Kruskal-Wallis at the SE Activity level."""
    if "activity_name" not in df.columns or df["activity_name"].isna().all():
        return None

    activity_df = df.dropna(subset=["activity_name"])
    activity_counts = activity_df.groupby("activity_name").size()
    valid_activities = activity_counts[activity_counts >= MIN_MODELS_PER_TASK].index
    activity_df = activity_df[activity_df["activity_name"].isin(valid_activities)]

    if activity_df["activity_name"].nunique() < 2:
        return None

    groups = [g["lineage_length"].values for _, g in activity_df.groupby("activity_name")]
    k = len(groups)
    n = sum(len(g) for g in groups)
    h_stat, p_value = stats.kruskal(*groups)
    eta_sq = kruskal_wallis_eta_squared(h_stat, n, k)

    # Descriptive stats per activity
    activity_stats = activity_df.groupby("activity_name")["lineage_length"].agg(
        n="count", median="median", mean="mean", std="std"
    ).reset_index()

    return {
        "H_statistic": h_stat,
        "p_value": p_value,
        "eta_squared": eta_sq,
        "significant": p_value < ALPHA,
        "descriptive": activity_stats,
        "data": activity_df,
    }


# ═════════════════════════════════════════════
# STEP 7: Visualizations
# ═════════════════════════════════════════════

def plot_boxplot(df, stats_df, output_path):
    """Box plot of lineage length by task, ordered by median."""
    task_order = stats_df.sort_values("median", ascending=False)["task_id"].tolist()

    fig, ax = plt.subplots(figsize=(14, max(6, len(task_order) * 0.4)))
    sns.boxplot(
        data=df[df["task_id"].isin(task_order)],
        y="task_id",
        x="lineage_length",
        order=task_order,
        palette="viridis",
        fliersize=2,
        ax=ax,
    )
    ax.set_xlabel("Lineage Length", fontsize=12)
    ax.set_ylabel("SE Task", fontsize=12)
    ax.set_title("Distribution of Model Lineage Length by SE Task", fontsize=14)
    ax.tick_params(axis="y", labelsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → Saved box plot: {output_path}")


def plot_violin(df, stats_df, output_path):
    """Violin plot of lineage length by task, ordered by median."""
    task_order = stats_df.sort_values("median", ascending=False)["task_id"].tolist()

    fig, ax = plt.subplots(figsize=(14, max(6, len(task_order) * 0.4)))
    sns.violinplot(
        data=df[df["task_id"].isin(task_order)],
        y="task_id",
        x="lineage_length",
        order=task_order,
        palette="mako",
        inner="quartile",
        cut=0,
        ax=ax,
    )
    ax.set_xlabel("Lineage Length", fontsize=12)
    ax.set_ylabel("SE Task", fontsize=12)
    ax.set_title("Violin Plot of Model Lineage Length by SE Task", fontsize=14)
    ax.tick_params(axis="y", labelsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → Saved violin plot: {output_path}")


def plot_dunn_heatmap(dunn_matrix, output_path):
    """Heatmap of Dunn's test p-values."""
    # Apply -log10 transform for better visualization
    log_matrix = -np.log10(dunn_matrix.clip(lower=1e-300))

    fig, ax = plt.subplots(figsize=(max(10, len(dunn_matrix) * 0.6),
                                     max(8, len(dunn_matrix) * 0.5)))
    sns.heatmap(
        log_matrix,
        cmap="YlOrRd",
        ax=ax,
        xticklabels=True,
        yticklabels=True,
        cbar_kws={"label": "-log₁₀(p-value)"},
    )
    ax.set_title("Dunn's Post-Hoc Test: Pairwise Significance (-log₁₀ p-values)", fontsize=13)
    ax.tick_params(axis="both", labelsize=7, rotation=45)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → Saved Dunn's heatmap: {output_path}")


def plot_activity_boxplot(activity_data, output_path):
    """Box plot at the SE Activity level."""
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(
        data=activity_data,
        x="activity_name",
        y="lineage_length",
        palette="Set2",
        ax=ax,
    )
    ax.set_xlabel("SE Activity", fontsize=12)
    ax.set_ylabel("Lineage Length", fontsize=12)
    ax.set_title("Model Lineage Length by SE Activity", fontsize=14)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → Saved activity box plot: {output_path}")


def group_tasks_by_lineage(df, threshold=LINEAGE_LONG_THRESHOLD):
    """Group tasks into 'short' and 'long' based on median lineage length.

    Returns a DataFrame with `task_id`, `task_name`, `n_models`, `median_lineage`, `category`.
    """
    task_stats = (
        df.groupby(["task_id", "task_name"])['lineage_length']
        .agg(n_models='count', median_lineage='median')
        .reset_index()
    )
    task_stats['category'] = np.where(task_stats['median_lineage'] >= threshold, 'long', 'short')
    return task_stats


def plot_grouped_task_boxplot(df, task_stats, output_path, max_tasks=None):
    """Boxplot of lineage length by task, coloring boxes by short/long category and showing task names."""
    # Optionally limit number of tasks for readability
    ordered = task_stats.sort_values('median_lineage', ascending=False)
    if max_tasks is not None:
        ordered = ordered.head(max_tasks)

    task_order = ordered['task_id'].tolist()

    # build palette mapping per task
    color_short = '#66c2a5'
    color_long = '#fc8d62'
    palette = {row['task_id']: (color_long if row['category']=='long' else color_short)
               for _, row in ordered.iterrows()}

    fig, ax = plt.subplots(figsize=(14, max(6, len(task_order) * 0.35)))
    sns.boxplot(
        data=df[df['task_id'].isin(task_order)],
        y='task_id',
        x='lineage_length',
        order=task_order,
        palette=palette,
        fliersize=2,
        ax=ax,
    )

    # Replace y-tick labels with task names for readability
    id_to_name = dict(zip(task_stats['task_id'], task_stats['task_name']))
    ylabels = [id_to_name.get(t, t) for t in task_order]
    ax.set_yticklabels(ylabels, fontsize=8)

    # Add legend handles
    import matplotlib.patches as mpatches
    handles = [mpatches.Patch(color=color_short, label='short (median < %s)' % LINEAGE_LONG_THRESHOLD),
               mpatches.Patch(color=color_long, label='long (median >= %s)' % LINEAGE_LONG_THRESHOLD)]
    ax.legend(handles=handles, loc='upper right', fontsize=10)

    ax.set_xlabel('Lineage Length', fontsize=12)
    ax.set_ylabel('SE Task', fontsize=12)
    ax.set_title('Tasks grouped by median lineage (short vs long)', fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  → Saved grouped task boxplot: {output_path}")


# ═════════════════════════════════════════════
# STEP 8: Sensitivity analysis
# ═════════════════════════════════════════════

def run_sensitivity(df, thresholds=[20, 30, 50]):
    """Re-run Kruskal-Wallis at different min-model thresholds."""
    results = []
    for threshold in thresholds:
        task_counts = df.groupby("task_id").size()
        valid_tasks = task_counts[task_counts >= threshold].index
        filtered = df[df["task_id"].isin(valid_tasks)]

        if filtered["task_id"].nunique() < 2:
            results.append({
                "threshold": threshold,
                "n_tasks": filtered["task_id"].nunique(),
                "n_models": len(filtered),
                "H_statistic": None,
                "p_value": None,
                "eta_squared": None,
            })
            continue

        groups = [g["lineage_length"].values for _, g in filtered.groupby("task_id")]
        k = len(groups)
        n = sum(len(g) for g in groups)
        h_stat, p_value = stats.kruskal(*groups)
        eta_sq = kruskal_wallis_eta_squared(h_stat, n, k)

        results.append({
            "threshold": threshold,
            "n_tasks": k,
            "n_models": n,
            "H_statistic": round(h_stat, 4),
            "p_value": p_value,
            "eta_squared": round(eta_sq, 4),
        })
    return pd.DataFrame(results)


# ═════════════════════════════════════════════
# MAIN PIPELINE
# ═════════════════════════════════════════════

def main():
    print("=" * 60)
    print("RQ: Model Lineage Length Distribution Experiment")
    print("=" * 60)

    # ── Connect to Neo4j ──
    print("\n[1/8] Connecting to Neo4j and extracting data...")
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    try:
        driver.verify_connectivity()
        print("  ✓ Connected to Neo4j")
    except Exception as e:
        print(f"  ✗ Connection failed: {e}")
        return

    df = get_lineage_data(driver)
    print(f"  ✓ Extracted {len(df)} model-task records")
    print(f"  ✓ {df['task_id'].nunique()} tasks with > {MIN_MODELS_PER_TASK} models")
    print(f"  ✓ {df['model_id'].nunique()} unique models")

    # Fetch activity mappings
    activity_df = get_task_activities(driver)
    if len(activity_df) > 0:
        df = df.merge(activity_df, on="task_id", how="left")
        print(f"  ✓ Mapped {df['activity_name'].notna().sum()} records to SE activities")
    driver.close()

    # ── Descriptive statistics ──
    print("\n[2/8] Computing descriptive statistics...")
    stats_df = compute_descriptive_stats(df)
    stats_path = os.path.join(OUTPUT_DIR, "descriptive_stats.csv")
    stats_df.to_csv(stats_path, index=False, float_format="%.3f")
    print(f"  → Saved: {stats_path}")
    print(f"\n{stats_df[['task_id', 'n', 'median', 'mean', 'std', 'iqr', 'pct_zero']].to_string(index=False)}")

    # ── Kruskal-Wallis omnibus test ──
    print("\n[3/8] Running Kruskal-Wallis H test...")
    kw_result = run_kruskal_wallis(df)
    print(f"  H statistic : {kw_result['H_statistic']:.4f}")
    print(f"  p-value     : {kw_result['p_value']:.2e}")
    print(f"  η² (eta-sq) : {kw_result['eta_squared']:.4f} ({kw_result['eta_magnitude']})")
    print(f"  k groups    : {kw_result['k_groups']}")
    print(f"  n total     : {kw_result['n_total']}")
    print(f"  Significant : {'YES' if kw_result['significant'] else 'NO'} (α={ALPHA})")

    # Save omnibus results
    kw_path = os.path.join(OUTPUT_DIR, "kruskal_wallis_result.csv")
    pd.DataFrame([kw_result]).to_csv(kw_path, index=False)

    # ── Post-hoc: Dunn's test ──
    if kw_result["significant"]:
        print("\n[4/8] Running Dunn's post-hoc test (Bonferroni correction)...")
        dunn_matrix = run_dunns_test(df)
        dunn_path = os.path.join(OUTPUT_DIR, "dunn_pvalues_matrix.csv")
        dunn_matrix.to_csv(dunn_path, float_format="%.4e")
        print(f"  → Saved: {dunn_path}")

        sig_pairs = (dunn_matrix < ALPHA).sum().sum() // 2  # symmetric matrix
        total_pairs = len(dunn_matrix) * (len(dunn_matrix) - 1) // 2
        print(f"  ✓ {sig_pairs}/{total_pairs} pairs significant after correction")

        # ── Cliff's delta for significant pairs ──
        print("\n[5/8] Computing Cliff's delta for significant pairs...")
        cliff_df = compute_pairwise_cliffs_delta(df, dunn_matrix, top_n=30)
        cliff_path = os.path.join(OUTPUT_DIR, "cliffs_delta_pairs.csv")
        cliff_df.to_csv(cliff_path, index=False, float_format="%.4f")
        print(f"  → Saved: {cliff_path}")
        if len(cliff_df) > 0:
            print(f"\n  Top significant pairs with effect sizes:")
            print(cliff_df[["task_1", "task_2", "p_value_dunn", "cliffs_delta", "magnitude"]]
                  .head(10).to_string(index=False))
    else:
        print("\n[4/8] Skipping Dunn's test (omnibus not significant)")
        print("[5/8] Skipping Cliff's delta")
        dunn_matrix = None

    # ── Activity-level analysis ──
    print("\n[6/8] Running activity-level analysis...")
    activity_result = run_activity_level_analysis(df)
    if activity_result:
        print(f"  H statistic : {activity_result['H_statistic']:.4f}")
        print(f"  p-value     : {activity_result['p_value']:.2e}")
        print(f"  η²          : {activity_result['eta_squared']:.4f}")
        print(f"  Significant : {'YES' if activity_result['significant'] else 'NO'}")
        print(f"\n{activity_result['descriptive'].to_string(index=False)}")
        activity_result["descriptive"].to_csv(
            os.path.join(OUTPUT_DIR, "activity_descriptive_stats.csv"),
            index=False, float_format="%.3f",
        )
    else:
        print("  ⚠ Not enough activity data for analysis")

    # ── Visualizations ──
    print("\n[7/8] Generating visualizations...")
    plot_boxplot(df, stats_df, os.path.join(OUTPUT_DIR, "boxplot_lineage_by_task.png"))
    plot_violin(df, stats_df, os.path.join(OUTPUT_DIR, "violin_lineage_by_task.png"))

    if dunn_matrix is not None:
        plot_dunn_heatmap(dunn_matrix, os.path.join(OUTPUT_DIR, "dunn_heatmap.png"))

    if activity_result:
        plot_activity_boxplot(
            activity_result["data"],
            os.path.join(OUTPUT_DIR, "boxplot_lineage_by_activity.png"),
        )

    # ── Group tasks by lineage (short vs long) and visualize
    print("\n[7b/8] Grouping tasks by median lineage and plotting grouped boxplot...")
    task_groupings = group_tasks_by_lineage(df, threshold=LINEAGE_LONG_THRESHOLD)
    tg_path = os.path.join(OUTPUT_DIR, "task_groupings_by_lineage.csv")
    task_groupings.to_csv(tg_path, index=False)
    print(f"  → Saved: {tg_path}")
    plot_grouped_task_boxplot(df, task_groupings, os.path.join(OUTPUT_DIR, "grouped_tasks_boxplot.png"), max_tasks=80)

    # ── Sensitivity analysis ──
    print("\n[8/8] Running sensitivity analysis (thresholds: 20, 30, 50)...")
    sensitivity_df = run_sensitivity(df, thresholds=[20, 30, 50])
    sens_path = os.path.join(OUTPUT_DIR, "sensitivity_analysis.csv")
    sensitivity_df.to_csv(sens_path, index=False)
    print(f"  → Saved: {sens_path}")
    print(f"\n{sensitivity_df.to_string(index=False)}")

    # ── Summary ──
    print("\n" + "=" * 60)
    print("EXPERIMENT COMPLETE")
    print("=" * 60)
    print(f"All outputs saved to: {OUTPUT_DIR}/")
    print(f"  - descriptive_stats.csv")
    print(f"  - kruskal_wallis_result.csv")
    if kw_result["significant"]:
        print(f"  - dunn_pvalues_matrix.csv")
        print(f"  - cliffs_delta_pairs.csv")
        print(f"  - dunn_heatmap.png")
    if activity_result:
        print(f"  - activity_descriptive_stats.csv")
        print(f"  - boxplot_lineage_by_activity.png")
    print(f"  - boxplot_lineage_by_task.png")
    print(f"  - violin_lineage_by_task.png")
    print(f"  - sensitivity_analysis.csv")


if __name__ == "__main__":
    main()