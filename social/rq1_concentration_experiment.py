"""
================================================================================
RQ1 — Ownership Concentration Experiment
================================================================================
Research Question:
    How concentrated is model ownership across software engineering tasks
    in the Hugging Face ecosystem?

Metrics:
    1. Gini Coefficient        — inequality of ownership distribution
    2. HHI (Herfindahl-Hirschman Index) — market concentration
    3. Top-K Owner Coverage    — % of models held by top K owners
    4. Pareto Ratio            — does 20% of owners produce 80%+ of models?
    5. Contribution Distribution Stats — mean, median, std, skewness

Graph Schema Used:
    (User)-[:own]->(Model)-[:suitableFor]->(SETask)
    (User)-[:affiliated_with]->(Organization)
    (SEActivity)-[:usedFor]->(SETask)

Usage:
    1. Update NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD below
    2. Run: python rq1_concentration_experiment.py
    3. Outputs: CSV tables + PNG visualizations in ./rq1_results/
================================================================================
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from collections import defaultdict

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION — Update these to match your Neo4j instance
# ─────────────────────────────────────────────────────────────────────────────
NEO4J_URI      = "bolt://localhost:7687"   # Change if remote
NEO4J_USER     = "neo4j"                   # Your username
NEO4J_PASSWORD = "01234567"      # Your password
NEO4J_DATABASE = "neo4j"                   # Your database name

OUTPUT_DIR = "./rq1_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Top-K values to compute coverage for
TOP_K_VALUES = [1, 3, 5, 10, 20]

# Bus factor threshold (what % loss = "significant")
BUS_FACTOR_THRESHOLD = 0.50  # 50%


# ─────────────────────────────────────────────────────────────────────────────
# NEO4J CONNECTION
# ─────────────────────────────────────────────────────────────────────────────
try:
    from neo4j import GraphDatabase
    HAS_NEO4J = True
except ImportError:
    HAS_NEO4J = False
    print("⚠  neo4j driver not installed. Will use demo data for illustration.")
    print("   Install with: pip install neo4j")


def get_driver():
    """Create Neo4j driver connection."""
    if not HAS_NEO4J:
        return None
    return GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


def run_query(driver, query, params=None):
    """Execute a Cypher query and return results as list of dicts."""
    with driver.session(database=NEO4J_DATABASE) as session:
        result = session.run(query, params or {})
        return [record.data() for record in result]


# ─────────────────────────────────────────────────────────────────────────────
# CYPHER QUERIES — All mapped to your graph schema
# ─────────────────────────────────────────────────────────────────────────────

# Query 1: Get model count per owner per SE task
# Path: (User)-[:PUBLISHED]->(Model)-[:SUITABLE_FOR]->(SETask)
QUERY_OWNER_DISTRIBUTION = """
MATCH (u)-[:PUBLISHED]->(m:Model)-[:SUITABLE_FOR]->(t:SETask)
WITH t.label AS task, u.username AS owner, COUNT(DISTINCT m) AS model_count
RETURN task, owner, model_count
ORDER BY task, model_count DESC
"""



# Query 3: Task-level summary
QUERY_TASK_SUMMARY = """
MATCH (t:SETask)<-[:SUITABLE_FOR]-(m:Model)<-[:PUBLISHED]-(u)
WITH t.label AS task,
     COUNT(DISTINCT m) AS total_models,
     COUNT(DISTINCT u) AS unique_owners
OPTIONAL MATCH (a:SEActivity)-[:usedFor]->(t2:SETask {label: task})
WITH task, total_models, unique_owners,
     COLLECT(DISTINCT a.label) AS activities
RETURN task, total_models, unique_owners, activities
ORDER BY total_models DESC
"""

# Query 4: Global ecosystem overview
QUERY_GLOBAL_OVERVIEW = """
MATCH (t:SETask)<-[:SUITABLE_FOR]-(m:Model)<-[:PUBLISHED]-(u)
RETURN COUNT(DISTINCT t) AS total_tasks,
       COUNT(DISTINCT m) AS total_models,
       COUNT(DISTINCT u) AS total_owners
"""


# ─────────────────────────────────────────────────────────────────────────────
# DEMO DATA — Used when Neo4j is not available (for testing/illustration)
# ─────────────────────────────────────────────────────────────────────────────
def generate_demo_data():
    """Generate realistic demo data mimicking HF ecosystem patterns."""
    print("\n📊 Using DEMO DATA for illustration.")
    print("   Replace with real Neo4j queries by updating connection settings.\n")

    np.random.seed(42)
    tasks = [
        "code_generation", "code_summarization", "bug_detection",
        "code_translation", "vulnerability_detection", "code_review",
        "test_generation", "code_completion", "program_repair",
        "clone_detection", "code_search", "type_inference"
    ]

    rows = []
    for task in tasks:
        # Power-law distribution: few owners have many models
        n_owners = np.random.randint(8, 80)
        # Zipf-like distribution
        raw = np.random.zipf(a=1.8, size=n_owners)
        model_counts = np.clip(raw, 1, 500).astype(int)

        for i, count in enumerate(model_counts):
            rows.append({
                "task": task,
                "owner": f"user_{task[:3]}_{i:03d}",
                "model_count": int(count)
            })

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# METRIC COMPUTATION FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def compute_gini(values):
    """
    Compute Gini coefficient for a distribution.
    
    Gini = (Σ_i Σ_j |x_i - x_j|) / (2 * n * Σ x_i)
    
    Interpretation:
        0.0 = perfect equality (all owners have same # models)
        1.0 = perfect inequality (one owner has everything)
        > 0.6 = high concentration (common in OSS ecosystems)
    """
    values = np.array(values, dtype=float)
    if len(values) == 0 or np.sum(values) == 0:
        return 0.0
    
    values = np.sort(values)
    n = len(values)
    index = np.arange(1, n + 1)
    return (2 * np.sum(index * values) - (n + 1) * np.sum(values)) / (n * np.sum(values))


def compute_hhi(values):
    """
    Compute Herfindahl-Hirschman Index.
    
    HHI = Σ (share_i)^2   where share_i = models_i / total_models
    
    Interpretation:
        < 0.15  = competitive (many contributors)
        0.15-0.25 = moderate concentration
        > 0.25  = high concentration
        1.0     = monopoly
    """
    values = np.array(values, dtype=float)
    total = np.sum(values)
    if total == 0:
        return 0.0
    shares = values / total
    return float(np.sum(shares ** 2))


def compute_topk_coverage(values, k):
    """
    Compute what % of total is held by the top K contributors.
    
    Returns: float between 0 and 100
    """
    values = np.sort(values)[::-1]  # descending
    total = np.sum(values)
    if total == 0:
        return 0.0
    top_k_sum = np.sum(values[:min(k, len(values))])
    return float(top_k_sum / total * 100)


def compute_pareto_ratio(values):
    """
    Compute Pareto ratio: what % of total do the top 20% of owners hold?
    
    Classic 80/20 rule check.
    Returns: float between 0 and 100
    """
    values = np.sort(values)[::-1]
    total = np.sum(values)
    if total == 0:
        return 0.0
    top_20pct_count = max(1, int(np.ceil(len(values) * 0.20)))
    top_20pct_sum = np.sum(values[:top_20pct_count])
    return float(top_20pct_sum / total * 100)


def compute_bus_factor(values, threshold=0.50):
    """
    Compute bus factor: minimum # of top owners whose removal
    causes > threshold% loss of models.
    
    Returns: int (bus factor number)
    """
    values = np.sort(values)[::-1]
    total = np.sum(values)
    if total == 0:
        return 0
    cumsum = np.cumsum(values)
    indices = np.where(cumsum / total >= threshold)[0]
    if len(indices) == 0:
        return len(values)
    return int(indices[0] + 1)


def compute_distribution_stats(values):
    """Compute summary statistics for a distribution."""
    values = np.array(values, dtype=float)
    from scipy import stats as sp_stats
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "skewness": float(sp_stats.skew(values)),
        "kurtosis": float(sp_stats.kurtosis(values)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# MAIN EXPERIMENT PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def step1_load_data():
    """Step 1: Load owner-task-model data from Neo4j or demo."""
    print("=" * 70)
    print("STEP 1: Loading Data")
    print("=" * 70)

    driver = None
    if HAS_NEO4J:
        try:
            driver = get_driver()
            # Test connection
            run_query(driver, "RETURN 1 AS test")
            print("✓ Connected to Neo4j")
        except Exception as e:
            print(f"✗ Neo4j connection failed: {e}")
            print("  Falling back to demo data...")
            driver = None

    if driver:
        # ── Real Neo4j queries ──
        print("  Running QUERY_OWNER_DISTRIBUTION...")
        raw = run_query(driver, QUERY_OWNER_DISTRIBUTION)
        df = pd.DataFrame(raw)

        print("  Running QUERY_TASK_SUMMARY...")
        summary_raw = run_query(driver, QUERY_TASK_SUMMARY)
        df_summary = pd.DataFrame(summary_raw)

        print("  Running QUERY_GLOBAL_OVERVIEW...")
        overview = run_query(driver, QUERY_GLOBAL_OVERVIEW)[0]

        driver.close()
        print(f"  ✓ Loaded {len(df)} owner-task rows")
        print(f"  ✓ Tasks: {overview['total_tasks']}, "
              f"Models: {overview['total_models']}, "
              f"Owners: {overview['total_owners']}")
    else:
        df = generate_demo_data()
        df_summary = None
        overview = None

    return df, df_summary, overview


def step2_compute_metrics(df):
    """Step 2: Compute all concentration metrics per task."""
    print("\n" + "=" * 70)
    print("STEP 2: Computing Concentration Metrics")
    print("=" * 70)

    results = []

    for task, group in df.groupby("task"):
        values = group["model_count"].values
        n_owners = len(values)
        total_models = int(np.sum(values))

        row = {
            "task": task,
            "total_models": total_models,
            "unique_owners": n_owners,
            "models_per_owner_mean": round(np.mean(values), 2),
            "models_per_owner_median": round(float(np.median(values)), 2),

            # ── Core metrics ──
            "gini": round(compute_gini(values), 4),
            "hhi": round(compute_hhi(values), 4),
            "pareto_ratio": round(compute_pareto_ratio(values), 2),
            "bus_factor": compute_bus_factor(values, BUS_FACTOR_THRESHOLD),
        }

        # ── Top-K coverage ──
        for k in TOP_K_VALUES:
            row[f"top{k}_coverage"] = round(compute_topk_coverage(values, k), 2)

        # ── Concentration category ──
        if row["hhi"] > 0.25:
            row["concentration_level"] = "HIGH"
        elif row["hhi"] > 0.15:
            row["concentration_level"] = "MODERATE"
        else:
            row["concentration_level"] = "LOW"

        results.append(row)
        print(f"  ✓ {task:30s} | Models={total_models:4d} | Contributors={n_owners:3d} | "
              f"Gini={row['gini']:.3f} | HHI={row['hhi']:.3f} | "
              f"BusFactor={row['bus_factor']:2d} | Top3={row['top3_coverage']:.1f}%")

    df_metrics = pd.DataFrame(results).sort_values("gini", ascending=False)
    return df_metrics


def step3_generate_visualizations(df_raw, df_metrics):
    """Step 3: Create publication-quality visualizations."""
    print("\n" + "=" * 70)
    print("STEP 3: Generating Visualizations")
    print("=" * 70)

    # ── Style setup ──
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    })

    color_high = "#DC2626"
    color_mod  = "#F59E0B"
    color_low  = "#059669"

    def conc_color(level):
        return {"HIGH": color_high, "MODERATE": color_mod, "LOW": color_low}[level]

    # ──────────────────────────────────────────────────────────
    # Figure 1: Gini + HHI bar chart (side by side per task)
    # ──────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    sorted_df = df_metrics.sort_values("gini", ascending=True)
    colors = [conc_color(r["concentration_level"]) for _, r in sorted_df.iterrows()]

    # Gini
    ax1.barh(sorted_df["task"], sorted_df["gini"], color=colors, edgecolor="white", height=0.7)
    ax1.set_xlabel("Gini Coefficient")
    ax1.set_title("(a) Gini Coefficient per SE Task")
    ax1.axvline(x=0.6, color="#666", linestyle=":", linewidth=1, label="High threshold (0.6)")
    ax1.set_xlim(0, 1.0)
    ax1.legend(fontsize=8)

    # HHI
    sorted_df2 = df_metrics.sort_values("hhi", ascending=True)
    colors2 = [conc_color(r["concentration_level"]) for _, r in sorted_df2.iterrows()]
    ax2.barh(sorted_df2["task"], sorted_df2["hhi"], color=colors2, edgecolor="white", height=0.7)
    ax2.set_xlabel("Herfindahl-Hirschman Index")
    ax2.set_title("(b) HHI per SE Task")
    ax2.axvline(x=0.25, color=color_high, linestyle=":", linewidth=1, label="High (>0.25)")
    ax2.axvline(x=0.15, color=color_mod, linestyle=":", linewidth=1, label="Moderate (>0.15)")
    ax2.set_xlim(0, max(df_metrics["hhi"].max() * 1.2, 0.5))
    ax2.legend(fontsize=8)

    plt.tight_layout()
    path1 = os.path.join(OUTPUT_DIR, "fig1_gini_hhi.png")
    plt.savefig(path1, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved {path1}")

    # ──────────────────────────────────────────────────────────
    # Figure 2: Top-K coverage heatmap
    # ──────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, max(6, len(df_metrics) * 0.5)))

    topk_cols = [f"top{k}_coverage" for k in TOP_K_VALUES]
    heatmap_data = df_metrics.sort_values("top1_coverage", ascending=False)[["task"] + topk_cols]
    heatmap_data = heatmap_data.set_index("task")
    heatmap_data.columns = [f"Top-{k}" for k in TOP_K_VALUES]

    sns.heatmap(
        heatmap_data, annot=True, fmt=".1f", cmap="YlOrRd",
        linewidths=0.5, ax=ax, vmin=0, vmax=100,
        cbar_kws={"label": "Coverage %"}
    )
    ax.set_title("Top-K Owner Coverage (%) per SE Task")
    ax.set_ylabel("")

    plt.tight_layout()
    path2 = os.path.join(OUTPUT_DIR, "fig2_topk_heatmap.png")
    plt.savefig(path2, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved {path2}")

    # ──────────────────────────────────────────────────────────
    # Figure 3: Lorenz curves for each task
    # ──────────────────────────────────────────────────────────
    n_tasks = len(df_metrics)
    cols = min(4, n_tasks)
    rows_needed = int(np.ceil(n_tasks / cols))
    fig, axes = plt.subplots(rows_needed, cols, figsize=(4 * cols, 3.5 * rows_needed))
    if n_tasks == 1:
        axes = np.array([[axes]])
    axes = np.atleast_2d(axes)

    for idx, (_, row) in enumerate(df_metrics.sort_values("gini", ascending=False).iterrows()):
        r, c = divmod(idx, cols)
        ax = axes[r][c]

        task = row["task"]
        task_data = df_raw[df_raw["task"] == task]["model_count"].sort_values().values
        n = len(task_data)
        cumulative = np.cumsum(task_data) / np.sum(task_data)
        x = np.arange(1, n + 1) / n

        ax.fill_between(x, cumulative, np.linspace(0, 1, n), alpha=0.15, color=color_high)
        ax.plot(x, cumulative, color=conc_color(row["concentration_level"]), linewidth=2)
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, alpha=0.5)
        ax.set_title(f"{task}\nGini={row['gini']:.3f}", fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        if c == 0:
            ax.set_ylabel("Cum. models", fontsize=8)
        if r == rows_needed - 1:
            ax.set_xlabel("Cum. owners", fontsize=8)

    # Hide unused subplots
    for idx in range(n_tasks, rows_needed * cols):
        r, c = divmod(idx, cols)
        axes[r][c].set_visible(False)

    fig.suptitle("Lorenz Curves — Ownership Inequality per SE Task", fontsize=13, y=1.01)
    plt.tight_layout()
    path3 = os.path.join(OUTPUT_DIR, "fig3_lorenz_curves.png")
    plt.savefig(path3, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved {path3}")

    # ──────────────────────────────────────────────────────────
    # Figure 4: Bus factor vs total models scatter
    # ──────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))

    for _, row in df_metrics.iterrows():
        ax.scatter(
            row["total_models"], row["bus_factor"],
            s=row["unique_owners"] * 5,
            c=conc_color(row["concentration_level"]),
            alpha=0.7, edgecolors="white", linewidth=0.5
        )
        ax.annotate(
            row["task"], (row["total_models"], row["bus_factor"]),
            fontsize=7, ha="center", va="bottom",
            xytext=(0, 6), textcoords="offset points"
        )

    ax.set_xlabel("Total Models")
    ax.set_ylabel(f"Bus Factor (50% threshold)")
    ax.set_title("Bus Factor vs Ecosystem Size per SE Task\n(bubble size = # unique owners)")
    ax.axhline(y=1, color=color_high, linestyle=":", alpha=0.6, label="Bus Factor = 1 (critical)")
    ax.axhline(y=3, color=color_mod, linestyle=":", alpha=0.6, label="Bus Factor = 3 (fragile)")
    ax.legend(fontsize=8)

    plt.tight_layout()
    path4 = os.path.join(OUTPUT_DIR, "fig4_bus_factor_scatter.png")
    plt.savefig(path4, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved {path4}")

    # ──────────────────────────────────────────────────────────
    # Figure 5: Combined resilience dashboard
    # ──────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, max(5, len(df_metrics) * 0.45)))

    sorted_dash = df_metrics.sort_values("gini", ascending=True)
    tasks_list = sorted_dash["task"].tolist()
    y_pos = np.arange(len(tasks_list))

    # Stacked horizontal bars: Gini contribution + HHI contribution
    ax.barh(y_pos, sorted_dash["gini"], height=0.35, label="Gini",
            color="#4F46E5", alpha=0.85)
    ax.barh(y_pos + 0.35, sorted_dash["hhi"], height=0.35, label="HHI",
            color="#DC2626", alpha=0.85)

    ax.set_yticks(y_pos + 0.175)
    ax.set_yticklabels(tasks_list, fontsize=9)
    ax.set_xlabel("Metric Value")
    ax.set_title("Concentration Metrics Comparison Across SE Tasks")
    ax.legend()

    # Add bus factor annotations
    for i, (_, row) in enumerate(sorted_dash.iterrows()):
        ax.text(max(row["gini"], row["hhi"]) + 0.02, i + 0.175,
                f"BF={row['bus_factor']}",
                va="center", fontsize=8, fontweight="bold",
                color=conc_color(row["concentration_level"]))

    plt.tight_layout()
    path5 = os.path.join(OUTPUT_DIR, "fig5_dashboard.png")
    plt.savefig(path5, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved {path5}")

    # ──────────────────────────────────────────────────────────
    # Figure 6: Pareto analysis bar chart
    # ──────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))

    sorted_pareto = df_metrics.sort_values("pareto_ratio", ascending=True)
    colors_p = [color_high if v > 80 else color_mod if v > 60 else color_low
                for v in sorted_pareto["pareto_ratio"]]
    ax.barh(sorted_pareto["task"], sorted_pareto["pareto_ratio"],
            color=colors_p, edgecolor="white", height=0.7)
    ax.axvline(x=80, color="#666", linestyle=":", linewidth=1.5, label="80% (classic Pareto)")
    ax.set_xlabel("% of Models Owned by Top 20% of Contributors")
    ax.set_title("Pareto Ratio per SE Task (80/20 Rule Check)")
    ax.set_xlim(0, 105)
    ax.legend(fontsize=9)

    for i, (_, row) in enumerate(sorted_pareto.iterrows()):
        ax.text(row["pareto_ratio"] + 1, i, f"{row['pareto_ratio']:.0f}%",
                va="center", fontsize=8)

    plt.tight_layout()
    path6 = os.path.join(OUTPUT_DIR, "fig6_pareto_ratio.png")
    plt.savefig(path6, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved {path6}")

    return [path1, path2, path3, path4, path5, path6]


def step4_save_results(df_metrics, df_raw):
    """Step 4: Save results to CSV for reporting."""
    print("\n" + "=" * 70)
    print("STEP 4: Saving Results")
    print("=" * 70)

    # Main metrics table
    path_metrics = os.path.join(OUTPUT_DIR, "rq1_concentration_metrics.csv")
    df_metrics.to_csv(path_metrics, index=False)
    print(f"  ✓ Saved {path_metrics}")

    # Raw distribution data
    path_raw = os.path.join(OUTPUT_DIR, "rq1_raw_distributions.csv")
    df_raw.to_csv(path_raw, index=False)
    print(f"  ✓ Saved {path_raw}")

    # LaTeX-ready table
    path_latex = os.path.join(OUTPUT_DIR, "rq1_table.tex")
    latex_cols = ["task", "total_models", "unique_owners", "gini", "hhi",
                  "pareto_ratio", "top1_coverage", "top3_coverage", "bus_factor",
                  "concentration_level"]
    df_latex = df_metrics[latex_cols].copy()
    df_latex.columns = ["SE Task", "Models", "Owners", "Gini", "HHI",
                        "Pareto %", "Top-1 %", "Top-3 %", "Bus Factor", "Level"]

    with open(path_latex, "w") as f:
        f.write("% Auto-generated LaTeX table for RQ1\n")
        f.write("\\begin{table*}[htbp]\n")
        f.write("\\centering\n")
        f.write("\\caption{RQ1 — Ownership Concentration Metrics per SE Task}\n")
        f.write("\\label{tab:rq1_concentration}\n")
        f.write("\\small\n")
        f.write(df_latex.to_latex(index=False, float_format="%.3f", escape=True))
        f.write("\\end{table*}\n")
    print(f"  ✓ Saved {path_latex}")

    return path_metrics


def step5_print_findings(df_metrics, df_raw):
    """Step 5: Print summary findings for the paper."""
    print("\n" + "=" * 70)
    print("STEP 5: Key Findings Summary")
    print("=" * 70)

    n_tasks = len(df_metrics)
    total_models = int(df_raw["model_count"].sum())
    total_contributors = int(df_raw["owner"].nunique())
    high = df_metrics[df_metrics["concentration_level"] == "HIGH"]
    mod = df_metrics[df_metrics["concentration_level"] == "MODERATE"]
    low = df_metrics[df_metrics["concentration_level"] == "LOW"]

    print(f"""
┌─────────────────────────────────────────────────────────────────┐
│  RQ1 FINDINGS: Ownership Concentration                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Tasks analyzed:     {n_tasks:>4}                                      │
│  Total models:       {total_models:>4}                                      │
│  Contributors:       {total_contributors:>4}                                      │
│  HIGH concentration: {len(high):>4}  ({len(high)*100//n_tasks}%)  [HHI > 0.25]              │
│  MODERATE:           {len(mod):>4}  ({len(mod)*100//n_tasks}%)  [HHI 0.15-0.25]            │
│  LOW:                {len(low):>4}  ({len(low)*100//n_tasks}%)  [HHI < 0.15]               │
│                                                                 │
│  Avg Gini:           {df_metrics['gini'].mean():.3f}                                   │
│  Avg HHI:            {df_metrics['hhi'].mean():.3f}                                   │
│  Avg Pareto ratio:   {df_metrics['pareto_ratio'].mean():.1f}%                                  │
│  Avg Bus Factor:     {df_metrics['bus_factor'].mean():.1f}                                    │
│                                                                 │""")

    if len(high) > 0:
        most = high.iloc[0]
        print(f"""│  MOST concentrated:  {most['task']:<30}           │
│    → Gini={most['gini']:.3f}, HHI={most['hhi']:.3f}, Top-1={most['top1_coverage']:.0f}%       │""")

    if len(low) > 0:
        least = low.iloc[-1]
        print(f"""│  LEAST concentrated: {least['task']:<30}           │
│    → Gini={least['gini']:.3f}, HHI={least['hhi']:.3f}, Top-1={least['top1_coverage']:.0f}%       │""")

    bf1 = df_metrics[df_metrics["bus_factor"] == 1]
    if len(bf1) > 0:
        print(f"""│                                                                 │
│  ⚠  CRITICAL: {len(bf1)} task(s) have bus factor = 1               │
│     ({', '.join(bf1['task'].tolist()[:3])})│""")

    print(f"""│                                                                 │
└─────────────────────────────────────────────────────────────────┘
    """)

    # Paper-ready paragraph
    print("📝 PAPER-READY PARAGRAPH:")
    print("-" * 50)
    avg_gini = df_metrics['gini'].mean()
    pct_high = len(high) * 100 // n_tasks if n_tasks > 0 else 0
    avg_pareto = df_metrics['pareto_ratio'].mean()
    avg_bf = df_metrics['bus_factor'].mean()

    print(f"""Our analysis of {n_tasks} software engineering tasks covers {total_models} models 
across {total_contributors} contributors and reveals significant 
ownership concentration in the Hugging Face ecosystem. The average Gini 
coefficient across tasks is {avg_gini:.3f}, with {pct_high}% of tasks exhibiting 
high concentration (HHI > 0.25). On average, the top 20% of contributors 
own {avg_pareto:.1f}% of models (Pareto ratio), substantially exceeding the 
classic 80/20 threshold. The mean bus factor is {avg_bf:.1f}, indicating that 
the removal of just a few key contributors could significantly impact 
model availability for most SE tasks.""")


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║   RQ1: Ownership Concentration Analysis                        ║")
    print("║   Bus Factor Study — Hugging Face SE Models Ecosystem          ║")
    print("╚══════════════════════════════════════════════════════════════════╝")

    # Pipeline
    df_raw, df_summary, overview = step1_load_data()
    df_metrics = step2_compute_metrics(df_raw)
    figures = step3_generate_visualizations(df_raw, df_metrics)
    step4_save_results(df_metrics, df_raw)
    step5_print_findings(df_metrics, df_raw)

    print("\n✅ EXPERIMENT COMPLETE")
    print(f"   All outputs saved to: {OUTPUT_DIR}/")
    print(f"   Figures: {len(figures)}")
    print(f"   CSV files: 2")
    print(f"   LaTeX table: 1")

    return df_metrics


if __name__ == "__main__":
    df_results = main()
