"""
RQ: Adaptation Strategy Distribution (Global Level)
====================================================
What is the overall distribution of adaptation strategies across all SE models?

Query pipeline:
  1. Extract adaptation strategy for EVERY SEModel from Neo4j
  2. Classify strategies (Original, Fine-tuned, Quantized, Adapter, Merge, Mixed)
  3. Compute global counts and percentages
  4. Visualizations (bar chart, pie chart, distribution table)

Requirements:
  pip install neo4j pandas matplotlib seaborn
"""

import os
import warnings
import numpy as np
import pandas as pd
from neo4j import GraphDatabase
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "01234567")
OUTPUT_DIR = "rq_adaptation_global_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

STRATEGY_ORDER = ["Original", "Fine-tuned", "Quantized", "Adapter", "Merge", "Mixed"]
STRATEGY_COLORS = {
    "Original": "#4C72B0",
    "Fine-tuned": "#55A868",
    "Quantized": "#C44E52",
    "Adapter": "#8172B3",
    "Merge": "#CCB974",
    "Mixed": "#64B5CD",
}


# ═════════════════════════════════════════════
# STEP 0: Neo4j data extraction
# ═════════════════════════════════════════════

def get_global_adaptation_data(driver):
    """
    For every SEModel, determine its adaptation strategy based on
    incoming lineage edges. No task filtering.
    """
    query = """
    MATCH (m:SEModel)

    // Check each lineage type
    OPTIONAL MATCH (m)-[ft:IS_FINETUNED_FROM]->()
    OPTIONAL MATCH (m)-[qt:IS_QUANTIZED_FROM]->()
    OPTIONAL MATCH (m)-[ad:IS_ADAPTER_OF]->()
    OPTIONAL MATCH (m)-[mg:IS_MERGE_OF]->()

    WITH m,
         count(DISTINCT ft) > 0 AS is_finetuned,
         count(DISTINCT qt) > 0 AS is_quantized,
         count(DISTINCT ad) > 0 AS is_adapter,
         count(DISTINCT mg) > 0 AS is_merge

    RETURN
        m.id            AS model_id,
        is_finetuned,
        is_quantized,
        is_adapter,
        is_merge
    """
    records = []
    with driver.session() as session:
        result = session.run(query)
        for record in result:
            records.append({
                "model_id": record["model_id"],
                "is_finetuned": record["is_finetuned"],
                "is_quantized": record["is_quantized"],
                "is_adapter": record["is_adapter"],
                "is_merge": record["is_merge"],
            })
    return pd.DataFrame(records)


def classify_strategy(row):
    """Classify a model's adaptation strategy from boolean flags."""
    flags = []
    if row["is_finetuned"]:
        flags.append("Fine-tuned")
    if row["is_quantized"]:
        flags.append("Quantized")
    if row["is_adapter"]:
        flags.append("Adapter")
    if row["is_merge"]:
        flags.append("Merge")

    if len(flags) == 0:
        return "Original"
    elif len(flags) == 1:
        return flags[0]
    else:
        return flags[0]


# ═════════════════════════════════════════════
# STEP 1: Visualizations
# ═════════════════════════════════════════════

def plot_strategy_bar(df, output_path):
    """Horizontal bar chart of strategy counts."""
    counts = df["strategy"].value_counts().reindex(STRATEGY_ORDER).dropna()
    percentages = (counts / counts.sum() * 100).round(2)

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(
        counts.index, counts.values,
        color=[STRATEGY_COLORS.get(s, "#999999") for s in counts.index],
        edgecolor="white",
        linewidth=1.5,
    )

    for i, (strategy, count) in enumerate(counts.items()):
        pct = percentages[strategy]
        ax.text(count + 20, i, f"{int(count)} ({pct:.1f}%)",
                va="center", fontsize=11, fontweight="bold")

    ax.set_xlabel("Number of SE Models", fontsize=13, fontweight="bold")
    ax.set_ylabel("Adaptation Strategy", fontsize=13, fontweight="bold")
    ax.set_title("Global Distribution of Adaptation Strategies", fontsize=15, fontweight="bold")
    ax.tick_params(axis="y", labelsize=11)
    ax.tick_params(axis="x", labelsize=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {output_path}")


def plot_strategy_pie(df, output_path):
    """Pie chart of strategy proportions."""
    counts = df["strategy"].value_counts().reindex(STRATEGY_ORDER).dropna()

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = [STRATEGY_COLORS.get(s, "#999999") for s in counts.index]
    wedges, texts, autotexts = ax.pie(
        counts.values,
        labels=counts.index,
        autopct="%1.1f%%",
        colors=colors,
        startangle=90,
        textprops={"fontsize": 11},
    )

    for autotext in autotexts:
        autotext.set_color("white")
        autotext.set_fontweight("bold")
        autotext.set_fontsize(10)

    ax.set_title("Adaptation Strategy Distribution (Global)", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {output_path}")


def plot_strategy_comparison(df, output_path):
    """Comparison chart with both count and percentage."""
    counts = df["strategy"].value_counts().reindex(STRATEGY_ORDER).dropna()
    percentages = (counts / counts.sum() * 100)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Left: counts
    bars1 = ax1.bar(
        range(len(counts)), counts.values,
        color=[STRATEGY_COLORS.get(s, "#999999") for s in counts.index],
        edgecolor="white",
        linewidth=1.5,
    )
    ax1.set_ylabel("Count", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Adaptation Strategy", fontsize=12, fontweight="bold")
    ax1.set_title("Absolute Counts", fontsize=13, fontweight="bold")
    ax1.set_xticks(range(len(counts)))
    ax1.set_xticklabels(counts.index, rotation=45, ha="right")
    for bar, val in zip(bars1, counts.values):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                f"{int(val)}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    # Right: percentages
    bars2 = ax2.bar(
        range(len(percentages)), percentages.values,
        color=[STRATEGY_COLORS.get(s, "#999999") for s in percentages.index],
        edgecolor="white",
        linewidth=1.5,
    )
    ax2.set_ylabel("Percentage (%)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Adaptation Strategy", fontsize=12, fontweight="bold")
    ax2.set_title("Relative Proportions", fontsize=13, fontweight="bold")
    ax2.set_xticks(range(len(percentages)))
    ax2.set_xticklabels(percentages.index, rotation=45, ha="right")
    ax2.set_ylim(0, max(percentages.values) * 1.15)
    for bar, val in zip(bars2, percentages.values):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")

    plt.suptitle("Global Adaptation Strategy Distribution", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {output_path}")


# ═════════════════════════════════════════════
# STEP 2: Summary statistics
# ═════════════════════════════════════════════

def compute_summary_stats(df):
    """Compute summary statistics for global distribution."""
    counts = df["strategy"].value_counts().reindex(STRATEGY_ORDER).dropna()
    percentages = (counts / counts.sum() * 100).round(2)
    total = counts.sum()

    stats_df = pd.DataFrame({
        "Strategy": counts.index,
        "Count": counts.values,
        "Percentage": percentages.values,
        "Cumulative_Percentage": percentages.cumsum().values,
    })

    return stats_df, total


# ═════════════════════════════════════════════
# STEP 3: LaTeX table
# ═════════════════════════════════════════════

def generate_latex_table(stats_df, total):
    """Generate LaTeX table of strategy distribution."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Global distribution of adaptation strategies across all SE models.}",
        r"\label{tab:adaptation_global}",
        r"\footnotesize",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Strategy & Count & Percentage (\%) & Cumulative (\%) \\",
        r"\midrule",
    ]

    for _, row in stats_df.iterrows():
        lines.append(
            f"  {row['Strategy']} & {int(row['Count'])} & "
            f"{row['Percentage']:.2f} & {row['Cumulative_Percentage']:.2f} \\\\"
        )

    lines.extend([
        r"\midrule",
        f"  Total & {int(total)} & 100.00 & 100.00 \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    return "\n".join(lines)


# ═════════════════════════════════════════════
# MAIN PIPELINE
# ═════════════════════════════════════════════

def main():
    print("=" * 60)
    print("RQ: Adaptation Strategy Distribution (Global Level)")
    print("=" * 60)

    # ── Connect & extract ──
    print("\n[1/5] Connecting to Neo4j and extracting data...")
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    try:
        driver.verify_connectivity()
        print("  ✓ Connected")
    except Exception as e:
        print(f"  ✗ Connection failed: {e}")
        return

    df = get_global_adaptation_data(driver)
    driver.close()

    if df.empty:
        print("  ✗ No data returned from Neo4j")
        return

    # Classify strategies
    df["strategy"] = df.apply(classify_strategy, axis=1)
    print(f"  ✓ {len(df)} SE models analyzed")

    # ── Summary statistics ──
    print("\n[2/5] Computing summary statistics...")
    stats_df, total = compute_summary_stats(df)
    stats_df.to_csv(os.path.join(OUTPUT_DIR, "global_strategy_distribution.csv"), index=False)
    print(f"  ✓ Summary statistics computed")
    print(f"\n  Strategy Distribution:")
    print(stats_df.to_string(index=False))

    # ── Visualizations ──
    print("\n[3/5] Generating visualizations...")
    plot_strategy_bar(df, os.path.join(OUTPUT_DIR, "global_strategy_bar.png"))
    plot_strategy_pie(df, os.path.join(OUTPUT_DIR, "global_strategy_pie.png"))
    plot_strategy_comparison(df, os.path.join(OUTPUT_DIR, "global_strategy_comparison.png"))

    # ── LaTeX table ──
    print("\n[4/5] Generating LaTeX table...")
    latex = generate_latex_table(stats_df, total)
    latex_path = os.path.join(OUTPUT_DIR, "table_adaptation_global.tex")
    with open(latex_path, "w") as f:
        f.write(latex)
    print(f"  → Saved: {latex_path}")

    # ── Summary ──
    print("\n[5/5] Complete")
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)

    most_common = stats_df.iloc[0]
    print(f"\n  Most common strategy: {most_common['Strategy']} "
          f"({int(most_common['Count'])} models, {most_common['Percentage']:.1f}%)")

    adapted_count = stats_df[stats_df["Strategy"] != "Original"]["Count"].sum()
    adapted_pct = (adapted_count / total * 100)
    print(f"  Adapted models (any strategy): {int(adapted_count)} ({adapted_pct:.1f}%)")
    print(f"  Original models: {int(stats_df[stats_df['Strategy'] == 'Original']['Count'].values[0])} "
          f"({stats_df[stats_df['Strategy'] == 'Original']['Percentage'].values[0]:.1f}%)")

    print(f"\nAll outputs in: {OUTPUT_DIR}/")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        print(f"  - {f}")


if __name__ == "__main__":
    main()
