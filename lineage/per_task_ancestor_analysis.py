"""
Per-Task Ancestor Analysis: Immediate vs Root
================================================
For each SE task, computes:
  1. Top immediate ancestors (level-1 direct parents)
  2. Top root ancestors (base models at the end of the chain)
  3. Lineage length statistics (mean, median, min, max, std)
  4. Comparison: do tasks share the same immediate vs root ancestors?

Input:  se_model_lineage_table.csv (from query_lineage_table.py)
Output: per_task_ancestor_analysis/

Requirements:
  pip install pandas matplotlib seaborn
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
INPUT_CSV = os.getenv("INPUT_CSV", "lineage_table_output/se_model_lineage_table.csv")
OUTPUT_DIR = "per_task_ancestor_analysis"
TOP_N = 5  # top N ancestors to show per task
MIN_MODELS_PER_TASK = 20  # filter small tasks

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ═════════════════════════════════════════════
# STEP 0: Load & prepare
# ═════════════════════════════════════════════

def load_and_prepare(path):
    """Load lineage table and explode multi-valued columns."""
    df = pd.read_csv(path, dtype=str)
    df["max_lineage_length"] = pd.to_numeric(
        df["max_lineage_length"], errors="coerce"
    ).fillna(0).astype(int)

    # Explode SE tasks (semicolon-separated)
    df["se_task_list"] = df["se_task"].str.split("; ")
    df = df.explode("se_task_list")
    df["se_task_clean"] = df["se_task_list"].str.strip()

    # Explode SE activities
    df["se_activity_list"] = df["se_activity"].str.split("; ")
    df = df.explode("se_activity_list")
    df["se_activity_clean"] = df["se_activity_list"].str.strip()

    # Drop missing tasks
    df = df.dropna(subset=["se_task_clean"])

    return df


# ═════════════════════════════════════════════
# STEP 1: Per-task lineage length statistics
# ═════════════════════════════════════════════

def compute_lineage_stats_per_task(df):
    """Compute lineage length stats per task."""
    stats = (
        df.groupby("se_task_clean")["max_lineage_length"]
        .agg(
            n_models="count",
            mean_depth="mean",
            median_depth="median",
            std_depth="std",
            min_depth="min",
            max_depth="max",
            pct_original=lambda x: (x == 0).mean() * 100,
            pct_depth1=lambda x: (x == 1).mean() * 100,
            pct_depth2plus=lambda x: (x >= 2).mean() * 100,
        )
        .reset_index()
        .rename(columns={"se_task_clean": "se_task"})
    )

    # Filter to tasks with enough models
    stats = stats[stats["n_models"] >= MIN_MODELS_PER_TASK].copy()
    stats = stats.sort_values("mean_depth", ascending=False).reset_index(drop=True)

    # Round
    for col in ["mean_depth", "std_depth", "pct_original", "pct_depth1", "pct_depth2plus"]:
        stats[col] = stats[col].round(2)

    return stats


# ═════════════════════════════════════════════
# STEP 2: Top IMMEDIATE ancestors per task
# ═════════════════════════════════════════════

def compute_top_immediate_ancestors(df, valid_tasks, top_n=5):
    """
    For each task, find the most common immediate (level-1) parent models.
    Only considers models with lineage > 0.
    """
    # Filter to derived models only
    derived = df[
        (df["immediate_ancestor"].notna()) &
        (df["immediate_ancestor"].str.strip() != "") &
        (df["se_task_clean"].isin(valid_tasks))
    ].copy()

    # Explode immediate ancestors (semicolon-separated if multiple)
    derived["imm_ancestor_list"] = derived["immediate_ancestor"].str.split("; ")
    derived = derived.explode("imm_ancestor_list")
    derived["imm_ancestor_clean"] = derived["imm_ancestor_list"].str.strip()
    derived = derived.dropna(subset=["imm_ancestor_clean"])
    derived = derived[derived["imm_ancestor_clean"] != ""]

    # Count per task × immediate ancestor
    counts = (
        derived.groupby(["se_task_clean", "imm_ancestor_clean"])["se_model_id"]
        .nunique()
        .reset_index(name="n_immediate_descendants")
    )

    # Total derived models per task
    task_totals = (
        derived.groupby("se_task_clean")["se_model_id"]
        .nunique()
        .reset_index(name="total_derived")
    )
    counts = counts.merge(task_totals, on="se_task_clean")
    counts["share_pct"] = (
        counts["n_immediate_descendants"] / counts["total_derived"] * 100
    ).round(1)

    # Rank within each task
    counts["rank"] = (
        counts.groupby("se_task_clean")["n_immediate_descendants"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    counts = counts.sort_values(["se_task_clean", "rank"])

    # Top N per task
    top = counts[counts["rank"] <= top_n].copy()
    top = top.rename(columns={
        "se_task_clean": "se_task",
        "imm_ancestor_clean": "immediate_ancestor",
    })

    return counts.rename(columns={"se_task_clean": "se_task", "imm_ancestor_clean": "immediate_ancestor"}), top


# ═════════════════════════════════════════════
# STEP 3: Top ROOT ancestors (base models) per task
# ═════════════════════════════════════════════

def compute_top_root_ancestors(df, valid_tasks, top_n=5):
    """
    For each task, find the most common root ancestor (base model).
    Only considers models with lineage > 0.
    """
    derived = df[
        (df["base_model"].notna()) &
        (df["base_model"].str.strip() != "") &
        (df["se_task_clean"].isin(valid_tasks))
    ].copy()

    # Explode base models (semicolon-separated if multiple)
    derived["base_model_list"] = derived["base_model"].str.split("; ")
    derived = derived.explode("base_model_list")
    derived["base_model_clean"] = derived["base_model_list"].str.strip()
    derived = derived.dropna(subset=["base_model_clean"])
    derived = derived[derived["base_model_clean"] != ""]

    # Count per task × base model
    counts = (
        derived.groupby(["se_task_clean", "base_model_clean"])["se_model_id"]
        .nunique()
        .reset_index(name="n_root_descendants")
    )

    # Total derived models per task
    task_totals = (
        derived.groupby("se_task_clean")["se_model_id"]
        .nunique()
        .reset_index(name="total_derived")
    )
    counts = counts.merge(task_totals, on="se_task_clean")
    counts["share_pct"] = (
        counts["n_root_descendants"] / counts["total_derived"] * 100
    ).round(1)

    # Rank
    counts["rank"] = (
        counts.groupby("se_task_clean")["n_root_descendants"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    counts = counts.sort_values(["se_task_clean", "rank"])

    top = counts[counts["rank"] <= top_n].copy()
    top = top.rename(columns={
        "se_task_clean": "se_task",
        "base_model_clean": "root_ancestor",
    })

    return counts.rename(columns={"se_task_clean": "se_task", "base_model_clean": "root_ancestor"}), top


# ═════════════════════════════════════════════
# STEP 4: Combined per-task summary
# ═════════════════════════════════════════════

def build_combined_summary(lineage_stats, top_imm, top_root):
    """Build a single summary table: task, stats, top-1 immediate, top-1 root."""
    # Get top-1 immediate ancestor per task
    top1_imm = (
        top_imm[top_imm["rank"] == 1]
        [["se_task", "immediate_ancestor", "n_immediate_descendants", "share_pct"]]
        .rename(columns={
            "immediate_ancestor": "top1_immediate_ancestor",
            "n_immediate_descendants": "top1_imm_count",
            "share_pct": "top1_imm_pct",
        })
    )

    # Get top-1 root ancestor per task
    top1_root = (
        top_root[top_root["rank"] == 1]
        [["se_task", "root_ancestor", "n_root_descendants", "share_pct"]]
        .rename(columns={
            "root_ancestor": "top1_root_ancestor",
            "n_root_descendants": "top1_root_count",
            "share_pct": "top1_root_pct",
        })
    )

    summary = lineage_stats.merge(top1_imm, on="se_task", how="left")
    summary = summary.merge(top1_root, on="se_task", how="left")

    # Check if top-1 immediate == top-1 root (same model at both levels)
    summary["same_top1"] = summary["top1_immediate_ancestor"] == summary["top1_root_ancestor"]

    return summary


# ═════════════════════════════════════════════
# STEP 5: Visualizations
# ═════════════════════════════════════════════

def plot_lineage_stats_per_task(stats, output_path):
    """Horizontal bar chart: mean lineage depth per task with error bars."""
    plot_data = stats.sort_values("mean_depth", ascending=True)

    fig, ax = plt.subplots(figsize=(12, max(6, len(plot_data) * 0.4)))
    bars = ax.barh(
        plot_data["se_task"], plot_data["mean_depth"],
        xerr=plot_data["std_depth"],
        color="#4C72B0", edgecolor="white", capsize=3,
    )
    # Mark max depth
    for i, (_, row) in enumerate(plot_data.iterrows()):
        ax.text(row["mean_depth"] + row["std_depth"] + 0.1, i,
                f"max={int(row['max_depth'])}",
                va="center", fontsize=7, color="#999")

    ax.set_xlabel("Mean Lineage Depth (± SD)", fontsize=12)
    ax.set_ylabel("SE Task", fontsize=12)
    ax.set_title("Average Lineage Depth per SE Task", fontsize=14)
    ax.tick_params(axis="y", labelsize=7)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {output_path}")


def plot_top_ancestors_comparison(summary, output_path):
    """
    Side-by-side bar chart: top-1 immediate vs top-1 root ancestor share
    per task.
    """
    plot_data = summary.sort_values("top1_root_pct", ascending=True).copy()

    fig, ax = plt.subplots(figsize=(14, max(6, len(plot_data) * 0.45)))
    y = np.arange(len(plot_data))
    height = 0.35

    ax.barh(y + height / 2, plot_data["top1_imm_pct"].fillna(0),
            height, label="Top-1 Immediate Ancestor", color="#4C72B0", edgecolor="white")
    ax.barh(y - height / 2, plot_data["top1_root_pct"].fillna(0),
            height, label="Top-1 Root Ancestor", color="#55A868", edgecolor="white")

    ax.set_yticks(y)
    ax.set_yticklabels(plot_data["se_task"], fontsize=7)
    ax.set_xlabel("Share of Derived Models (%)", fontsize=12)
    ax.set_title("Top-1 Ancestor Dominance: Immediate vs Root Level", fontsize=14)
    ax.legend(fontsize=10, loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {output_path}")


def plot_immediate_vs_root_heatmap(top_imm, top_root, valid_tasks, output_path,
                                    top_n_ancestors=10):
    """
    Two side-by-side heatmaps: immediate ancestors vs root ancestors
    across tasks.
    """
    # Get globally top ancestors at each level
    imm_global = (
        top_imm.groupby("immediate_ancestor")["n_immediate_descendants"]
        .sum()
        .sort_values(ascending=False)
        .head(top_n_ancestors).index.tolist()
    )
    root_global = (
        top_root.groupby("root_ancestor")["n_root_descendants"]
        .sum()
        .sort_values(ascending=False)
        .head(top_n_ancestors).index.tolist()
    )

    # Filter to tasks with enough models
    big_tasks = sorted(valid_tasks)

    # Build pivot tables
    imm_pivot = (
        top_imm[top_imm["immediate_ancestor"].isin(imm_global) &
                top_imm["se_task"].isin(big_tasks)]
        .pivot_table(index="se_task", columns="immediate_ancestor",
                     values="n_immediate_descendants", fill_value=0)
        .reindex(columns=imm_global, fill_value=0)
    )

    root_pivot = (
        top_root[top_root["root_ancestor"].isin(root_global) &
                 top_root["se_task"].isin(big_tasks)]
        .pivot_table(index="se_task", columns="root_ancestor",
                     values="n_root_descendants", fill_value=0)
        .reindex(columns=root_global, fill_value=0)
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, max(8, len(big_tasks) * 0.4)))

    sns.heatmap(imm_pivot, cmap="Blues", annot=True, fmt=".0f",
                linewidths=0.5, ax=ax1,
                cbar_kws={"label": "# Direct Descendants"})
    ax1.set_title("Top Immediate Ancestors (Level-1)", fontsize=13)
    ax1.set_ylabel("SE Task", fontsize=11)
    ax1.set_xlabel("")
    ax1.tick_params(axis="x", labelsize=7, rotation=45)
    ax1.tick_params(axis="y", labelsize=7)
    plt.setp(ax1.get_xticklabels(), rotation=35, ha="right")

    sns.heatmap(root_pivot, cmap="Greens", annot=True, fmt=".0f",
                linewidths=0.5, ax=ax2,
                cbar_kws={"label": "# Root Descendants"})
    ax2.set_title("Top Root Ancestors (Base Models)", fontsize=13)
    ax2.set_ylabel("")
    ax2.set_xlabel("")
    ax2.tick_params(axis="x", labelsize=7, rotation=45)
    ax2.tick_params(axis="y", labelsize=7)
    plt.setp(ax2.get_xticklabels(), rotation=35, ha="right")

    plt.suptitle("Immediate vs Root Ancestor Distribution Across SE Tasks", fontsize=15)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {output_path}")


def plot_depth_composition(stats, output_path):
    """Stacked bar: % original / depth-1 / depth-2+ per task."""
    plot_data = stats.sort_values("mean_depth", ascending=True).copy()

    fig, ax = plt.subplots(figsize=(14, max(6, len(plot_data) * 0.4)))

    ax.barh(plot_data["se_task"], plot_data["pct_original"],
            label="Original (depth 0)", color="#C44E52", edgecolor="white")
    ax.barh(plot_data["se_task"], plot_data["pct_depth1"],
            left=plot_data["pct_original"],
            label="Single-step (depth 1)", color="#CCB974", edgecolor="white")
    ax.barh(plot_data["se_task"], plot_data["pct_depth2plus"],
            left=plot_data["pct_original"] + plot_data["pct_depth1"],
            label="Multi-step (depth ≥ 2)", color="#55A868", edgecolor="white")

    ax.set_xlabel("Proportion (%)", fontsize=12)
    ax.set_ylabel("SE Task", fontsize=12)
    ax.set_title("Lineage Depth Composition per SE Task", fontsize=14)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlim(0, 100)
    ax.tick_params(axis="y", labelsize=7)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {output_path}")


# ═════════════════════════════════════════════
# STEP 6: LaTeX tables
# ═════════════════════════════════════════════

def generate_latex_lineage_stats(stats):
    """LaTeX table of lineage stats per task."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Lineage depth statistics per SE task (tasks with $\geq$" +
        str(MIN_MODELS_PER_TASK) + r" models).}",
        r"\label{tab:lineage_depth_per_task}",
        r"\footnotesize",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"SE Task & $n$ & $\mu$ & $\tilde{x}$ & SD & Min & Max & \% Orig \\",
        r"\midrule",
    ]
    for _, row in stats.iterrows():
        name = str(row["se_task"])
        if len(name) > 28:
            name = name[:25] + "..."
        lines.append(
            f"  {name} & {int(row['n_models'])} & "
            f"{row['mean_depth']:.2f} & {row['median_depth']:.0f} & "
            f"{row['std_depth']:.2f} & {int(row['min_depth'])} & "
            f"{int(row['max_depth'])} & {row['pct_original']:.0f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def generate_latex_combined(summary):
    """LaTeX table: per-task top-1 immediate vs root ancestor."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Top-1 immediate and root ancestors per SE task.}",
        r"\label{tab:top_ancestors_per_task}",
        r"\footnotesize",
        r"\begin{tabular}{lrllll}",
        r"\toprule",
        r"SE Task & $\mu$ Depth & Top-1 Immediate & \% & Top-1 Root & \% \\",
        r"\midrule",
    ]
    for _, row in summary.iterrows():
        name = str(row["se_task"])
        if len(name) > 22:
            name = name[:19] + "..."

        imm = str(row.get("top1_immediate_ancestor", "—"))
        if len(imm) > 28:
            imm = imm[:25] + "..."

        root = str(row.get("top1_root_ancestor", "—"))
        if len(root) > 28:
            root = root[:25] + "..."

        imm_pct = f"{row['top1_imm_pct']:.1f}" if pd.notna(row.get("top1_imm_pct")) else "—"
        root_pct = f"{row['top1_root_pct']:.1f}" if pd.notna(row.get("top1_root_pct")) else "—"

        lines.append(
            f"  {name} & {row['mean_depth']:.2f} & "
            f"\\texttt{{{imm}}} & {imm_pct} & "
            f"\\texttt{{{root}}} & {root_pct} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def generate_latex_top_n_per_task(top_imm, top_root, top_n=3):
    """LaTeX table showing top-N immediate and root ancestors per task."""
    tasks = sorted(top_imm["se_task"].unique())

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Top-" + str(top_n) + r" immediate and root ancestors per SE task.}",
        r"\label{tab:top_n_ancestors_detail}",
        r"\scriptsize",
        r"\begin{tabular}{llrlr}",
        r"\toprule",
        r"SE Task & Immediate Ancestor & \# & Root Ancestor & \# \\",
        r"\midrule",
    ]
    for task in tasks:
        imm_rows = top_imm[(top_imm["se_task"] == task) & (top_imm["rank"] <= top_n)]
        root_rows = top_root[(top_root["se_task"] == task) & (top_root["rank"] <= top_n)]

        max_rows = max(len(imm_rows), len(root_rows))
        for j in range(max_rows):
            task_label = task if j == 0 else ""
            if len(task_label) > 20:
                task_label = task_label[:17] + "..."

            if j < len(imm_rows):
                imm_r = imm_rows.iloc[j]
                imm_name = str(imm_r["immediate_ancestor"])
                if len(imm_name) > 25:
                    imm_name = imm_name[:22] + "..."
                imm_str = f"\\texttt{{{imm_name}}} & {int(imm_r['n_immediate_descendants'])}"
            else:
                imm_str = "& "

            if j < len(root_rows):
                root_r = root_rows.iloc[j]
                root_name = str(root_r["root_ancestor"])
                if len(root_name) > 25:
                    root_name = root_name[:22] + "..."
                root_str = f"\\texttt{{{root_name}}} & {int(root_r['n_root_descendants'])}"
            else:
                root_str = "& "

            lines.append(f"  {task_label} & {imm_str} & {root_str} \\\\")

        lines.append(r"\addlinespace")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


# ═════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════

def main():
    print("=" * 60)
    print("Per-Task Ancestor Analysis: Immediate vs Root")
    print("=" * 60)

    # ── Load ──
    print(f"\n[1/6] Loading {INPUT_CSV}...")
    if not os.path.exists(INPUT_CSV):
        print(f"  ✗ Not found: {INPUT_CSV}")
        print(f"    Run query_lineage_table.py first.")
        return

    df = load_and_prepare(INPUT_CSV)
    print(f"  ✓ {len(df)} exploded records")
    print(f"  ✓ {df['se_model_id'].nunique()} unique models")
    print(f"  ✓ {df['se_task_clean'].nunique()} SE tasks")

    # ── Lineage stats ──
    print(f"\n[2/6] Computing lineage depth stats per task (n ≥ {MIN_MODELS_PER_TASK})...")
    lineage_stats = compute_lineage_stats_per_task(df)
    lineage_stats.to_csv(
        os.path.join(OUTPUT_DIR, "lineage_stats_per_task.csv"),
        index=False, float_format="%.2f",
    )
    print(f"  ✓ {len(lineage_stats)} tasks qualify")
    print(f"\n{'SE Task':<30} {'n':>5} {'Mean':>6} {'Med':>4} {'Min':>4} {'Max':>4} {'%Orig':>6}")
    print("─" * 65)
    for _, r in lineage_stats.iterrows():
        print(f"{str(r['se_task'])[:29]:<30} {int(r['n_models']):>5} "
              f"{r['mean_depth']:>6.2f} {r['median_depth']:>4.0f} "
              f"{int(r['min_depth']):>4} {int(r['max_depth']):>4} "
              f"{r['pct_original']:>5.0f}%")

    valid_tasks = set(lineage_stats["se_task"])

    # ── Top immediate ancestors ──
    print(f"\n[3/6] Computing top immediate ancestors per task...")
    all_imm, top_imm = compute_top_immediate_ancestors(df, valid_tasks, top_n=TOP_N)
    all_imm.to_csv(os.path.join(OUTPUT_DIR, "all_immediate_ancestors_per_task.csv"), index=False)
    top_imm.to_csv(os.path.join(OUTPUT_DIR, f"top{TOP_N}_immediate_ancestors_per_task.csv"), index=False)
    print(f"  ✓ Saved top-{TOP_N} immediate ancestors per task")

    # Show sample
    sample_task = lineage_stats.iloc[0]["se_task"]
    print(f"\n  Example — '{sample_task}' top-{TOP_N} immediate ancestors:")
    sample = top_imm[top_imm["se_task"] == sample_task]
    print(sample[["rank", "immediate_ancestor", "n_immediate_descendants", "share_pct"]]
          .to_string(index=False))

    # ── Top root ancestors ──
    print(f"\n[4/6] Computing top root ancestors per task...")
    all_root, top_root = compute_top_root_ancestors(df, valid_tasks, top_n=TOP_N)
    all_root.to_csv(os.path.join(OUTPUT_DIR, "all_root_ancestors_per_task.csv"), index=False)
    top_root.to_csv(os.path.join(OUTPUT_DIR, f"top{TOP_N}_root_ancestors_per_task.csv"), index=False)
    print(f"  ✓ Saved top-{TOP_N} root ancestors per task")

    print(f"\n  Example — '{sample_task}' top-{TOP_N} root ancestors:")
    sample_root = top_root[top_root["se_task"] == sample_task]
    print(sample_root[["rank", "root_ancestor", "n_root_descendants", "share_pct"]]
          .to_string(index=False))

    # ── Combined summary ──
    print(f"\n[5/6] Building combined summary...")
    summary = build_combined_summary(lineage_stats, top_imm, top_root)
    summary.to_csv(
        os.path.join(OUTPUT_DIR, "combined_task_summary.csv"),
        index=False, float_format="%.2f",
    )

    # Check how often top-1 immediate == top-1 root
    same_count = summary["same_top1"].sum()
    total_tasks = len(summary)
    print(f"  ✓ Top-1 immediate == Top-1 root in {same_count}/{total_tasks} tasks "
          f"({same_count / total_tasks * 100:.0f}%)")

    print(f"\n{'SE Task':<25} {'μ Depth':>7} {'Top-1 Immediate':<30} {'%':>5} {'Top-1 Root':<30} {'%':>5}")
    print("─" * 110)
    for _, r in summary.iterrows():
        t = str(r["se_task"])[:24]
        imm = str(r.get("top1_immediate_ancestor", "—"))[:29]
        root = str(r.get("top1_root_ancestor", "—"))[:29]
        imm_p = f"{r['top1_imm_pct']:.1f}" if pd.notna(r.get("top1_imm_pct")) else "—"
        root_p = f"{r['top1_root_pct']:.1f}" if pd.notna(r.get("top1_root_pct")) else "—"
        print(f"{t:<25} {r['mean_depth']:>7.2f} {imm:<30} {imm_p:>5} {root:<30} {root_p:>5}")

    # ── Visualizations ──
    print(f"\n[6/6] Generating visualizations...")
    plot_lineage_stats_per_task(lineage_stats,
                                os.path.join(OUTPUT_DIR, "lineage_depth_per_task.png"))
    plot_depth_composition(lineage_stats,
                           os.path.join(OUTPUT_DIR, "depth_composition_per_task.png"))
    plot_top_ancestors_comparison(summary,
                                  os.path.join(OUTPUT_DIR, "top1_immediate_vs_root.png"))
    plot_immediate_vs_root_heatmap(
        top_imm, top_root, valid_tasks,
        os.path.join(OUTPUT_DIR, "immediate_vs_root_heatmap.png"),
    )

    # ── LaTeX ──
    print("\n  Generating LaTeX tables...")
    with open(os.path.join(OUTPUT_DIR, "table_lineage_stats.tex"), "w") as f:
        f.write(generate_latex_lineage_stats(lineage_stats))
    with open(os.path.join(OUTPUT_DIR, "table_top1_ancestors.tex"), "w") as f:
        f.write(generate_latex_combined(summary))
    with open(os.path.join(OUTPUT_DIR, "table_top_n_detail.tex"), "w") as f:
        f.write(generate_latex_top_n_per_task(top_imm, top_root, top_n=3))
    print("  → Saved LaTeX tables")

    # ── Done ──
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)
    print(f"All outputs in: {OUTPUT_DIR}/")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        print(f"  - {f}")


if __name__ == "__main__":
    main()
