"""
RQ-L1.3: Adaptation Strategy Distribution
===========================================
Are some SE tasks disproportionately associated with certain adaptation types?

Approach (designed for skewed data — 70 tasks, 1 to 1000+ models each):
  - Task level:  Descriptive stats + standardized residuals (no chi-square)
  - Activity level: Chi-square + Cramér's V + residuals (5 balanced groups)
    - Tasks with < 10 models grouped into activity-specific "Other Tasks" buckets

Requirements:
  pip install neo4j pandas scipy matplotlib seaborn
"""

import os
import warnings
import numpy as np
import pandas as pd
from neo4j import GraphDatabase
from scipy.stats import chi2_contingency
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "01234567")
MIN_MODELS_PER_TASK = 10  # tasks below this → activity-specific "Other Tasks"
ALPHA = 0.05
OUTPUT_DIR = "rq_l1_3_adaptation_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

STRATEGY_ORDER = ["Original", "Fine-tuned", "Quantized", "Adapter", "Merge"]
STRATEGY_COLORS = {
    "Original": "#4C72B0",
    "Fine-tuned": "#55A868",
    "Quantized": "#C44E52",
    "Adapter": "#8172B3",
    "Merge": "#CCB974",
}


# ═════════════════════════════════════════════
# DATA EXTRACTION
# ═════════════════════════════════════════════

def get_adaptation_data(driver):
    """Extract adaptation strategy per SEModel with task and activity."""
    query = """
    MATCH (m:SEModel)-[:SUITABLE_FOR]->(t:SETask)
    OPTIONAL MATCH (t)-[:USED_FOR]->(a:SEActivity)

    OPTIONAL MATCH (m)-[ft:IS_FINETUNED_FROM]->()
    OPTIONAL MATCH (m)-[qt:IS_QUANTIZED_FROM]->()
    OPTIONAL MATCH (m)-[ad:IS_ADAPTER_OF]->()
    OPTIONAL MATCH (m)-[mg:IS_MERGE_OF]->()

    WITH DISTINCT m, t, a,
         count(DISTINCT ft) > 0 AS is_finetuned,
         count(DISTINCT qt) > 0 AS is_quantized,
         count(DISTINCT ad) > 0 AS is_adapter,
         count(DISTINCT mg) > 0 AS is_merge

    RETURN
        m.id   AS model_id,
        t.id   AS task_id,
        a.id   AS activity_name,
        is_finetuned, is_quantized, is_adapter, is_merge
    """
    records = []
    with driver.session() as session:
        for r in session.run(query):
            records.append({
                "model_id": r["model_id"],
                "task_id": r["task_id"],
                "activity_name": r["activity_name"],
                "is_finetuned": r["is_finetuned"],
                "is_quantized": r["is_quantized"],
                "is_adapter": r["is_adapter"],
                "is_merge": r["is_merge"],
            })
    df = pd.DataFrame(records)
    if not df.empty:
        df = df.drop_duplicates(subset=["model_id", "task_id"]).reset_index(drop=True)
    return df


def classify_strategy(row):
    """Classify adaptation strategy. Multi-type → take the first."""
    for flag, label in [("is_finetuned", "Fine-tuned"), ("is_quantized", "Quantized"),
                        ("is_adapter", "Adapter"), ("is_merge", "Merge")]:
        if row[flag]:
            return label
    return "Original"


def group_small_tasks(df, min_models):
    """Rename task groups with < min_models models to activity-specific 'Other Tasks' buckets."""
    df = df.copy()
    df["activity_name"] = df["activity_name"].fillna("Unknown Activity")

    task_counts = df.groupby(["activity_name", "task_id"])["model_id"].nunique()
    small_tasks = task_counts[task_counts < min_models].reset_index()

    if small_tasks.empty:
        return df, 0

    small_tasks["group_label"] = small_tasks["activity_name"].astype(str).map(
        lambda activity: f"Other Tasks ({activity})"
    )

    df = df.merge(
        small_tasks[["activity_name", "task_id", "group_label"]],
        on=["activity_name", "task_id"],
        how="left",
    )
    df["task_id"] = df["group_label"].fillna(df["task_id"])
    df = df.drop(columns=["group_label"])
    return df, len(small_tasks)


# ═════════════════════════════════════════════
# STATISTICAL HELPERS
# ═════════════════════════════════════════════

def cramers_v(table):
    """Cramér's V effect size."""
    chi2, _, _, _ = chi2_contingency(table)
    n = table.values.sum()
    k = min(table.shape) - 1
    if k == 0 or n == 0:
        return 0.0, "negligible"
    v = np.sqrt(chi2 / (n * k))
    if v < 0.1:
        return v, "negligible"
    elif v < 0.3:
        return v, "small"
    elif v < 0.5:
        return v, "medium"
    return v, "large"


def adjusted_residuals(table):
    """Adjusted standardized residuals. |value| > 2 = noteworthy."""
    _, _, _, expected = chi2_contingency(table)
    observed = table.values
    row_t = observed.sum(axis=1, keepdims=True)
    col_t = observed.sum(axis=0, keepdims=True)
    n = observed.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        resid = (observed - expected) / np.sqrt(
            expected * (1 - row_t / n) * (1 - col_t / n)
        )
    resid = np.nan_to_num(resid, nan=0.0, posinf=0.0, neginf=0.0)
    return pd.DataFrame(resid, index=table.index, columns=table.columns)


# ═════════════════════════════════════════════
# TASK-LEVEL ANALYSIS (descriptive + residuals)
# ═════════════════════════════════════════════

def task_level_analysis(df):
    """Descriptive stats and residual analysis at the task level."""
    print("\n" + "─" * 60)
    print("TASK-LEVEL ANALYSIS")
    print("─" * 60)

    # ── Counts & proportions ──
    contingency = pd.crosstab(df["task_id"], df["strategy"])
    for s in STRATEGY_ORDER:
        if s not in contingency.columns:
            contingency[s] = 0
    contingency = contingency[STRATEGY_ORDER]

    proportions = contingency.div(contingency.sum(axis=1), axis=0)
    contingency["total"] = contingency.sum(axis=1)
    contingency = contingency.sort_values("total", ascending=False)
    proportions = proportions.reindex(contingency.index)

    print(f"\n  Tasks after grouping: {len(contingency)}")
    print(f"\n  Strategy counts per task:")
    print(contingency.to_string())

    # ── Standardized residuals ──
    # Use contingency without the total column
    cont_clean = contingency[STRATEGY_ORDER]
    resid = adjusted_residuals(cont_clean)

    # Extract noteworthy cells
    noteworthy = []
    for task in resid.index:
        for strat in resid.columns:
            val = resid.loc[task, strat]
            if abs(val) > 2:
                noteworthy.append({
                    "task": task,
                    "strategy": strat,
                    "residual": round(val, 2),
                    "direction": "over-represented" if val > 0 else "under-represented",
                    "observed": int(cont_clean.loc[task, strat]),
                })
    noteworthy_df = pd.DataFrame(noteworthy).sort_values("residual", key=abs, ascending=False)

    print(f"\n  Noteworthy cells (|residual| > 2): {len(noteworthy_df)}")
    if len(noteworthy_df) > 0:
        print(noteworthy_df.to_string(index=False))

    # ── Save ──
    contingency.to_csv(os.path.join(OUTPUT_DIR, "task_strategy_counts.csv"))
    proportions.to_csv(os.path.join(OUTPUT_DIR, "task_strategy_proportions.csv"), float_format="%.4f")
    resid.to_csv(os.path.join(OUTPUT_DIR, "task_residuals.csv"), float_format="%.3f")
    if len(noteworthy_df) > 0:
        noteworthy_df.to_csv(os.path.join(OUTPUT_DIR, "task_noteworthy_residuals.csv"), index=False)

    return contingency, proportions, resid, noteworthy_df


# ═════════════════════════════════════════════
# ACTIVITY-LEVEL ANALYSIS (chi-square + residuals)
# ═════════════════════════════════════════════

def activity_level_analysis(df):
    """Chi-square test at the activity level (5 balanced groups)."""
    print("\n" + "─" * 60)
    print("ACTIVITY-LEVEL ANALYSIS")
    print("─" * 60)

    # Deduplicate at model × activity level
    df_act = df.dropna(subset=["activity_name"])
    df_act = df_act.drop_duplicates(subset=["model_id", "activity_name"])

    contingency = pd.crosstab(df_act["activity_name"], df_act["strategy"])
    for s in STRATEGY_ORDER:
        if s not in contingency.columns:
            contingency[s] = 0
    contingency = contingency[STRATEGY_ORDER]

    proportions = contingency.div(contingency.sum(axis=1), axis=0)

    print(f"\n  Counts:")
    print(contingency.to_string())
    print(f"\n  Proportions:")
    print(proportions.round(3).to_string())

    # ── Chi-square ──
    chi2, p_value, dof, expected = chi2_contingency(contingency)
    v, v_mag = cramers_v(contingency)
    resid = adjusted_residuals(contingency)

    print(f"\n  χ²         : {chi2:.4f}")
    print(f"  p-value    : {p_value:.2e}")
    print(f"  dof        : {dof}")
    print(f"  Cramér's V : {v:.4f} ({v_mag})")
    print(f"  Significant: {'YES' if p_value < ALPHA else 'NO'} (α={ALPHA})")

    print(f"\n  Residuals:")
    print(resid.round(2).to_string())

    # Noteworthy cells
    noteworthy = []
    for act in resid.index:
        for strat in resid.columns:
            val = resid.loc[act, strat]
            if abs(val) > 2:
                noteworthy.append({
                    "activity": act, "strategy": strat,
                    "residual": round(val, 2),
                    "direction": "over" if val > 0 else "under",
                })
    if noteworthy:
        print(f"\n  Noteworthy cells (|r| > 2):")
        for n in noteworthy:
            print(f"    {n['activity']} × {n['strategy']}: r={n['residual']} ({n['direction']})")

    # ── Save ──
    chi_result = {
        "chi2": chi2, "p_value": p_value, "dof": dof,
        "cramers_v": round(v, 4), "v_magnitude": v_mag,
        "significant": p_value < ALPHA,
    }
    pd.DataFrame([chi_result]).to_csv(
        os.path.join(OUTPUT_DIR, "activity_chi_square.csv"), index=False
    )
    contingency_with_total = contingency.copy()
    contingency_with_total["total"] = contingency.sum(axis=1)
    contingency_with_total.to_csv(os.path.join(OUTPUT_DIR, "activity_strategy_counts.csv"))
    proportions.to_csv(os.path.join(OUTPUT_DIR, "activity_strategy_proportions.csv"), float_format="%.4f")
    resid.to_csv(os.path.join(OUTPUT_DIR, "activity_residuals.csv"), float_format="%.3f")

    return contingency, proportions, resid, chi_result


def top_task_reuse_distribution_by_activity(df, top_n=3):
    """For each activity, return the top N tasks and their strategy mix."""
    print("\n" + "─" * 60)
    print(f"TOP-{top_n} TASK REUSE DISTRIBUTION BY ACTIVITY")
    print("─" * 60)

    df_act = df.dropna(subset=["activity_name", "task_id", "strategy"]).copy()
    df_act = df_act.drop_duplicates(subset=["model_id", "activity_name", "task_id"])

    rows = []
    for activity in sorted(df_act["activity_name"].unique()):
        act_df = df_act[df_act["activity_name"] == activity]
        task_counts = (
            act_df.groupby("task_id")["model_id"]
            .nunique()
            .sort_values(ascending=False)
        )
        top_tasks = task_counts.head(top_n)

        for rank, (task_id, total_models) in enumerate(top_tasks.items(), start=1):
            task_df = act_df[act_df["task_id"] == task_id]
            strategy_counts = task_df["strategy"].value_counts().reindex(STRATEGY_ORDER).fillna(0).astype(int)

            row = {
                "activity_name": activity,
                "rank": rank,
                "task_id": task_id,
                "total_models": int(total_models),
            }
            for strat in STRATEGY_ORDER:
                row[f"{strat}_count"] = int(strategy_counts.get(strat, 0))
                row[f"{strat}_pct"] = round((strategy_counts.get(strat, 0) / total_models * 100) if total_models else 0.0, 2)
            rows.append(row)

    result_df = pd.DataFrame(rows)
    if not result_df.empty:
        result_df = result_df.sort_values(["activity_name", "rank"]).reset_index(drop=True)

    out_csv = os.path.join(OUTPUT_DIR, f"activity_top_{top_n}_task_reuse_distribution.csv")
    result_df.to_csv(out_csv, index=False)
    print(f"  → Saved: {out_csv}")
    if not result_df.empty:
        print(f"\n  Top-{top_n} tasks by activity:")
        display_cols = ["activity_name", "rank", "task_id", "total_models"] + [f"{s}_count" for s in STRATEGY_ORDER]
        print(result_df[display_cols].to_string(index=False))

    return result_df


def plot_top_task_reuse_distribution_by_activity(result_df, output_path):
    """Plot strategy mix for the top tasks within each activity."""
    if result_df.empty:
        return

    activities = list(result_df["activity_name"].drop_duplicates())
    fig, axes = plt.subplots(len(activities), 1, figsize=(14, max(4, len(activities) * 2.8)))
    if len(activities) == 1:
        axes = [axes]

    for ax, activity in zip(axes, activities):
        subset = result_df[result_df["activity_name"] == activity].sort_values("rank")
        bottoms = np.zeros(len(subset))
        for strat in STRATEGY_ORDER:
            values = subset[f"{strat}_pct"].values
            ax.barh(subset["task_id"], values, left=bottoms,
                    color=STRATEGY_COLORS[strat], edgecolor="white", label=strat if activity == activities[0] else None)
            bottoms += values

        for idx, (_, row) in enumerate(subset.iterrows()):
            ax.text(101, idx, f"n={int(row['total_models'])}", va="center", fontsize=9)

        ax.set_xlim(0, 110)
        ax.set_title(activity, fontsize=12, fontweight="bold")
        ax.set_xlabel("Strategy share within task (%)", fontsize=11)
        ax.set_ylabel("Task", fontsize=10)
        ax.grid(axis="x", alpha=0.2)

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, title="Strategy", loc="upper right", bbox_to_anchor=(0.99, 0.99))
    fig.suptitle("Top 3 Tasks per SE Activity: Reuse Type Distribution", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → {output_path}")


def generate_latex_top_task_reuse_distribution(result_df, top_n=3):
    """LaTeX table for top tasks per activity with strategy mix."""
    short = {"Original": "Orig", "Fine-tuned": "FT", "Quantized": "Quant", "Adapter": "Adpt", "Merge": "Mrg"}
    strategy_cols = STRATEGY_ORDER
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Top " + str(top_n) + r" tasks per SE activity and their reuse type distribution.}",
        r"\label{tab:activity_top_task_reuse}",
        r"\footnotesize",
        r"\begin{tabular}{llr" + "r" * len(strategy_cols) + r"}",
        r"\toprule",
        "Activity & Rank & Task & " + " & ".join(short.get(s, s) for s in strategy_cols) + r" & Total \\",
        r"\midrule",
    ]

    for _, row in result_df.iterrows():
        act = str(row["activity_name"])
        task = str(row["task_id"])
        if len(act) > 24:
            act = act[:21] + "..."
        if len(task) > 28:
            task = task[:25] + "..."
        vals = " & ".join(
            f"{int(row[f'{s}_count'])} ({row[f'{s}_pct']:.0f}\\%)"
            for s in strategy_cols
        )
        lines.append(
            f"  {act} & {int(row['rank'])} & {task} & {vals} & {int(row['total_models'])} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


# ═════════════════════════════════════════════
# VISUALIZATIONS
# ═════════════════════════════════════════════

def plot_global_distribution(df, output_path):
    """Bar chart of overall strategy distribution."""
    counts = df["strategy"].value_counts().reindex(STRATEGY_ORDER).dropna()
    total = counts.sum()

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(counts.index, counts.values,
                  color=[STRATEGY_COLORS[s] for s in counts.index], edgecolor="white")
    for bar, val in zip(bars, counts.values):
        pct = val / total * 100
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
                f"{int(val)} ({pct:.1f}%)", ha="center", fontsize=9)
    ax.set_xlabel("Adaptation Strategy", fontsize=12)
    ax.set_ylabel("Number of Models", fontsize=12)
    ax.set_title("Overall Adaptation Strategy Distribution", fontsize=14)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → {output_path}")


def plot_task_stacked_bar(proportions, output_path):
    """Stacked bar: strategy proportions per task."""
    plot_data = proportions.sort_values("Original", ascending=True)

    fig, ax = plt.subplots(figsize=(14, max(6, len(plot_data) * 0.45)))
    plot_data.plot(
        kind="barh", stacked=True,
        color=[STRATEGY_COLORS.get(s, "#999") for s in plot_data.columns],
        ax=ax, edgecolor="white", linewidth=0.5,
    )
    ax.set_xlabel("Proportion", fontsize=12)
    ax.set_ylabel("SE Task", fontsize=12)
    ax.set_title("Adaptation Strategy Proportions per SE Task", fontsize=14)
    ax.legend(title="Strategy", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
    ax.set_xlim(0, 1)
    ax.tick_params(axis="y", labelsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → {output_path}")


def plot_task_residuals_heatmap(resid, output_path, task_activity_map=None):
    """Heatmap of standardized residuals at task level.

    - Drops tasks that have no significant residual (all |r| <= 2).
    - Groups/reorders tasks by activity when `task_activity_map` provided.
    - Colors y-axis tick labels by activity and adds a legend.
    """
    # Mask non-significant cells (|residual| <= 2)
    mask = resid.abs() <= 2

    # Keep only tasks with at least one noteworthy cell
    keep_mask = ~mask.all(axis=1)
    if keep_mask.sum() == 0:
        print("  → No tasks with significant residuals to plot. Skipping heatmap.")
        return

    resid_f = resid.loc[keep_mask.index[keep_mask]].copy()
    mask_f = mask.loc[resid_f.index]

    # If a mapping from task -> activity is provided, group tasks by activity
    activity_for_task = {}
    if task_activity_map:
        for t in resid_f.index:
            activity_for_task[t] = task_activity_map.get(t, "Unknown")
        # Order by activity then by total residual magnitude
        order = (
            pd.DataFrame({"task": resid_f.index})
            .assign(activity=lambda d: d["task"].map(activity_for_task))
            .assign(mag=lambda d: resid_f.abs().sum(axis=1).values)
            .sort_values(["activity", "mag"], ascending=[True, False])
            ["task"]
            .tolist()
        )
        resid_f = resid_f.reindex(order)
        mask_f = mask_f.reindex(order)

    # Build annotation matrix after any reordering and blank masked cells
    annot = resid_f.round(2).astype(str)
    annot = annot.mask(mask_f, "")

    fig, ax = plt.subplots(figsize=(10, max(6, len(resid_f) * 0.35)))
    sns.heatmap(
        resid_f, mask=mask_f, cmap="RdBu_r", center=0, annot=annot, fmt="",
        linewidths=0.5, cbar_kws={"label": "Adjusted Std. Residual"}, ax=ax,
    )

    ax.set_title("Task × Strategy Residuals (only |value| > 2 shown)", fontsize=13)
    ax.set_ylabel("SE Task", fontsize=11)
    ax.set_xlabel("Adaptation Strategy", fontsize=11)

    # Color ytick labels by activity when mapping available
    if task_activity_map:
        activities = list(dict.fromkeys(activity_for_task[t] for t in resid_f.index))
        palette = sns.color_palette("tab10", n_colors=max(3, len(activities)))
        activity_color_map = {act: palette[i % len(palette)] for i, act in enumerate(activities)}

        # Apply colors to ytick labels
        yticks = ax.get_yticklabels()
        for lbl in yticks:
            text = lbl.get_text()
            act = activity_for_task.get(text, "Unknown")
            rgb = activity_color_map.get(act, (0, 0, 0))
            lbl.set_color(rgb)

        # Add legend for activities
        from matplotlib.patches import Patch
        patches = [Patch(color=activity_color_map[a], label=a) for a in activities]
        ax.legend(
            handles=patches,
            title="Activity",
            bbox_to_anchor=(0.5, -0.16),
            loc="upper center",
            ncol=2,
            fontsize=8,
            frameon=True,
        )

    ax.tick_params(axis="y", labelsize=8)
    fig.subplots_adjust(bottom=0.22)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → {output_path}")


def plot_activity_stacked_bar(proportions, output_path):
    """Stacked bar at activity level."""
    plot_data = proportions.sort_values("Original", ascending=True)

    fig, ax = plt.subplots(figsize=(12, 6))
    plot_data.plot(
        kind="barh", stacked=True,
        color=[STRATEGY_COLORS.get(s, "#999") for s in plot_data.columns],
        ax=ax, edgecolor="white", linewidth=0.5,
    )
    ax.set_xlabel("Proportion", fontsize=12)
    ax.set_ylabel("SE Activity", fontsize=12)
    ax.set_title("Adaptation Strategy Proportions per SE Activity", fontsize=14)
    ax.legend(title="Strategy", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.set_xlim(0, 1)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → {output_path}")


def plot_activity_residuals_heatmap(resid, output_path):
    """Heatmap at activity level."""
    # Mask non-significant cells (|residual| <= 2)
    mask = resid.abs() <= 2
    annot = resid.round(2)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(
        resid, mask=mask, cmap="RdBu_r", center=0, annot=annot, fmt=".2f",
        linewidths=1, square=True, cbar_kws={"label": "Adjusted Std. Residual"}, ax=ax,
    )
    ax.set_title("Activity × Strategy Residuals (only |value| > 2 shown)", fontsize=13)
    ax.set_ylabel("SE Activity", fontsize=11)
    ax.set_xlabel("Adaptation Strategy", fontsize=11)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → {output_path}")


# ═════════════════════════════════════════════
# LaTeX TABLES
# ═════════════════════════════════════════════

def generate_latex_task_table(contingency, proportions):
    """LaTeX: task strategy counts with proportions."""
    strategies = [s for s in STRATEGY_ORDER if s in contingency.columns]
    short = {"Original": "Orig", "Fine-tuned": "FT", "Quantized": "Quant",
             "Adapter": "Adpt", "Merge": "Mrg"}

    header = " & ".join(short.get(s, s) for s in strategies)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Adaptation strategy distribution per SE task (tasks with $<$"
        + str(MIN_MODELS_PER_TASK)
        + r" models grouped into activity-specific Other Tasks buckets).}",
        r"\label{tab:adaptation_task}",
        r"\footnotesize",
        r"\begin{tabular}{l" + "r" * (len(strategies) + 1) + "}",
        r"\toprule",
        f"SE Task & {header} & Total \\\\",
        r"\midrule",
    ]
    for task in contingency.index:
        name = str(task)
        if len(name) > 28:
            name = name[:25] + "..."
        vals = " & ".join(
            f"{int(contingency.loc[task, s])} ({proportions.loc[task, s]*100:.0f}\\%)"
            for s in strategies
        )
        total = int(contingency.loc[task, "total"])
        lines.append(f"  {name} & {vals} & {total} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def generate_latex_activity_table(contingency, proportions, chi_result):
    """LaTeX: activity strategy counts with chi-square summary."""
    strategies = [s for s in STRATEGY_ORDER if s in contingency.columns]
    short = {"Original": "Orig", "Fine-tuned": "FT", "Quantized": "Quant",
             "Adapter": "Adpt", "Merge": "Mrg"}
    header = " & ".join(short.get(s, s) for s in strategies)

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Adaptation strategy distribution per SE activity. "
        r"Cell values show count (\%).}",
        r"\label{tab:adaptation_activity}",
        r"\begin{tabular}{l" + "r" * (len(strategies) + 1) + "}",
        r"\toprule",
        f"Activity & {header} & Total \\\\",
        r"\midrule",
    ]
    for act in contingency.index:
        vals = " & ".join(
            f"{int(contingency.loc[act, s])} ({proportions.loc[act, s]*100:.0f}\\%)"
            for s in strategies
        )
        total = int(contingency.sum(axis=1).loc[act])
        lines.append(f"  {act} & {vals} & {total} \\\\")
    lines.append(r"\midrule")
    lines.append(
        f"  \\multicolumn{{{len(strategies)+2}}}{{l}}"
        f"{{$\\chi^2={chi_result['chi2']:.2f}$, "
        f"$p={chi_result['p_value']:.2e}$, "
        f"Cram\\'er's $V={chi_result['cramers_v']:.3f}$ "
        f"({chi_result['v_magnitude']})}} \\\\"
    )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


# ═════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════

def main():
    print("=" * 60)
    print("RQ-L1.3: Adaptation Strategy Distribution")
    print("=" * 60)

    # ── Connect & extract ──
    print("\n[1/5] Connecting to Neo4j...")
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    try:
        driver.verify_connectivity()
        print("  ✓ Connected")
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return

    df = get_adaptation_data(driver)
    driver.close()

    df["strategy"] = df.apply(classify_strategy, axis=1)
    print(f"  ✓ {len(df)} model-task records")
    print(f"  ✓ {df['model_id'].nunique()} unique models")
    print(f"  ✓ {df['task_id'].nunique()} SE tasks")

    # Global distribution
    global_dist = df.drop_duplicates("model_id")["strategy"].value_counts()
    total = global_dist.sum()
    print(f"\n  Global strategy distribution (unique models):")
    for s in STRATEGY_ORDER:
        c = global_dist.get(s, 0)
        print(f"    {s:15s}: {c:>5} ({c/total*100:.1f}%)")

    # ── Group small tasks ──
    print(f"\n[2/5] Grouping tasks with < {MIN_MODELS_PER_TASK} models into activity-specific 'Other Tasks' buckets...")
    df, n_grouped = group_small_tasks(df, MIN_MODELS_PER_TASK)
    print(f"  ✓ {n_grouped} task-activity groups → activity-specific 'Other Tasks'")
    print(f"  ✓ {df['task_id'].nunique()} task groups remaining")

    # ── Task-level analysis ──
    print("\n[3/5] Task-level analysis (descriptive + residuals)...")
    task_cont, task_prop, task_resid, task_noteworthy = task_level_analysis(df)

    # ── Activity-level analysis ──
    print("\n[4/5] Activity-level analysis (chi-square)...")
    act_cont, act_prop, act_resid, chi_result = activity_level_analysis(df)

    # ── Top-3 task reuse distribution per activity ──
    print("\n[4/5] Top-3 task reuse distribution per activity...")
    activity_top_tasks = top_task_reuse_distribution_by_activity(df, top_n=3)

    # ── Visualizations & LaTeX ──
    print("\n[5/5] Generating outputs...")
    plot_global_distribution(
        df.drop_duplicates("model_id"),
        os.path.join(OUTPUT_DIR, "global_strategy_distribution.png"),
    )
    plot_task_stacked_bar(task_prop, os.path.join(OUTPUT_DIR, "task_stacked_bar.png"))
    # Build a mapping task_id -> most frequent activity (if available)
    task_activity_map = {}
    tmp = df.dropna(subset=["activity_name", "task_id"]).copy()
    if not tmp.empty:
        task_activity_map = (
            tmp.groupby("task_id")["activity_name"]
            .agg(lambda x: x.value_counts().index[0])
            .to_dict()
        )

    plot_task_residuals_heatmap(
        task_resid,
        os.path.join(OUTPUT_DIR, "task_residuals_heatmap.png"),
        task_activity_map=task_activity_map,
    )
    plot_activity_stacked_bar(act_prop, os.path.join(OUTPUT_DIR, "activity_stacked_bar.png"))
    plot_activity_residuals_heatmap(act_resid, os.path.join(OUTPUT_DIR, "activity_residuals_heatmap.png"))
    plot_top_task_reuse_distribution_by_activity(
        activity_top_tasks,
        os.path.join(OUTPUT_DIR, "activity_top_3_task_reuse_distribution.png"),
    )

    with open(os.path.join(OUTPUT_DIR, "table_task.tex"), "w") as f:
        f.write(generate_latex_task_table(task_cont, task_prop))
    with open(os.path.join(OUTPUT_DIR, "table_activity.tex"), "w") as f:
        f.write(generate_latex_activity_table(act_cont, act_prop, chi_result))
    with open(os.path.join(OUTPUT_DIR, "table_activity_top_3_task_reuse.tex"), "w") as f:
        f.write(generate_latex_top_task_reuse_distribution(activity_top_tasks, top_n=3))
    print("  → Saved LaTeX tables")

    # ── Summary ──
    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)
    print(f"All outputs in: {OUTPUT_DIR}/")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        print(f"  - {f}")


if __name__ == "__main__":
    main()