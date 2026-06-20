"""
Model Family Analysis
======================
Groups base models into model families (Qwen, LLaMA, Mistral, etc.)
by detecting the underlying architecture from the full model ID — not
just the org prefix, since community contributors like DavidAU and
mradermacher publish models named after their parent family.

Produces:
  - Family-level summary: members, total descendants, share, SE tasks
  - Cumulative family coverage
  - Per-family member breakdown
  - Visualizations + LaTeX tables

Input:  global_base_model_ranking.csv
Output: model_family_analysis/

Requirements:
  pip install pandas matplotlib seaborn
"""

import os
import re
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
INPUT_CSV = os.getenv("INPUT_CSV", "rq_l1_2_dominant_ancestors/global_base_model_ranking.csv")
OUTPUT_DIR = "model_family_analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ═════════════════════════════════════════════
# FAMILY CLASSIFICATION
# ═════════════════════════════════════════════

# Rules match against the FULL model ID (org/model-name).
# Checked top-to-bottom; first match wins.
# Patterns look at the model name portion to catch community forks.
FAMILY_RULES = [
    # ── Qwen family (match Qwen anywhere in the name) ──
    (r"(?i)(qwen|Qwen)", "Qwen"),

    # ── LLaMA family (includes CodeLlama — it's LLaMA fine-tuned for code) ──
    (r"(?i)(codellama|code[-_]?llama)", "LLaMA"),
    (r"(?i)(llama|Llama|TinyLlama)", "LLaMA"),
    # L3, L3.1, L3.2 = community shorthand for LLaMA 3.x
    (r"(?i)(/L3[\.\-]|/L3-)", "LLaMA"),

    # ── Mistral / Mixtral / Magistral / Devstral ──
    (r"(?i)(mistral|mixtral|magistral|devstral|pixtral)", "Mistral"),

    # ── DeepSeek ──
    (r"(?i)(deepseek|DeepSeek)", "DeepSeek"),

    # ── Microsoft: Phi ──
    (r"(?i)(microsoft/phi|phi[-_ ]?[0-9]|phi[-_ ]?mini)", "Phi"),
    # ── Microsoft: CodeBERT and friends ──
    (r"(?i)(codebert|graphcodebert|unixcoder)", "CodeBERT"),
    (r"(?i)(deberta)", "DeBERTa"),

    # ── Google: Gemma ──
    (r"(?i)(gemma|codegemma)", "Gemma"),
    # ── Google: T5 / Flan ──
    (r"(?i)(t5[-_ ]|flan[-_]?t5|ul2|byt5|codet5)", "T5"),
    # ── Google: BERT ──
    (r"(?i)(google[-/]bert|bert-base|bert-large|bert[-_]uncased|bert[-_]cased)", "BERT"),

    # ── OpenAI: GPT-2 ──
    (r"(?i)(gpt[-_ ]?2|gpt2|distilgpt2|openai.*gpt)", "GPT-2"),

    # ── BigCode: StarCoder ──
    (r"(?i)(starcoder|starcoderbase|bigcode)", "StarCoder"),

    # ── Salesforce: CodeGen ──
    (r"(?i)(codegen[-_ ]|Salesforce/codegen)", "CodeGen"),

    # ── IBM: Granite ──
    (r"(?i)(granite|ibm[-/]granite)", "Granite"),

    # ── EleutherAI: GPT-Neo/J, Pythia ──
    (r"(?i)(pythia|gpt[-_ ]?neo|gpt[-_ ]?j|eleutherai)", "EleutherAI"),

    # ── BLOOM (BigScience) ──
    (r"(?i)(bloom|bigscience)", "BLOOM"),

    # ── RoBERTa ──
    (r"(?i)(roberta|xlm[-_]?roberta)", "RoBERTa"),

    # ── Falcon ──
    (r"(?i)(falcon|tiiuae)", "Falcon"),

    # ── Yi ──
    (r"(?i)(01[-_]ai/yi|yi[-_ ])", "Yi"),

    # ── InternLM ──
    (r"(?i)(internlm)", "InternLM"),

    # ── NVIDIA / Nemotron ──
    (r"(?i)(nvidia|nemotron)", "NVIDIA"),

    # ── Cohere ──
    (r"(?i)(cohere|c4ai[-_]command)", "Cohere"),

    # ── StabilityAI ──
    (r"(?i)(stabilityai|stable[-_ ]?code|stable[-_ ]?lm)", "StabilityAI"),

    # ── AllenAI / OLMo ──
    (r"(?i)(allenai|olmo)", "AllenAI"),

    # ── GLM / ChatGLM (zai-org or THUDM) ──
    (r"(?i)(glm[-_ ]|chatglm|zai[-_]org)", "GLM"),

    # ── DistilBERT ──
    (r"(?i)(distilbert)", "DistilBERT"),
    # ── BART (Facebook) ──
    (r"(?i)(facebook.*bart|bart[-_ ]large|bart[-_ ]base)", "BART"),
    # ── Sentence Transformers ──
    (r"(?i)(sentence[-_]transformers)", "Sentence-Transformers"),

    # ── EXAONE ──
    (r"(?i)(exaone|lgai)", "EXAONE"),

    # ── MiniMax ──
    (r"(?i)(minimax)", "MiniMax"),

    # ── Replit ──
    (r"(?i)(replit)", "Replit"),

    # ── HuggingFace models ──
    (r"(?i)(huggingfac|smollm|cosmopedia)", "HuggingFace"),

    # ── NousResearch ──
    (r"(?i)(nousresearch|hermes|nous)", "NousResearch"),

    # ── XLNet ──
    (r"(?i)(xlnet)", "XLNet"),

    # ── ALBERT ──
    (r"(?i)(albert)", "ALBERT"),

    # ── Baichuan ──
    (r"(?i)(baichuan)", "Baichuan"),

    # ── OpenCoder ──
    (r"(?i)(opencoder|infly)", "OpenCoder"),

    # ── inclusionAI / Ling ──
    (r"(?i)(inclusionai|ling[-_ ])", "InclusionAI"),

    # ── ByteDance / Seed ──
    (r"(?i)(bytedance|seed[-_ ]coder)", "ByteDance"),

    # ── BAAI / bge ──
    (r"(?i)(baai|bge[-_ ])", "BAAI"),

    # ── JetBrains ──
    (r"(?i)(jetbrains)", "JetBrains"),

    # ── Snowflake / Arctic ──
    (r"(?i)(snowflake|arctic)", "Snowflake"),

    # ── LiquidAI ──
    (r"(?i)(liquidai|lfm)", "LiquidAI"),

    # ── Mamba / state-spaces ──
    (r"(?i)(mamba|state[-_]spaces)", "Mamba"),

    # ── Moonshotai ──
    (r"(?i)(moonshotai|moonlight)", "MoonshotAI"),

    # ── Baidu / ERNIE ──
    (r"(?i)(baidu|ernie)", "ERNIE"),

    # ── MosaicML / MPT ──
    (r"(?i)(mosaicml|mpt[-_ ])", "MPT"),

    # ── WizardLM ──
    (r"(?i)(wizardlm|wizard[-_ ]?coder)", "WizardLM"),

    # ── Nanbeige ──
    (r"(?i)(nanbeige)", "Nanbeige"),

    # ── ServiceNow / Apriel ──
    (r"(?i)(servicenow|apriel)", "ServiceNow"),

    # ── Upstage / Solar ──
    (r"(?i)(upstage|solar[-_ ])", "Upstage"),
]


def classify_family(model_id):
    """
    Classify a base model into its model family.
    Checks full model ID against patterns — catches community forks
    like DavidAU/Qwen3-... → Qwen.
    """
    for pattern, family in FAMILY_RULES:
        if re.search(pattern, model_id):
            return family
    return "Other"


# ═════════════════════════════════════════════
# ANALYSIS
# ═════════════════════════════════════════════

def build_family_table(df):
    """Build family-level summary table."""

    # Classify each base model
    df["family"] = df["base_model"].apply(classify_family)

    # ── Family-level aggregation ──
    family_agg = df.groupby("family").agg(
        n_base_models=("base_model", "count"),
        total_descendants=("n_derived_models", "sum"),
        base_models=("base_model", lambda x: "; ".join(x.tolist())),
        top_base_model=("base_model", "first"),  # already sorted by rank
        top_base_model_descendants=("n_derived_models", "first"),
    ).reset_index()

    # Total descendants across ALL families
    grand_total = family_agg["total_descendants"].sum()
    family_agg["share_pct"] = (family_agg["total_descendants"] / grand_total * 100).round(2)
    family_agg = family_agg.sort_values("total_descendants", ascending=False).reset_index(drop=True)
    family_agg["cumulative_share_pct"] = family_agg["share_pct"].cumsum().round(2)
    family_agg["rank"] = range(1, len(family_agg) + 1)

    # ── Tasks per family ──
    # Explode tasks from the tasks column (semicolon-separated)
    task_data = df[["base_model", "tasks", "family"]].copy()
    task_data["task_list"] = task_data["tasks"].str.split("; ")
    task_exploded = task_data.explode("task_list")
    task_exploded["task_clean"] = task_exploded["task_list"].str.strip()

    family_tasks = (
        task_exploded.groupby("family")["task_clean"]
        .agg(
            n_tasks=lambda x: x.nunique(),
            tasks=lambda x: "; ".join(sorted(x.unique())),
        )
        .reset_index()
    )
    family_agg = family_agg.merge(family_tasks, on="family", how="left")

    # ── SE models per family ──
    # Collect all derived SE models from the SEmodels column if it exists
    if "SEmodels" in df.columns:
        def collect_semodels(series):
            """Collect unique SE models from Series, handling both strings and lists."""
            models = set()
            for val in series:
                if pd.isna(val) or val == "":
                    continue
                if isinstance(val, str):
                    # Split by semicolon and clean
                    for m in val.split("; "):
                        m_clean = m.strip()
                        if m_clean:
                            models.add(m_clean)
                elif isinstance(val, list):
                    # Already a list, just add items
                    for m in val:
                        m_clean = str(m).strip() if m else ""
                        if m_clean:
                            models.add(m_clean)
            return "; ".join(sorted(models))
        
        family_semodels = (
            df.groupby("family")["SEmodels"]
            .apply(collect_semodels)
            .rename("SEmodels")
        )
        family_agg = family_agg.merge(family_semodels, left_on="family", right_index=True, how="left")

    # Reorder columns
    cols_order = [
        "rank", "family", "n_base_models", "total_descendants",
        "share_pct", "cumulative_share_pct",
        "top_base_model", "top_base_model_descendants",
        "n_tasks", "tasks", "base_models",
    ]
    if "SEmodels" in family_agg.columns:
        cols_order.append("SEmodels")
    family_agg = family_agg[cols_order]

    return df, family_agg, task_exploded


def build_member_table(df):
    """Detailed table: each base model with its family assignment."""
    member_df = df[[
        "base_model", "family", "n_derived_models", "share_pct",
        "rank", "n_tasks", "tasks",
    ]].copy()
    member_df = member_df.sort_values(["family", "n_derived_models"], ascending=[True, False])
    return member_df


def analyze_other_category(df):
    """Break down the 'Other' category for inspection."""
    others = df[df["family"] == "Other"].copy()
    if len(others) == 0:
        return None

    # Group by org prefix
    others["org"] = others["base_model"].apply(
        lambda x: x.split("/")[0] if "/" in str(x) else "no-org"
    )
    org_summary = (
        others.groupby("org")
        .agg(
            n_models=("base_model", "count"),
            total_descendants=("n_derived_models", "sum"),
            models=("base_model", lambda x: "; ".join(x.head(3).tolist())),
        )
        .sort_values("total_descendants", ascending=False)
        .reset_index()
    )
    return org_summary


# ═════════════════════════════════════════════
# FAMILY × TASK MATRIX
# ═════════════════════════════════════════════

def build_family_task_matrix(task_exploded, family_agg, top_n_families=15):
    """Build a family × task matrix showing descendant counts."""
    top_families = family_agg.head(top_n_families)["family"].tolist()

    subset = task_exploded[task_exploded["family"].isin(top_families)]

    # Count unique base models per family-task pair (weighted by descendants would be better)
    # Let's merge descendants in
    matrix_data = (
        subset.groupby(["family", "task_clean"])
        .size()
        .reset_index(name="n_base_models_in_task")
    )

    pivot = matrix_data.pivot_table(
        index="task_clean", columns="family",
        values="n_base_models_in_task", fill_value=0
    )
    # Reorder columns by family rank
    pivot = pivot.reindex(columns=[f for f in top_families if f in pivot.columns])

    return pivot


# ═════════════════════════════════════════════
# VISUALIZATIONS
# ═════════════════════════════════════════════

def plot_family_bar(family_agg, top_n, output_path):
    """Horizontal bar chart of top N families by total descendants."""
    top = family_agg.head(top_n).sort_values("total_descendants", ascending=True)

    fig, ax = plt.subplots(figsize=(12, max(6, top_n * 0.45)))
    bars = ax.barh(top["family"], top["total_descendants"],
                    color="#4C72B0", edgecolor="white")

    for i, (_, row) in enumerate(top.iterrows()):
        ax.text(row["total_descendants"] + 5, i,
                f"{row['share_pct']:.1f}%  ({int(row['n_base_models'])} base models)",
                va="center", fontsize=9, color="#555")

    ax.set_xlabel("Total Descendant SE Models", fontsize=12)
    ax.set_ylabel("Model Family", fontsize=13)
    ax.set_title(f"Top {top_n} Model Families by Ecosystem Share", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {output_path}")


def plot_cumulative_family_coverage(family_agg, output_path):
    """Cumulative coverage curve at the family level."""
    fig, ax = plt.subplots(figsize=(10, 6))

    x = family_agg["rank"].values
    y = family_agg["cumulative_share_pct"].values

    max_x = min(len(x), 30)
    ax.plot(x[:max_x], y[:max_x], "o-", color="#4C72B0", markersize=5, linewidth=2)
    ax.fill_between(x[:max_x], y[:max_x], alpha=0.12, color="#4C72B0")

    # Mark key thresholds
    for threshold in [50, 75, 90]:
        idx = np.argmax(y >= threshold)
        if y[idx] >= threshold:
            ax.axhline(threshold, color="gray", linestyle="--", linewidth=0.7, alpha=0.5)
            label = family_agg.iloc[idx]["family"]
            ax.annotate(
                f"Top-{x[idx]} families: {y[idx]:.1f}%\n(incl. {label})",
                xy=(x[idx], y[idx]),
                xytext=(x[idx] + 2, y[idx] - 4),
                fontsize=8, color="#C44E52",
                arrowprops=dict(arrowstyle="->", color="#C44E52", lw=1),
            )

    ax.set_xlabel("Number of Model Families (ranked)", fontsize=12)
    ax.set_ylabel("Cumulative Ecosystem Coverage (%)", fontsize=12)
    ax.set_title("Cumulative Coverage by Model Family", fontsize=14)
    ax.set_ylim(0, 105)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {output_path}")


def plot_family_composition(family_agg, df, output_path, top_n=10):
    """Stacked bar: show top base models within each family."""
    top_families = family_agg.head(top_n)["family"].tolist()
    family_data = df[df["family"].isin(top_families)].copy()

    fig, ax = plt.subplots(figsize=(14, 8))

    # For each family, show top-3 base models + "rest"
    y_positions = list(range(len(top_families)))
    colors = sns.color_palette("tab10", 4)

    for i, family in enumerate(reversed(top_families)):
        members = family_data[family_data["family"] == family].sort_values(
            "n_derived_models", ascending=False
        )
        top_3 = members.head(3)
        rest_count = members.iloc[3:]["n_derived_models"].sum() if len(members) > 3 else 0

        left = 0
        for j, (_, row) in enumerate(top_3.iterrows()):
            name = str(row["base_model"])
            # Shorten name
            if "/" in name:
                name = name.split("/", 1)[1]
            if len(name) > 25:
                name = name[:22] + "..."

            bar = ax.barh(i, row["n_derived_models"], left=left,
                          color=colors[j], edgecolor="white", height=0.7)
            if row["n_derived_models"] > 15:
                ax.text(left + row["n_derived_models"] / 2, i, name,
                        ha="center", va="center", fontsize=6, color="white",
                        fontweight="bold")
            left += row["n_derived_models"]

        if rest_count > 0:
            ax.barh(i, rest_count, left=left, color="#CCCCCC",
                    edgecolor="white", height=0.7)
            ax.text(left + rest_count / 2, i,
                    f"+{len(members) - 3} more",
                    ha="center", va="center", fontsize=6, color="#666")

    ax.set_yticks(y_positions)
    ax.set_yticklabels(list(reversed(top_families)), fontsize=10)
    ax.set_xlabel("Total Descendant SE Models", fontsize=12)
    ax.set_title("Model Family Composition: Top Base Models per Family", fontsize=14)

    legend_labels = ["Top-1 base model", "Top-2", "Top-3", "Other members"]
    legend_handles = [Patch(facecolor=colors[j], label=legend_labels[j]) for j in range(3)]
    legend_handles.append(Patch(facecolor="#CCCCCC", label="Other members"))
    ax.legend(handles=legend_handles, loc="lower right", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {output_path}")


def plot_family_task_heatmap(pivot, output_path):
    """Heatmap: family × SE task."""
    if pivot.empty:
        return

    fig, ax = plt.subplots(figsize=(max(12, len(pivot.columns) * 0.9),
                                     max(8, len(pivot) * 0.35)))
    sns.heatmap(
        pivot,
        cmap="YlOrRd",
        annot=True,
        fmt=".0f",
        linewidths=0.5,
        cbar_kws={"label": "# Base Models"},
        ax=ax,
    )
    ax.set_title("Model Family Presence Across SE Tasks", fontsize=13)
    ax.set_ylabel("SE Task", fontsize=11)
    ax.set_xlabel("Model Family", fontsize=11)
    ax.tick_params(axis="x", labelsize=8, rotation=45)
    ax.tick_params(axis="y", labelsize=7)
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {output_path}")


def plot_treemap_style(family_agg, output_path, top_n=15):
    """Pie/donut chart showing family ecosystem shares."""
    # Use the provided family_agg slice; do NOT add an aggregated 'Other' row
    top = family_agg.head(top_n).copy()

    fig, ax = plt.subplots(figsize=(10, 10))
    colors = sns.color_palette("tab20", len(top))
    wedges, texts, autotexts = ax.pie(
        top["share_pct"],
        labels=top["family"],
        autopct=lambda p: f"{p:.1f}%" if p > 2 else "",
        colors=colors,
        pctdistance=0.82,
        startangle=90,
        wedgeprops=dict(width=0.5, edgecolor="white"),
    )
    for t in texts:
        t.set_fontsize(8)
    for t in autotexts:
        t.set_fontsize(7)
    ax.set_title("SE Model Ecosystem Share by Model Family", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {output_path}")


# ═════════════════════════════════════════════
# LaTeX TABLES
# ═════════════════════════════════════════════

def generate_latex_family_table(family_agg, top_n=15):
    """LaTeX table of top model families."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Top " + str(top_n) + r" model families ranked by ecosystem share. "
        r"\textit{Base Models} is the number of distinct root ancestors; "
        r"\textit{Descendants} is the total derived SE models.}",
        r"\label{tab:model_families}",
        r"\footnotesize",
        r"\begin{tabular}{rlrrrr}",
        r"\toprule",
        r"Rank & Family & Base Models & Descendants & Share (\%) & Cum.\ (\%) \\",
        r"\midrule",
    ]
    for _, row in family_agg.head(top_n).iterrows():
        lines.append(
            f"  {int(row['rank'])} & {row['family']} & "
            f"{int(row['n_base_models'])} & {int(row['total_descendants'])} & "
            f"{row['share_pct']:.1f} & {row['cumulative_share_pct']:.1f} \\\\"
        )
    # Do not add an aggregated 'Other' row; caller should filter 'Other' beforehand
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def generate_latex_family_detail(family_agg, df, top_n_families=10, top_n_members=3):
    """LaTeX table showing top members per family."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Top base models within each model family.}",
        r"\label{tab:family_members}",
        r"\footnotesize",
        r"\begin{tabular}{llrl}",
        r"\toprule",
        r"Family & Base Model & Desc. & Tasks \\",
        r"\midrule",
    ]
    for _, fam_row in family_agg.head(top_n_families).iterrows():
        family = fam_row["family"]
        members = df[df["family"] == family].sort_values("n_derived_models", ascending=False)

        for j, (_, m) in enumerate(members.head(top_n_members).iterrows()):
            fam_label = family if j == 0 else ""
            name = str(m["base_model"])
            if len(name) > 32:
                name = name[:29] + "..."
            lines.append(
                f"  {fam_label} & \\texttt{{{name}}} & "
                f"{int(m['n_derived_models'])} & {int(m['n_tasks'])} \\\\"
            )
        lines.append(r"\addlinespace")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


# ═════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════

def main():
    print("=" * 60)
    print("Model Family Analysis")
    print("=" * 60)

    # ── Load ──
    print(f"\n[1/6] Loading {INPUT_CSV}...")
    if not os.path.exists(INPUT_CSV):
        print(f"  ✗ Not found: {INPUT_CSV}")
        return

    df = pd.read_csv(INPUT_CSV, dtype=str)
    df["n_derived_models"] = pd.to_numeric(df["n_derived_models"], errors="coerce").fillna(0).astype(int)
    df["share_pct"] = pd.to_numeric(df["share_pct"], errors="coerce").fillna(0)
    df["rank"] = pd.to_numeric(df["rank"], errors="coerce").fillna(0).astype(int)
    df["n_tasks"] = pd.to_numeric(df["n_tasks"], errors="coerce").fillna(0).astype(int)
    df["n_activities"] = pd.to_numeric(df["n_activities"], errors="coerce").fillna(0).astype(int)
    print(f"  ✓ {len(df)} base models loaded")

    # ── Classify families ──
    print(f"\n[2/6] Classifying model families...")
    df, family_agg, task_exploded = build_family_table(df)

    # Exclude the auto-classified 'Other' family from tables and plots
    family_agg_no_other = family_agg[family_agg["family"] != "Other"].reset_index(drop=True)

    n_families = len(family_agg)
    n_other = (df["family"] == "Other").sum()
    print(f"  ✓ {n_families} families identified")
    print(f"  ✓ {n_other} base models classified as 'Other'")

    # Show family summary
    print(f"\n  {'Rank':<5} {'Family':<25} {'Bases':>6} {'Desc.':>7} {'Share%':>7} {'Cum%':>7} {'Tasks':>6}")
    print("  " + "─" * 70)
    for _, row in family_agg.head(20).iterrows():
        print(f"  {int(row['rank']):<5} {row['family']:<25} "
              f"{int(row['n_base_models']):>6} {int(row['total_descendants']):>7} "
              f"{row['share_pct']:>7.1f} {row['cumulative_share_pct']:>7.1f} "
              f"{int(row['n_tasks']):>6}")

    # ── Inspect "Other" ──
    print(f"\n[3/6] Inspecting 'Other' category...")
    other_breakdown = analyze_other_category(df)
    if other_breakdown is not None and len(other_breakdown) > 0:
        print(f"  {len(other_breakdown)} orgs in 'Other':")
        print(other_breakdown[["org", "n_models", "total_descendants"]].head(15).to_string(index=False))
        other_breakdown.to_csv(os.path.join(OUTPUT_DIR, "other_category_breakdown.csv"), index=False)
    else:
        print("  No 'Other' models — all classified!")

    # ── Member table ──
    member_df = build_member_table(df)
    member_df.to_csv(os.path.join(OUTPUT_DIR, "base_model_family_members.csv"), index=False)

    # ── Family × Task matrix ──
    print(f"\n[4/6] Building family × task matrix...")
    pivot = build_family_task_matrix(task_exploded, family_agg, top_n_families=15)
    pivot.to_csv(os.path.join(OUTPUT_DIR, "family_task_matrix.csv"))

    # ── Save main tables (exclude 'Other') ──
    family_agg_no_other.to_csv(os.path.join(OUTPUT_DIR, "family_summary.csv"), index=False)

    # Save a clean version without the long base_models and tasks columns
    family_clean = family_agg_no_other.drop(columns=["base_models", "tasks"], errors="ignore")
    family_clean.to_csv(os.path.join(OUTPUT_DIR, "family_summary_clean.csv"), index=False)

    # ── Visualizations ──
    print(f"\n[5/6] Generating visualizations (excluding 'Other')...")
    plot_family_bar(family_agg_no_other, 15, os.path.join(OUTPUT_DIR, "family_ranking_bar.png"))
    plot_cumulative_family_coverage(family_agg_no_other, os.path.join(OUTPUT_DIR, "family_cumulative_coverage.png"))
    plot_family_composition(family_agg_no_other, df, os.path.join(OUTPUT_DIR, "family_composition.png"), top_n=10)
    plot_treemap_style(family_agg_no_other, os.path.join(OUTPUT_DIR, "family_donut.png"))
    if not pivot.empty:
        plot_family_task_heatmap(pivot, os.path.join(OUTPUT_DIR, "family_task_heatmap.png"))

    # ── LaTeX ──
    print(f"\n[6/6] Generating LaTeX tables...")
    with open(os.path.join(OUTPUT_DIR, "table_family_ranking.tex"), "w") as f:
        f.write(generate_latex_family_table(family_agg_no_other))
    with open(os.path.join(OUTPUT_DIR, "table_family_members.tex"), "w") as f:
        f.write(generate_latex_family_detail(family_agg_no_other, df))
    print("  → Saved LaTeX tables")

    # ── Final summary ──
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    top3 = family_agg.head(3)
    print(f"\n  Top-3 families cover {top3['cumulative_share_pct'].iloc[-1]:.1f}% of the ecosystem:")
    for _, r in top3.iterrows():
        print(f"    {r['family']}: {r['share_pct']:.1f}% ({int(r['n_base_models'])} base models, "
              f"{int(r['total_descendants'])} descendants)")

    top5_cum = family_agg.head(5)["cumulative_share_pct"].iloc[-1]
    top10_cum = family_agg.head(10)["cumulative_share_pct"].iloc[-1] if len(family_agg) >= 10 else 100
    print(f"\n  Top-5 families: {top5_cum:.1f}%")
    print(f"  Top-10 families: {top10_cum:.1f}%")
    print(f"  Total families: {n_families} (of which {n_other} base models unclassified)")

    print(f"\nAll outputs in: {OUTPUT_DIR}/")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        print(f"  - {f}")


if __name__ == "__main__":
    main()