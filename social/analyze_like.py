"""
Statistical Analysis: Model Likes by Owner Type

Replicates and extends Yang et al.'s hypothesis test:
  1. Binary comparison (Industry vs non-Industry)
  2. Four-category comparison (Individual, Industry, Academic, Non-Profit)
  3. Task-level and activity-level breakdowns
  4. Code-only subset (code generation, code completion, coding)

All tests use α=0.05 with Bonferroni correction for pairwise comparisons.
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import chi2_contingency, kruskal
from neo4j import GraphDatabase
from itertools import combinations
import json
from datetime import datetime

# ── Neo4j Connection (update these) ─────────────────────────────
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "01234567"

ALPHA = 0.05  # Global significance level

# Query fetches likes with task and activity info per model
QUERY = """
MATCH (m:SEModel)-[:SUITABLE_FOR]->(t:SETask)
WHERE m.likes IS NOT NULL
MATCH (m)<-[:PUBLISHED]-(owner)
OPTIONAL MATCH (t)-[:USED_FOR]->(a:SEActivity)
WITH
    coalesce(m.id, m.name, toString(id(m))) AS model_id,
    CASE
        WHEN owner:User THEN 'Individual'
        WHEN owner:Organization AND toLower(trim(coalesce(owner.organization_type, owner.org_type, ''))) = 'company' THEN 'Industry'
        WHEN owner:Organization AND toLower(trim(coalesce(owner.organization_type, owner.org_type, ''))) IN ['university', 'classroom'] THEN 'Academic'
        WHEN owner:Organization AND toLower(trim(coalesce(owner.organization_type, owner.org_type, ''))) IN ['community', 'organization', '', 'non-profit'] THEN 'Non-Profit'
        ELSE 'Other'
    END AS owner_category,
    toFloat(coalesce(m.likes, 0)) AS likes,
    coalesce(owner.name, owner.username, toString(id(owner))) AS owner_name,
    t.label AS task_label,
    coalesce(a.label, 'Unknown') AS activity_label
RETURN model_id, owner_category, likes, owner_name, task_label, activity_label
ORDER BY likes DESC
"""

CODE_TASKS = ['code generation', 'code completion', 'coding']


# ── Helpers ──────────────────────────────────────────────────────

def cliffs_delta(x, y):
    """Compute Cliff's Delta between two arrays.

    Returns (delta, magnitude) where magnitude is one of:
    negligible (<0.147), small (<0.33), medium (<0.474), large (>=0.474).
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return 0.0, "undefined"
    if n1 * n2 < 50_000_000:
        more = np.sum(x[:, None] > y[None, :])
        less = np.sum(x[:, None] < y[None, :])
    else:
        more = sum(np.sum(xi > y) for xi in x)
        less = sum(np.sum(xi < y) for xi in x)
    delta = float((more - less) / (n1 * n2))
    abs_d = abs(delta)
    if abs_d < 0.147:
        mag = "negligible"
    elif abs_d < 0.33:
        mag = "small"
    elif abs_d < 0.474:
        mag = "medium"
    else:
        mag = "large"
    return delta, mag


def descriptive_stats(values):
    """Compute basic summary statistics for an array of numbers.

    Returns dict with count, mean, median, std, min, max, q1, q3.
    """
    v = np.asarray(values, float)
    if len(v) == 0:
        return {k: 0.0 for k in
                ['count', 'mean', 'median', 'std', 'min', 'max', 'q1', 'q3']}
    return {
        'count': int(len(v)),
        'mean': float(np.mean(v)),
        'median': float(np.median(v)),
        'std': float(np.std(v)),
        'min': float(np.min(v)),
        'max': float(np.max(v)),
        'q1': float(np.percentile(v, 25)),
        'q3': float(np.percentile(v, 75)),
    }


# ── Core Statistical Tests ───────────────────────────────────────

def run_kruskal_wallis(group_data, groups):
    """Run Kruskal-Wallis H-test across all groups.

    Returns dict with H statistic, p-value, and whether significant at ALPHA.
    """
    valid = [group_data[g] for g in groups if len(group_data[g]) > 0]
    if len(valid) < 2:
        return {'H': None, 'p_value': None, 'significant': None}
    h_stat, p_val = kruskal(*valid)
    return {'H': float(h_stat), 'p_value': float(p_val),
            'significant': p_val < ALPHA}


def run_pairwise_tests(group_data, groups):
    """Run pairwise Mann-Whitney U tests with Bonferroni correction.

    For each pair of groups, computes U statistic, adjusted p-value,
    and Cliff's Delta effect size. Bonferroni α = 0.05 / number_of_pairs.
    """
    pairs = list(combinations(groups, 2))
    n_pairs = len(pairs)
    bonferroni_alpha = ALPHA / n_pairs if n_pairs > 0 else ALPHA

    results = []
    for a, b in pairs:
        x, y = group_data[a], group_data[b]
        if len(x) == 0 or len(y) == 0:
            continue
        u_stat, p_raw = stats.mannwhitneyu(x, y, alternative='two-sided')
        p_adj = min(p_raw * n_pairs, 1.0)
        delta, mag = cliffs_delta(x, y)
        results.append({
            'pair': f"{a} vs {b}",
            'U': float(u_stat),
            'p_raw': float(p_raw),
            'p_adj': float(p_adj),
            'significant': p_adj < ALPHA,
            'cliffs_delta': float(delta),
            'magnitude': mag,
        })
    return results, bonferroni_alpha


def run_binary_test(group_data, groups):
    """Run Industry vs all others comparison (Yang et al. replication).

    Pools all non-Industry groups and compares against Industry using
    Mann-Whitney U and Cliff's Delta.
    """
    company = group_data.get('Industry', np.array([]))
    non_company = np.concatenate(
        [group_data[g] for g in groups if g != 'Industry']
    ) if len(groups) > 1 else np.array([])

    if len(company) == 0 or len(non_company) == 0:
        return None

    u_stat, p_val = stats.mannwhitneyu(
        company, non_company, alternative='two-sided')
    delta, mag = cliffs_delta(company, non_company)
    mean_c = float(np.mean(company))
    mean_nc = float(np.mean(non_company))
    return {
        'U': float(u_stat),
        'p_value': float(p_val),
        'significant': p_val < ALPHA,
        'cliffs_delta': float(delta),
        'magnitude': mag,
        'direction': 'Industry > Others' if delta > 0 else 'Others > Industry',
        'ratio': mean_c / mean_nc if mean_nc > 0 else float('inf'),
        'n_industry': len(company),
        'n_others': len(non_company),
    }


def run_zero_inflation(group_data, groups):
    """Count how many models have zero likes per group.

    Returns percentage of zero-like models for each group and overall.
    """
    result = {}
    total_all, zero_all = 0, 0
    for g in groups:
        v = group_data[g]
        n = len(v)
        nz = int(np.sum(v == 0))
        total_all += n
        zero_all += nz
        if n > 0:
            result[g] = {
                'total': n, 'zero_count': nz,
                'zero_pct': round(100.0 * nz / n, 1),
                'nonzero_count': n - nz,
                'nonzero_pct': round(100.0 * (n - nz) / n, 1),
            }
    result['_overall'] = {
        'total': total_all, 'zero_count': zero_all,
        'zero_pct': round(100.0 * zero_all / total_all, 1) if total_all > 0 else 0,
    }
    return result


def run_chi_square(df, groups):
    """Chi-square test: is the probability of getting any likes independent of owner type?

    Creates a 2-column contingency table (has_likes vs no_likes) and tests
    independence. Reports Cramér's V as effect size.
    """
    df_f = df[df['owner_category'].isin(groups)].copy()
    df_f['has_likes'] = (df_f['likes'] > 0).astype(int)
    ct = pd.crosstab(df_f['owner_category'], df_f['has_likes'])
    ct.columns = ['no_likes', 'has_likes']
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return None
    chi2, p, dof, _ = chi2_contingency(ct)
    n_obs = ct.values.sum()
    min_dim = min(ct.shape[0], ct.shape[1]) - 1
    cramers_v = np.sqrt(chi2 / (n_obs * min_dim)) if min_dim > 0 else 0.0
    return {
        'chi2': float(chi2), 'p_value': float(p), 'dof': int(dof),
        'significant': p < ALPHA, 'cramers_v': float(cramers_v),
        'pct_with_likes': {
            g: round(100.0 * int(ct.loc[g, 'has_likes']) /
                     (int(ct.loc[g, 'no_likes']) + int(ct.loc[g, 'has_likes'])), 1)
            for g in ct.index
        },
    }


def run_outlier_sensitivity(df, group_data, groups):
    """Re-run pairwise tests after removing the top 1% most-liked models.

    Checks whether results hold when extreme outliers are excluded.
    """
    all_likes = df['likes'].dropna().values
    if len(all_likes) == 0:
        return None
    threshold = float(np.percentile(all_likes, 99))
    df_trim = df[df['likes'] <= threshold]
    trimmed_groups = {}
    for g in groups:
        trimmed_groups[g] = df_trim[df_trim['owner_category'] == g][
            'likes'].dropna().values

    pairwise, bonf = run_pairwise_tests(trimmed_groups, groups)
    binary = run_binary_test(trimmed_groups, groups)
    return {
        'threshold_99pct': threshold,
        'original_count': int(len(df)),
        'trimmed_count': int(len(df_trim)),
        'removed_count': int(len(df) - len(df_trim)),
        'pairwise': pairwise,
        'binary': binary,
    }


# ── Full Analysis Pipeline ───────────────────────────────────────

def analyze_subset(df, label="Overall"):
    """Run the full test suite on a DataFrame subset.

    Performs: descriptive stats, Kruskal-Wallis, pairwise Mann-Whitney U,
    binary Industry vs others, zero-inflation, chi-square, and outlier
    sensitivity. Returns all results as a dict.
    """
    categories = ['Individual', 'Industry', 'Non-Profit', 'Academic']
    df = df[df['owner_category'].isin(categories)].copy()

    if len(df) < 5:
        return None

    groups = [c for c in categories if len(df[df['owner_category'] == c]) > 0]
    group_data = {g: df[df['owner_category'] == g]['likes'].dropna().values
                  for g in groups}

    stats_dict = {g: descriptive_stats(group_data[g]) for g in groups}
    kw = run_kruskal_wallis(group_data, groups)
    pairwise, bonf_alpha = run_pairwise_tests(group_data, groups)
    binary = run_binary_test(group_data, groups)
    zi = run_zero_inflation(group_data, groups)
    chi_sq = run_chi_square(df, groups)
    outlier = run_outlier_sensitivity(df, group_data, groups)

    return {
        'label': label,
        'n_models': len(df),
        'groups': groups,
        'group_stats': stats_dict,
        'kruskal_wallis': kw,
        'bonferroni_alpha': bonf_alpha,
        'pairwise': pairwise,
        'binary_industry_vs_others': binary,
        'zero_inflation': zi,
        'chi_square': chi_sq,
        'outlier_sensitivity': outlier,
    }


# ── Printing ─────────────────────────────────────────────────────

def print_analysis(res):
    """Print a single analysis result block in readable format."""
    if res is None:
        print("  Skipped (not enough data).\n")
        return

    label = res['label']
    print(f"\n{'=' * 70}")
    print(f"  {label}  (N = {res['n_models']})")
    print(f"{'=' * 70}")

    # Descriptive
    print(f"\n  {'Category':<14} {'N':>6} {'Mean':>8} {'Median':>7} "
          f"{'Std':>8} {'Min':>5} {'Max':>7}")
    print(f"  {'-' * 58}")
    for g in res['groups']:
        s = res['group_stats'][g]
        print(f"  {g:<14} {s['count']:>6} {s['mean']:>8.2f} {s['median']:>7.1f} "
              f"{s['std']:>8.2f} {s['min']:>5.0f} {s['max']:>7.0f}")

    # Kruskal-Wallis
    kw = res['kruskal_wallis']
    if kw['H'] is not None:
        print(f"\n  Kruskal-Wallis: H={kw['H']:.3f}, p={kw['p_value']:.6f}, "
              f"significant={kw['significant']}")

    # Pairwise
    pw = res['pairwise']
    if pw:
        print(f"\n  Pairwise (Bonferroni α={res['bonferroni_alpha']:.4f}):")
        print(f"  {'Pair':<30} {'p_adj':>10} {'δ':>8} {'Effect':>12} {'Sig':>5}")
        print(f"  {'-' * 68}")
        for r in pw:
            sig = "*" if r['significant'] else ""
            print(f"  {r['pair']:<30} {r['p_adj']:>10.6f} "
                  f"{r['cliffs_delta']:>+8.4f} {r['magnitude']:>12} {sig:>5}")

    # Binary
    b = res['binary_industry_vs_others']
    if b:
        print(f"\n  Industry vs Others: U={b['U']:.1f}, p={b['p_value']:.2e}, "
              f"δ={b['cliffs_delta']:+.4f} ({b['magnitude']}), "
              f"ratio={b['ratio']:.2f}x, sig={b['significant']}")

    # Zero inflation
    zi = res['zero_inflation']
    ov = zi.get('_overall', {})
    print(f"\n  Zero-inflation: {ov.get('zero_pct', 0)}% overall "
          f"({ov.get('zero_count', 0)}/{ov.get('total', 0)})")

    # Chi-square
    cs = res['chi_square']
    if cs:
        print(f"  Chi-square (has likes): χ²={cs['chi2']:.3f}, p={cs['p_value']:.2e}, "
              f"V={cs['cramers_v']:.4f}, sig={cs['significant']}")

    # Outlier sensitivity
    ot = res['outlier_sensitivity']
    if ot:
        print(f"\n  Outlier sensitivity (removed top 1%, "
              f"threshold={ot['threshold_99pct']:.0f} likes, "
              f"n_removed={ot['removed_count']}):")
        if ot['binary']:
            ob = ot['binary']
            print(f"    Industry vs Others (trimmed): p={ob['p_value']:.2e}, "
                  f"δ={ob['cliffs_delta']:+.4f} ({ob['magnitude']}), "
                  f"sig={ob['significant']}")


def print_latex_tables(res):
    """Print LaTeX tables for descriptive stats and pairwise comparisons."""
    if res is None:
        return
    label_safe = res['label'].replace('_', ' ')

    # Descriptive stats table
    print(f"\n% --- {label_safe}: Descriptive Stats ---")
    print(r"\begin{table}[h]")
    print(r"\centering")
    print(rf"\caption{{Descriptive statistics of model likes — {label_safe}.}}")
    print(r"\begin{tabular}{lrrrrrrr}")
    print(r"\toprule")
    print(r"\textbf{Owner Type} & \textbf{N} & \textbf{Mean} & "
          r"\textbf{Median} & \textbf{Std} & \textbf{Q1} & "
          r"\textbf{Q3} & \textbf{Max} \\")
    print(r"\midrule")
    for g in res['groups']:
        s = res['group_stats'][g]
        print(f"{g} & {s['count']} & {s['mean']:.2f} & {s['median']:.1f} & "
              f"{s['std']:.2f} & {s['q1']:.1f} & {s['q3']:.1f} & "
              f"{int(s['max'])} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")

    # Pairwise table
    if res['pairwise']:
        bonf = res['bonferroni_alpha']
        print(f"\n% --- {label_safe}: Pairwise ---")
        print(r"\begin{table}[h]")
        print(r"\centering")
        print(rf"\caption{{Pairwise Mann-Whitney U tests — {label_safe} "
              rf"(Bonferroni $\alpha={bonf:.4f}$).}}")
        print(r"\begin{tabular}{lrrl}")
        print(r"\toprule")
        print(r"\textbf{Comparison} & \textbf{p (adj.)} & "
              r"\textbf{Cliff's $\delta$} & \textbf{Effect} \\")
        print(r"\midrule")
        for r in res['pairwise']:
            sig = "***" if r['significant'] else ""
            print(f"{r['pair']} & {r['p_adj']:.4f} & "
                  f"{r['cliffs_delta']:+.4f} & {r['magnitude']} {sig} \\\\")
        print(r"\bottomrule")
        print(r"\end{tabular}")
        print(r"\end{table}")


# ── Main ─────────────────────────────────────────────────────────

def main():
    """Connect to Neo4j, fetch data, run all analyses, print results."""

    print("Connecting to Neo4j...")
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    with driver.session() as session:
        records = [r.data() for r in session.run(QUERY)]
    driver.close()

    df = pd.DataFrame(records)
    df['likes'] = pd.to_numeric(df['likes'], errors='coerce')
    print(f"Fetched {len(df)} records.\n")
    print("Category counts:")
    print(df['owner_category'].value_counts().to_string())

    all_results = {}

    # ── 1. Overall analysis (all SE models) ──────────────────────
    print("\n\n" + "#" * 70)
    print("# LEVEL 1: OVERALL (ALL SE MODELS)")
    print("#" * 70)
    res_overall = analyze_subset(df, label="Overall — All SE Models")
    print_analysis(res_overall)
    all_results['overall'] = res_overall

    # ── 2. Code-only subset (Yang et al. replication) ────────────
    print("\n\n" + "#" * 70)
    print("# LEVEL 2: CODE-ONLY TASKS (Yang et al. replication)")
    print("#" * 70)
    df_code = df[df['task_label'].isin(CODE_TASKS)]
    print(f"  Code-only models: {len(df_code)}")
    res_code = analyze_subset(df_code, label="Code-Only Tasks")
    print_analysis(res_code)
    all_results['code_only'] = res_code

    # ── 3. Per SE Task ───────────────────────────────────────────
    print("\n\n" + "#" * 70)
    print("# LEVEL 3: PER SE TASK")
    print("#" * 70)
    all_results['per_task'] = {}
    tasks = sorted(df['task_label'].dropna().unique())
    for task in tasks:
        df_task = df[df['task_label'] == task]
        n_cats = df_task[df_task['owner_category'].isin(
            ['Individual', 'Industry', 'Non-Profit', 'Academic']
        )]['owner_category'].nunique()
        if n_cats < 2 or len(df_task) < 10:
            continue
        res_task = analyze_subset(df_task, label=f"Task: {task}")
        print_analysis(res_task)
        all_results['per_task'][task] = res_task

    # ── 4. Per SE Activity ───────────────────────────────────────
    print("\n\n" + "#" * 70)
    print("# LEVEL 4: PER SE ACTIVITY")
    print("#" * 70)
    all_results['per_activity'] = {}
    activities = sorted(df['activity_label'].dropna().unique())
    for act in activities:
        if act == 'Unknown':
            continue
        df_act = df[df['activity_label'] == act]
        n_cats = df_act[df_act['owner_category'].isin(
            ['Individual', 'Industry', 'Non-Profit', 'Academic']
        )]['owner_category'].nunique()
        if n_cats < 2 or len(df_act) < 10:
            continue
        res_act = analyze_subset(df_act, label=f"Activity: {act}")
        print_analysis(res_act)
        all_results['per_activity'][act] = res_act

    # ── LaTeX tables (overall + code-only) ───────────────────────
    print("\n\n" + "#" * 70)
    print("# LATEX TABLES")
    print("#" * 70)
    print_latex_tables(res_overall)
    print_latex_tables(res_code)

    # ── Save JSON ────────────────────────────────────────────────
    def serializable(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {str(k): serializable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [serializable(x) for x in obj]
        return obj

    out = {'timestamp': datetime.now().isoformat(),
           'alpha': ALPHA, **serializable(all_results)}
    with open('likes_analysis_results.json', 'w') as f:
        json.dump(out, f, indent=2)
    print("\nResults saved to likes_analysis_results.json")


if __name__ == "__main__":
    main()