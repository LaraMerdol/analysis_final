"""
Bus Factor Analysis at SE Task and SE Activity levels.

For each task/activity, computes the minimum number of contributors
whose models account for >50% of all models (greedy heuristic from
Avelino et al. 2016).

Bus factor = 1 means a single contributor publishes >50% of models.
"""

import pandas as pd
import numpy as np
from neo4j import GraphDatabase
from datetime import datetime
import json

# ── Neo4j Connection (update these) ─────────────────────────────
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "01234567"

MIN_MODELS = 5  # minimum models per task/activity to analyze
THRESHOLD = 0.5  # 50% threshold for bus factor

# Query: per-task contributor counts
TASK_QUERY = """
MATCH (owner)-[:PUBLISHED]->(m:SEModel)-[:SUITABLE_FOR]->(t:SETask)
WHERE owner:User OR owner:Organization
WITH t.label AS task,
     coalesce(owner.id, owner.fullname, owner.username, toString(id(owner))) AS contributor,
     count(DISTINCT m) AS model_count
RETURN task, contributor, model_count
ORDER BY task, model_count DESC
"""

# Query: per-activity contributor counts
ACTIVITY_QUERY = """
MATCH (owner)-[:PUBLISHED]->(m:SEModel)-[:SUITABLE_FOR]->(t:SETask)-[:USED_FOR]->(a:SEActivity)
WHERE owner:User OR owner:Organization
WITH a.label AS activity,
     coalesce(owner.id, owner.fullname, owner.username, toString(id(owner))) AS contributor,
     count(DISTINCT m) AS model_count
RETURN activity, contributor, model_count
ORDER BY activity, model_count DESC
"""


def fetch_data(driver, query):
    """Run a Cypher query and return results as a DataFrame."""
    with driver.session() as session:
        records = [r.data() for r in session.run(query)]
    return pd.DataFrame(records)


def compute_bus_factor(df_group):
    """Compute bus factor for one task or activity.

    Takes a DataFrame with columns [contributor, model_count] sorted
    by model_count descending. Returns the minimum number of
    contributors whose combined models exceed 50% of total.
    """
    total = df_group['model_count'].sum()
    if total == 0:
        return None

    cumsum = 0
    for i, row in enumerate(df_group.itertuples(), start=1):
        cumsum += row.model_count
        if cumsum > total * THRESHOLD:
            return {
                'total_models': int(total),
                'total_contributors': len(df_group),
                'bus_factor': i,
                'top_contributor': df_group.iloc[0]['contributor'],
                'top_contributor_models': int(df_group.iloc[0]['model_count']),
                'top_contributor_pct': round(
                    100.0 * df_group.iloc[0]['model_count'] / total, 1),
            }
    return None


def analyze_level(df, group_col, label):
    """Run bus factor analysis for all groups (tasks or activities).

    Groups by group_col, computes bus factor per group, prints results
    and summary statistics.
    """
    print(f"\n{'=' * 70}")
    print(f"  BUS FACTOR ANALYSIS — {label}")
    print(f"{'=' * 70}")

    results = []
    for name, group in df.groupby(group_col):
        group = group.sort_values('model_count', ascending=False).reset_index(drop=True)
        total = group['model_count'].sum()
        if total < MIN_MODELS:
            continue
        bf = compute_bus_factor(group)
        if bf:
            bf['name'] = name
            results.append(bf)

    results.sort(key=lambda x: x['bus_factor'])

    # Print per-group results
    print(f"\n  {'Name':<35} {'BF':>3} {'Models':>7} {'Contributors':>13} "
          f"{'Top Contributor':<25} {'Top %':>6}")
    print(f"  {'-' * 92}")
    for r in results:
        print(f"  {r['name']:<35} {r['bus_factor']:>3} {r['total_models']:>7} "
              f"{r['total_contributors']:>13} {r['top_contributor']:<25} "
              f"{r['top_contributor_pct']:>5.1f}%")

    # Summary statistics
    bf_values = [r['bus_factor'] for r in results]
    n = len(bf_values)
    bf1 = sum(1 for b in bf_values if b == 1)
    bf2 = sum(1 for b in bf_values if b <= 2)

    print(f"\n  Summary ({n} {label.lower()} analyzed):")
    print(f"    Bus factor = 1:  {bf1}/{n} ({100.0 * bf1 / n:.1f}%)")
    print(f"    Bus factor <= 2: {bf2}/{n} ({100.0 * bf2 / n:.1f}%)")
    print(f"    Mean bus factor: {np.mean(bf_values):.2f}")
    print(f"    Median bus factor: {np.median(bf_values):.1f}")
    print(f"    Max bus factor: {max(bf_values)}")

    return results


def print_latex_table(results, label):
    """Print LaTeX table for bus factor results."""
    print(f"\n% --- LaTeX: Bus Factor — {label} ---")
    print(r"\begin{table}[h]")
    print(r"\centering")
    print(rf"\caption{{Bus factor per {label.lower()}.}}")
    print(rf"\label{{tab:bus-factor-{label.lower().replace(' ', '-')}}}")
    print(r"\begin{tabular}{lrrrl}")
    print(r"\toprule")
    print(rf"\textbf{{{label}}} & \textbf{{BF}} & \textbf{{Models}} & "
          r"\textbf{{\# Contrib.}} & \textbf{Top Contributor (\%)} \\")
    print(r"\midrule")
    for r in sorted(results, key=lambda x: x['bus_factor']):
        top = f"{r['top_contributor']} ({r['top_contributor_pct']:.0f}\\%)"
        print(f"{r['name']:<30} & {r['bus_factor']} & {r['total_models']} & "
              f"{r['total_contributors']} & {top} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")


def main():
    """Connect to Neo4j, compute bus factors at task and activity levels."""

    print("Connecting to Neo4j...")
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    # ── Task level ───────────────────────────────────────────────
    print("Fetching task-level data...")
    df_task = fetch_data(driver, TASK_QUERY)
    print(f"  {len(df_task)} contributor-task rows")
    task_results = analyze_level(df_task, 'task', 'SE Task')

    # ── Activity level ───────────────────────────────────────────
    print("\nFetching activity-level data...")
    df_act = fetch_data(driver, ACTIVITY_QUERY)
    print(f"  {len(df_act)} contributor-activity rows")
    activity_results = analyze_level(df_act, 'activity', 'SE Activity')

    # ── LaTeX output ─────────────────────────────────────────────
    print("\n" + "#" * 70)
    print("# LATEX TABLES")
    print("#" * 70)
    print_latex_table(task_results, "SE Task")
    print_latex_table(activity_results, "SE Activity")

    # ── Save JSON ────────────────────────────────────────────────
    output = {
        'timestamp': datetime.now().isoformat(),
        'threshold': THRESHOLD,
        'min_models': MIN_MODELS,
        'task_results': task_results,
        'activity_results': activity_results,
    }
    with open('bus_factor_results.json', 'w') as f:
        json.dump(output, f, indent=2)
    print("\nResults saved to bus_factor_results.json")

    driver.close()


if __name__ == "__main__":
    main()