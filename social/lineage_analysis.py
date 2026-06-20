"""
RQ3: Is there a significant distribution difference in model lineage
length based on the type of owner?

Connects to Neo4j, fetches lineage data, runs statistical tests.
Usage: python rq3_lineage_analysis.py
"""

import pandas as pd
import numpy as np
from scipy import stats
from itertools import combinations
from neo4j import GraphDatabase

# ── Neo4j Connection (update these) ─────────────────────────────
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "01234567"

CYPHER_QUERY = """
MATCH (owner)-[:PUBLISHED]->(m:SEModel)
WHERE owner:User OR owner:Organization
WITH m, owner,
  CASE
    WHEN owner:User THEN 'Individual'
    WHEN owner:Organization AND owner.org_type = 'company' THEN 'Industry'
    WHEN owner:Organization AND owner.org_type IN ['university','classroom'] THEN 'Academic'
    WHEN owner:Organization AND owner.org_type IN ['community','organization','','non-profit','government'] THEN 'Non-Profit'
    ELSE 'Other'
  END AS owner_category,
  CASE
    WHEN owner:User THEN 'User'
    WHEN owner:Organization THEN 'Organization'
  END AS node_type
OPTIONAL MATCH path = (m)-[:IS_FINETUNED_FROM|IS_QUANTIZED_FROM|IS_ADAPTED_OF|IS_MERGED_OF*1..10]->(ancestor:Model)
WITH m, owner_category, node_type,
     coalesce(max(length(path)), 0) AS lineage_depth
RETURN
  coalesce(m.id, m.name, toString(id(m))) AS model_id,
  owner_category,
  node_type,
  lineage_depth
"""


def fetch_data():
    """Fetch lineage data from Neo4j."""
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    with driver.session() as session:
        result = session.run(CYPHER_QUERY)
        records = [record.data() for record in result]
    driver.close()
    df = pd.DataFrame(records)
    print(f"Fetched {len(df)} models from Neo4j.\n")
    return df


# ── Cliff's Delta ────────────────────────────────────────────────
def cliffs_delta(x, y):
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return 0.0, "undefined"
    more = sum(1 for xi in x for yi in y if xi > yi)
    less = sum(1 for xi in x for yi in y if xi < yi)
    delta = (more - less) / (nx * ny)
    abs_d = abs(delta)
    if abs_d < 0.147:
        magnitude = "negligible"
    elif abs_d < 0.33:
        magnitude = "small"
    elif abs_d < 0.474:
        magnitude = "medium"
    else:
        magnitude = "large"
    return delta, magnitude


# ── Main Analysis ────────────────────────────────────────────────
def analyze(df):
    print("=" * 65)
    print("RQ3: Lineage Length Distribution by Owner Type")
    print("=" * 65)

    categories = ["Individual", "Industry", "Non-Profit", "Academic"]
    groups = {}
    for cat in categories:
        vals = df.loc[df["owner_category"] == cat, "lineage_depth"].values
        groups[cat] = vals

    # ── Descriptive Statistics ───────────────────────────────────
    print("\n## Descriptive Statistics\n")
    print(f"{'Category':<14} {'N':>6} {'Mean':>7} {'Median':>7} "
          f"{'Std':>7} {'Min':>5} {'Max':>5}")
    print("-" * 55)
    for cat in categories:
        v = groups[cat]
        if len(v) > 0:
            print(f"{cat:<14} {len(v):>6} {v.mean():>7.3f} "
                  f"{np.median(v):>7.1f} {v.std():>7.3f} "
                  f"{v.min():>5} {v.max():>5}")

    # ── Kruskal-Wallis H-test ────────────────────────────────────
    print("\n## Kruskal-Wallis H-test\n")
    valid_groups = [groups[c] for c in categories if len(groups[c]) > 0]
    valid_names = [c for c in categories if len(groups[c]) > 0]

    h_stat, p_val = stats.kruskal(*valid_groups)
    sig = p_val < 0.05
    print(f"H = {h_stat:.3f}, p = {p_val:.6f}, significant = {sig}")

    if not sig:
        print("\nOmnibus test not significant. No pairwise comparisons needed.")
        return

    # ── Pairwise Mann-Whitney U ──────────────────────────────────
    pairs = list(combinations(valid_names, 2))
    n_pairs = len(pairs)
    alpha_corrected = 0.05 / n_pairs

    print(f"\n## Pairwise Mann-Whitney U "
          f"(Bonferroni α = {alpha_corrected:.4f})\n")
    print(f"{'Pair':<30} {'U':>10} {'p':>10} {'p_adj':>10} "
          f"{'Sig':>5} {'δ':>8} {'Effect':>12}")
    print("-" * 90)

    results = []
    for a, b in pairs:
        u_stat, p_raw = stats.mannwhitneyu(
            groups[a], groups[b], alternative="two-sided"
        )
        p_adj = min(p_raw * n_pairs, 1.0)
        delta, magnitude = cliffs_delta(groups[a], groups[b])
        is_sig = p_adj < 0.05
        label = f"{a} vs {b}"
        print(f"{label:<30} {u_stat:>10.1f} {p_raw:>10.6f} "
              f"{p_adj:>10.6f} {'*' if is_sig else '':>5} "
              f"{delta:>+8.4f} {magnitude:>12}")
        results.append({
            "pair": label, "U": u_stat, "p_raw": p_raw,
            "p_adj": p_adj, "significant": is_sig,
            "cliffs_delta": delta, "magnitude": magnitude
        })

    # ── Summary ──────────────────────────────────────────────────
    print("\n## Summary")
    sig_pairs = [r for r in results if r["significant"]]
    if sig_pairs:
        print(f"\n{len(sig_pairs)} significant pair(s) "
              f"after Bonferroni correction:")
        for r in sig_pairs:
            print(f"  - {r['pair']}: p_adj={r['p_adj']:.6f}, "
                  f"δ={r['cliffs_delta']:+.4f} ({r['magnitude']})")
    else:
        print("\nNo pairwise comparisons significant "
              "after Bonferroni correction.")

    # ── Save raw data ────────────────────────────────────────────
    df.to_csv("rq3_lineage_data.csv", index=False)
    print("\nRaw data saved to rq3_lineage_data.csv")


if __name__ == "__main__":
    df = fetch_data()
    analyze(df)