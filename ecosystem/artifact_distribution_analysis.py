"""
Artifact Type Distribution Analysis (RQ3-E1)
Connects to Neo4j, pulls per-task artifact counts,
computes Gini / skewness / kurtosis, generates Lorenz curve,
and exports a CSV matching parts.csv structure.
"""

import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy import stats
from neo4j import GraphDatabase

# ── Connection ────────────────────────────────────────────────────────────────
NEO4J_URI      = os.getenv("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.getenv("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "01234567")

OUTPUT_CSV  = "parts_updated.csv"
OUTPUT_PLOT = "lorenz_curve.png"

# ── Cypher queries ─────────────────────────────────────────────────────────────
# Per-task model count
QUERY_MODELS = """
MATCH (t:SETask)<-[:SUITABLE_FOR]-(m:SEModel)
RETURN t.label AS task, count(m) AS model_count
ORDER BY model_count DESC
"""

# Per-task dataset count (linked through models)
QUERY_DATASETS = """
MATCH (t:SETask)<-[:SUITABLE_FOR]-(m:SEModel)-[:TRAINED_ON]->(d:Dataset)
RETURN t.label AS task, count(DISTINCT d) AS dataset_count
"""

# Per-task paper count
QUERY_PAPERS = """
MATCH (t:SETask)<-[:SUITABLE_FOR]-(m:SEModel)-[:CITES]->(p:Paper)
RETURN t.label AS task, count(DISTINCT p) AS paper_count
"""

# Per-task benchmark count
QUERY_BENCHMARKS = """
MATCH (t:SETask)<-[:SUITABLE_FOR]-(m:SEModel)-[:EVALUATED_ON]->(b:Benchmark)
RETURN t.label AS task, count(DISTINCT b) AS benchmark_count
"""

# Per-task collection count
QUERY_COLLECTIONS = """
MATCH (t:SETask)<-[:SUITABLE_FOR]-(m:SEModel)<-[:CONTAINS]-(c:Collection)
RETURN t.label AS task, count(DISTINCT c) AS collection_count
"""

# Per-task space count
QUERY_SPACES = """
MATCH (t:SETask)<-[:SUITABLE_FOR]-(m:SEModel)<-[:USES_MODEL]-(s:Space)
RETURN t.label AS task, count(DISTINCT s) AS space_count
"""

"""
Artifact Type Distribution Analysis (RQ3-E1)
Connects to Neo4j, pulls per-task artifact counts,
computes Gini / skewness / kurtosis, generates Lorenz curve,
and exports a CSV matching parts.csv structure.
"""

# Platform-wide totals (denominators for share %) — counts ALL nodes of each
# type regardless of whether they are connected to an SEModel
QUERY_TOTALS = """
MATCH (t:SETask)<-[:SUITABLE_FOR]-(m:SEModel)
WITH collect(DISTINCT m) AS se_models
UNWIND se_models AS m
OPTIONAL MATCH (m)-[:TRAINED_ON]->(d:Dataset)
OPTIONAL MATCH (m)-[:CITES  ]->(p:Paper)
OPTIONAL MATCH (m)-[:EVALUATED_ON]->(b:Benchmark)
OPTIONAL MATCH (m)<-[:CONTAINS]-(c:Collection)
OPTIONAL MATCH (m)<-[:USES_MODEL]-(s:Space)
RETURN
  count(DISTINCT m) AS total_models,
  count(DISTINCT d) AS total_datasets,
  count(DISTINCT p) AS total_papers,
  count(DISTINCT b) AS total_benchmarks,
  count(DISTINCT c) AS total_collections,
  count(DISTINCT s) AS total_spaces
"""

# Union count across the top-3 tasks — deduplicates shared artifacts so the
# share does not exceed 100%
QUERY_TOP3_UNION = """
MATCH (t:SETask)<-[:SUITABLE_FOR]-(m:SEModel)
WHERE toLower(t.label) IN ['code generation', 'coding', 'code completion']
WITH collect(DISTINCT m) AS se_models
UNWIND se_models AS m
OPTIONAL MATCH (m)-[:TRAINED_ON]->(d:Dataset)
OPTIONAL MATCH (m)-[:CITES  ]->(p:Paper)
OPTIONAL MATCH (m)-[:EVALUATED_ON]->(b:Benchmark)
OPTIONAL MATCH (m)<-[:CONTAINS]-(c:Collection)
OPTIONAL MATCH (m)<-[:USES_MODEL]-(s:Space)
RETURN
  count(DISTINCT m) AS models,
  count(DISTINCT d) AS datasets,
  count(DISTINCT p) AS papers,
  count(DISTINCT b) AS benchmarks,
  count(DISTINCT c) AS collections,
  count(DISTINCT s) AS spaces
"""

# ── Helpers ───────────────────────────────────────────────────────────────────

def run_query(session, query):
    result = session.run(query)
    return {record[0]: record[1] for record in result}


def gini(values):
    arr = np.sort(np.array(values, dtype=float))
    n = len(arr)
    index = np.arange(1, n + 1)
    return (2 * np.sum(index * arr) - (n + 1) * np.sum(arr)) / (n * np.sum(arr))


def lorenz_points(values):
    arr = np.sort(np.array(values, dtype=float))
    cum = np.cumsum(arr)
    cum = np.insert(cum, 0, 0)
    x = np.linspace(0, 1, len(cum))
    y = cum / cum[-1]
    return x, y


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    with driver.session() as session:
        print("Pulling per-task counts from Neo4j...")
        models      = run_query(session, QUERY_MODELS)
        datasets    = run_query(session, QUERY_DATASETS)
        papers      = run_query(session, QUERY_PAPERS)
        benchmarks  = run_query(session, QUERY_BENCHMARKS)
        collections = run_query(session, QUERY_COLLECTIONS)
        spaces      = run_query(session, QUERY_SPACES)

        totals_row        = session.run(QUERY_TOTALS).single()
        total_models      = totals_row["total_models"]
        total_datasets    = totals_row["total_datasets"]
        total_papers      = totals_row["total_papers"]
        total_collections = totals_row["total_collections"]
        total_benchmarks  = totals_row["total_benchmarks"]
        total_spaces      = totals_row["total_spaces"]

        top3_row          = session.run(QUERY_TOP3_UNION).single()

    driver.close()

    # All tasks that have at least one model
    all_tasks = sorted(models.keys())

    # ── CSV export ────────────────────────────────────────────────────────────
    rows = []
    for task in all_tasks:
        m  = models.get(task, 0)
        d  = datasets.get(task, 0)
        p  = papers.get(task, 0)
        b  = benchmarks.get(task, 0)
        c  = collections.get(task, 0)
        s  = spaces.get(task, 0)
        rows.append({
            "seTask":               task,
            "Task models":          m,
            "All models":           total_models,
            "Models share %":       round(100 * m / total_models, 1) if total_models else 0,
            "Task datasets":        d,
            "All datasets":         total_datasets,
            "Datasets share %":     round(100 * d / total_datasets, 1) if total_datasets else 0,
            "Task papers":          p,
            "All papers":           total_papers,
            "Papers share %":       round(100 * p / total_papers, 1) if total_papers else 0,
            "Task benchmarks":      b,
            "All benchmarks":       total_benchmarks,
            "Benchmarks share %":   round(100 * b / total_benchmarks, 1) if total_benchmarks else 0,
            "Task collections":     c,
            "All collections":      total_collections,
            "Collections share %":  round(100 * c / total_collections, 1) if total_collections else 0,
            "Task spaces":          s,
            "All spaces":           total_spaces,
            "Spaces share %":       round(100 * s / total_spaces, 1) if total_spaces else 0,
        })

    rows.sort(key=lambda r: r["Task models"], reverse=True)

    fieldnames = [
        "seTask",
        "Task models", "All models", "Models share %",
        "Task datasets", "All datasets", "Datasets share %",
        "Task papers", "All papers", "Papers share %",
        "Task benchmarks", "All benchmarks", "Benchmarks share %",
        "Task collections", "All collections", "Collections share %",
        "Task spaces", "All spaces", "Spaces share %",
    ]

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"CSV saved → {OUTPUT_CSV}  ({len(rows)} tasks with models)")

    # ── Statistics ────────────────────────────────────────────────────────────
    model_counts = [r["Task models"] for r in rows]
    n_tasks_with_models = len(model_counts)

    g        = gini(model_counts)
    skewness = stats.skew(model_counts)
    kurtosis = stats.kurtosis(model_counts)   # excess kurtosis

    print("\n── Distribution statistics (tasks with ≥1 model) ──")
    print(f"  Tasks with models : {n_tasks_with_models}")
    print(f"  Gini coefficient  : {g:.3f}")
    print(f"  Skewness          : {skewness:.2f}")
    print(f"  Excess kurtosis   : {kurtosis:.2f}")

    # Top-3 concentration (union across tasks — deduplicates shared artifacts)
    print("\n── Top-3 task concentration (code generation / coding / code completion) ──")
    for artifact, top3_val, total in [
        ("models",      top3_row["models"],      total_models),
        ("datasets",    top3_row["datasets"],    total_datasets),
        ("papers",      top3_row["papers"],      total_papers),
        ("benchmarks",  top3_row["benchmarks"],  total_benchmarks),
        ("collections", top3_row["collections"], total_collections),
        ("spaces",      top3_row["spaces"],      total_spaces),
    ]:
        share = 100 * top3_val / total if total else 0
        print(f"  Top-3 {artifact:12s}: {top3_val:6d} / {total:6d}  ({share:.1f}%)")

    # ── Lorenz curve ──────────────────────────────────────────────────────────
    x, y = lorenz_points(model_counts)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(x, y, color="#2c7bb6", linewidth=2, label=f"Lorenz curve (Gini = {g:.3f})")
    ax.plot([0, 1], [0, 1], color="grey", linewidth=1, linestyle="--", label="Perfect equality")
    ax.fill_between(x, y, x, alpha=0.12, color="#2c7bb6")

    ax.set_xlabel("Cumulative share of SE tasks (sorted by model count)", fontsize=10)
    ax.set_ylabel("Cumulative share of models", fontsize=10)
    ax.set_title("Lorenz Curve — Model Concentration Across SE Tasks", fontsize=11)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.legend(fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(OUTPUT_PLOT, dpi=300, bbox_inches="tight")
    print(f"\nLorenz curve saved → {OUTPUT_PLOT}")
    plt.show()


if __name__ == "__main__":
    main()