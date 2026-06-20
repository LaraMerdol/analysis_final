"""
RQA-1: Does the most used dataset for a task also receive the most likes?
Pulls data directly from Neo4j, compares ALL datasets per task (not just top 3).

Requirements: pip install neo4j scipy pandas
"""

import pandas as pd
from scipy import stats
from neo4j import GraphDatabase

# ── Neo4j Connection ──
URI = "bolt://localhost:7687"
USER = "neo4j"
PASSWORD = "01234567"  # <-- change this

# ── Query: For each SE task, get ALL datasets with usage count and likes ──
ALL_DATASETS_PER_TASK_QUERY = """
MATCH (t:SETask)
WITH t, coalesce(t.id, t.name, toString(id(t))) AS taskId
CALL {
    WITH t
    MATCH (m:SEModel)-[:SUITABLE_FOR]->(t)
    MATCH (m)-[:TRAINED_ON]->(d:Dataset)
    WHERE d.likes IS NOT NULL
    WITH coalesce(d.id, d.name, toString(id(d))) AS datasetId,
         toInteger(coalesce(d.likes, 0)) AS datasetLikes,
         count(DISTINCT m) AS usageCount
    RETURN datasetId, datasetLikes, usageCount
    ORDER BY usageCount DESC, datasetLikes DESC
}
RETURN taskId, datasetId, usageCount, datasetLikes
ORDER BY toLower(taskId), usageCount DESC
"""


def fetch_data(driver):
    """Fetch all task-dataset pairs from Neo4j."""
    records = []
    with driver.session() as session:
        result = session.run(ALL_DATASETS_PER_TASK_QUERY)
        for record in result:
            records.append({
                "seTask": record["taskId"],
                "datasetId": record["datasetId"],
                "usageCount": record["usageCount"],
                "likes": record["datasetLikes"],
            })
    return pd.DataFrame(records)


def build_task_summary(raw_df):
    """For each task, identify most used and most liked dataset."""
    rows = []
    for task, group in raw_df.groupby("seTask"):
        if len(group) == 0:
            continue

        # Most used = highest usage count, break ties by likes desc
        most_used = group.sort_values(
            ["usageCount", "likes"], ascending=[False, False]
        ).iloc[0]

        # Most liked = highest likes, break ties by usage count desc
        most_liked = group.sort_values(
            ["likes", "usageCount"], ascending=[False, False]
        ).iloc[0]

        rows.append({
            "seTask": task,
            "totalDatasets": len(group),
            "mostUsedDataset": most_used["datasetId"],
            "mostUsedCount": most_used["usageCount"],
            "mostUsedLikes": most_used["likes"],
            "mostLikedDataset": most_liked["datasetId"],
            "mostLikedLikes": most_liked["likes"],
            "mostLikedUsageCount": most_liked["usageCount"],
        })

    return pd.DataFrame(rows)


def run_analysis(df):
    """Run all statistical tests and print results."""
    df["match"] = df["mostUsedDataset"] == df["mostLikedDataset"]
    n = len(df)
    match_count = df["match"].sum()
    mismatch_count = n - match_count

    # ── Section 1: Basic Counts ──
    print("=" * 60)
    print("SECTION 1: Basic Counts")
    print("=" * 60)
    print(f"Tasks with ≥1 dataset:       {n}")
    print(f"Total unique datasets:       {df['totalDatasets'].sum()}")

    # ── Section 2: Match vs Mismatch ──
    print(f"\n{'=' * 60}")
    print("SECTION 2: Match vs Mismatch (comparing ALL datasets)")
    print("=" * 60)
    print(f"Most used == Most liked:     {match_count}/{n} ({match_count/n*100:.1f}%)")
    print(f"Most used != Most liked:     {mismatch_count}/{n} ({mismatch_count/n*100:.1f}%)")

    # Trivial matches
    matches = df[df["match"]]
    trivial = matches[matches["mostUsedCount"] == 1]
    nontrivial = matches[matches["mostUsedCount"] > 1]
    print(f"\nAmong {match_count} matches:")
    print(f"  Trivial (usage count = 1): {len(trivial)}")
    print(f"  Non-trivial (count > 1):   {len(nontrivial)}")
    if len(nontrivial) > 0:
        print("  Non-trivial matches:")
        for _, r in nontrivial.iterrows():
            print(f"    - {r['seTask']}: {r['mostUsedDataset']} "
                  f"(count={r['mostUsedCount']}, likes={r['mostUsedLikes']})")

    # ── Section 3: Mismatch Details ──
    mismatches = df[~df["match"]].copy()
    mismatches["likes_gap"] = mismatches["mostLikedLikes"] - mismatches["mostUsedLikes"]

    print(f"\n{'=' * 60}")
    print("SECTION 3: Mismatch Details")
    print("=" * 60)
    print(f"Most liked dataset usage count among mismatches:")
    print(f"  Mean:   {mismatches['mostLikedUsageCount'].mean():.1f}")
    print(f"  Median: {mismatches['mostLikedUsageCount'].median():.1f}")
    print(f"  Count == 1 (minimal): {(mismatches['mostLikedUsageCount'] == 1).sum()}/{len(mismatches)}")

    print(f"\nLikes gap (most liked - most used):")
    print(f"  Mean:   {mismatches['likes_gap'].mean():.1f}")
    print(f"  Median: {mismatches['likes_gap'].median():.1f}")

    print(f"\nTop 5 largest mismatches:")
    for _, r in mismatches.nlargest(5, "likes_gap").iterrows():
        print(f"  {r['seTask']}:")
        print(f"    Most used:  {r['mostUsedDataset']} "
              f"(count={r['mostUsedCount']}, likes={r['mostUsedLikes']})")
        print(f"    Most liked: {r['mostLikedDataset']} "
              f"(likes={r['mostLikedLikes']}, used={r['mostLikedUsageCount']})")

    # ── Section 4: Statistical Tests ──
    print(f"\n{'=' * 60}")
    print("SECTION 4: Statistical Tests")
    print("=" * 60)

    # Spearman: usage count vs likes of the most used dataset
    r_s, p_s = stats.spearmanr(df["mostUsedCount"], df["mostUsedLikes"])
    print(f"\nSpearman (usage count vs likes of most used dataset):")
    print(f"  r_s = {r_s:.3f}, p = {p_s:.4f}")

    # Kendall tau
    tau, p_tau = stats.kendalltau(df["mostUsedCount"], df["mostUsedLikes"])
    print(f"\nKendall's tau (usage count vs likes of most used dataset):")
    print(f"  tau = {tau:.3f}, p = {p_tau:.4f}")

    # Wilcoxon signed-rank: likes of most used vs likes of most liked
    # Only run if there are differences
    diffs = df["mostUsedLikes"] - df["mostLikedLikes"]
    if (diffs != 0).sum() > 0:
        w_stat, p_w = stats.wilcoxon(
            df["mostUsedLikes"], df["mostLikedLikes"], alternative="two-sided"
        )
        print(f"\nWilcoxon signed-rank (likes: most used vs most liked):")
        print(f"  W = {w_stat:.1f}, p = {p_w:.6f}")
    else:
        print("\nWilcoxon: all differences are zero, test not applicable.")

    print(f"\nDescriptive stats for likes:")
    print(f"  Most used  — mean: {df['mostUsedLikes'].mean():.1f}, "
          f"median: {df['mostUsedLikes'].median():.1f}")
    print(f"  Most liked — mean: {df['mostLikedLikes'].mean():.1f}, "
          f"median: {df['mostLikedLikes'].median():.1f}")

    # ── Section 5: Full per-task Spearman (all datasets, not just top) ──
    print(f"\n{'=' * 60}")
    print("SECTION 5: Per-task correlation (usage vs likes, all datasets)")
    print("=" * 60)

    return df


def per_task_correlations(raw_df):
    """For tasks with ≥4 datasets, compute Spearman between usage and likes."""
    results = []
    for task, group in raw_df.groupby("seTask"):
        if len(group) < 4:
            continue
        r_s, p_s = stats.spearmanr(group["usageCount"], group["likes"])
        results.append({
            "seTask": task,
            "n_datasets": len(group),
            "spearman_r": r_s,
            "p_value": p_s,
        })

    if not results:
        print("No tasks with ≥4 datasets for per-task correlation.")
        return

    res_df = pd.DataFrame(results)
    print(f"Tasks with ≥4 datasets: {len(res_df)}")
    sig = res_df[res_df["p_value"] < 0.05]
    print(f"Significant correlations (p < 0.05): {len(sig)}/{len(res_df)}")
    print(f"\nMedian Spearman r across tasks: {res_df['spearman_r'].median():.3f}")
    print(f"Mean Spearman r across tasks:   {res_df['spearman_r'].mean():.3f}")

    print(f"\nAll per-task results:")
    for _, r in res_df.sort_values("spearman_r").iterrows():
        flag = "*" if r["p_value"] < 0.05 else " "
        print(f"  {flag} {r['seTask']:30s}  n={r['n_datasets']:3d}  "
              f"r={r['spearman_r']:+.3f}  p={r['p_value']:.4f}")


# ── Main ──
if __name__ == "__main__":
    driver = GraphDatabase.driver(URI, auth=(USER, PASSWORD))

    print("Fetching data from Neo4j...")
    raw_df = fetch_data(driver)
    print(f"Fetched {len(raw_df)} task-dataset pairs.\n")

    driver.close()

    if raw_df.empty:
        print("No data returned. Check your Neo4j connection and schema.")
        exit(1)

    # Build per-task summary (most used vs most liked)
    summary_df = build_task_summary(raw_df)

    # Run main analysis
    run_analysis(summary_df)

    # Per-task correlations using ALL datasets
    per_task_correlations(raw_df)

    # Export raw data for reproducibility
    raw_df.to_csv("rqa1_all_datasets_per_task.csv", index=False)
    summary_df.to_csv("rqa1_task_summary.csv", index=False)
    print(f"\nExported: rqa1_all_datasets_per_task.csv, rqa1_task_summary.csv")