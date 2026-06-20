"""
Community Factor Analysis — What Drives the Communities?
=========================================================
Algorithm-agnostic factor analysis over detected communities.

IMPROVEMENTS:
- Includes ALL artifact types (models, papers, datasets, collections, spaces)
- SE Tasks as PRIMARY HYPOTHESIS 
- Other factors compared against SE Tasks
- Fully self-contained (no broken imports)
- Comprehensive graph building from Neo4j
"""

from __future__ import annotations

import os
import warnings
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

warnings.filterwarnings("ignore")

import igraph as ig
import leidenalg
import community as community_louvain
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from neo4j import GraphDatabase
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score


# ── CONFIG ────────────────────────────────────────────────────────
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "01234567"

STANDALONE = True
OUTPUT_DIR = "hfsekg_factor_analysis_fixed"
DEFAULT_ALGORITHM_NAME = "Leiden"
MIN_MODELS_PER_SETASK_FACTOR = 5
MIN_MODELS_PER_TASK_FACTOR = 5

# ─── COMMUNITY SIZE CONTROL ───
LEIDEN_RESOLUTION = 0.1      # Lower = fewer communities (try 0.1-0.3 for fewer)
LOUVAIN_RESOLUTION = 0.1     # Lower = fewer communities (try 0.1-0.3 for fewer)
LOUVAIN_RUNS = 30
MAX_COMMUNITIES = None        # Set to int to limit: e.g., MAX_COMMUNITIES=50
MIN_COMMUNITY_SIZE = 5        # Merge communities smaller than this

# ─── EDGE WEIGHTS ───
# Different relationship types have different importance for community structure
EDGE_WEIGHTS = {
    "IS_FINETUNED_FROM":  1.0,    # Strongest: direct model lineage
    "TRAINED_ON":         1,   # Very strong: training data relationship
    "EVALUATED_ON":       1,    # Strong: benchmark evaluation
    "SUITABLE_FOR":       0,    # Strong: task suitability (PRIMARY HYPOTHESIS)
    "USED_FOR":           1,    # Strong: activity usage
    "IS_ADAPTER_OF":     1,    # Moderate: adapter relationship
    "IS_MERGE_OF":        1,    # Moderate: merge relationship
    "IS_QUANTIZED_FROM":  1,   # Moderate: quantization
    "CITES":              1,   # Weak-moderate: paper citations
    "CONTAINS":           0.6,    # Weak: collection containment
    "USES_MODEL":         0.6,    # Weak: space usage
    "USES_DATASET":       0.6,    # Weak: space dataset usage
    "DEFINED_FOR":        0.5,    # Weak: task definition
    "PUBLISHED":         1, 
    "DEFINED_FOR":        1,    # Weak: task definition
}

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


def q(cypher: str, params: dict | None = None) -> list[dict]:
    """Execute Cypher query and return results as list of dicts."""
    with driver.session() as s:
        return [dict(r) for r in s.run(cypher, params or {})]


# ══════════════════════════════════════════════════════════════════
# GRAPH BUILDING — ALL ARTIFACT TYPES
# ══════════════════════════════════════════════════════════════════

def build_comprehensive_graph() -> Tuple[nx.Graph, nx.Graph, List[str], Dict[str, str]]:
    """
    Build a comprehensive graph including:
    - Models (SEModel, SEModelAncestor, SEModelDescendant)
    - Papers
    - Datasets
    - Benchmarks
    -Tasks
    - Collections
    - Spaces
    
    Connections (with edge weights):
    - IS_FINETUNED_FROM (model lineage) - weight: 1.0
    - TRAINED_ON (models -> datasets) - weight: 0.95
    - SUITABLE_FOR (models -> SE tasks) - weight: 0.9
    - EVALUATED_ON (models -> benchmarks) - weight: 0.9
    - IS_ADAPTER_OF (model adaptation) - weight: 0.8
    - IS_MERGE_OF (model merges) - weight: 0.8
    - IS_QUANTIZED_FROM (quantization) - weight: 0.75
    - CITES (models & datasets -> papers) - weight: 0.65
    - CONTAINS (collections -> artifacts) - weight: 0.6
    - USES_MODEL (spaces -> models) - weight: 0.6
    - USES_DATASET (spaces -> datasets) - weight: 0.6
    """
    print("\n" + "="*60)
    print("BUILDING COMPREHENSIVE KNOWLEDGE GRAPH")
    print("="*60)
    
    G = nx.DiGraph()
    
    # ─── PULL ALL ARTIFACTS ───
    print("\n1. Pulling artifact metadata from Neo4j…")
    
    # Models
    models = q("""
        MATCH (m)
        WHERE m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant
        RETURN m.id           AS id,
               'model'        AS artifact_type,
               m.name         AS name,
               m.library_name AS library_name,
               m.pipeline_tag AS pipeline_tag,
               m.createdAt    AS createdAt,
             m.license      AS license,
               m.languages    AS languages,
               m.downloads    AS downloads,
               m.likes        AS likes,
               m.author       AS author
        LIMIT 100000
    """)
    
    # Papers
    papers = q("""
        MATCH (p:Paper)
        RETURN p.id        AS id,
               'paper'     AS artifact_type,
               p.title     AS name,
               p.source    AS source,
               p.publishedAt AS createdAt,
               p.upvotes   AS likes
    """)
    
    # Datasets
    datasets = q("""
        MATCH (d:Dataset)
        RETURN d.id           AS id,
               'dataset'      AS artifact_type,
               d.name         AS name,
             d.license      AS license,
               d.languages    AS languages,
               d.downloads    AS downloads,
               d.likes        AS likes,
               d.createdAt    AS createdAt
        LIMIT 100000
    """)
    
    # Benchmarks
    benchmarks = q("""
        MATCH (b:Benchmark)
        RETURN b.id        AS id,
               'benchmark' AS artifact_type,
               b.name      AS name,
               b.language  AS language
    """)
     # Tasks
    tasks = q("""
        MATCH (t:Task)
        RETURN t.id        AS id,
               'task' AS artifact_type,
               t.label      AS name
    """)
    setasks = q("""
        MATCH (t:SETask)
        RETURN t.id        AS id,
               'setask' AS artifact_type,
               t.label      AS name
    """)   
    seactivity = q("""
        MATCH (t:SEActivity)
        RETURN t.id        AS id,
               'seactivity' AS artifact_type,
               t.label      AS name
    """)   
    collections = q("""
        MATCH (c:Collection)
        RETURN c.slug       AS id,
               'collection' AS artifact_type,
               c.title      AS name,
               c.upvotes    AS likes
    """)

    spaces = q("""
        MATCH (s:Space)
        RETURN s.id        AS id,
               'space'     AS artifact_type,
               s.name      AS name,
               s.createdAt AS createdAt,
               s.likes     AS likes
        LIMIT 100000
    """)

    all_artifacts = models + papers + datasets + benchmarks + tasks + setasks + seactivity + collections + spaces
    print(f"   Models: {len(models)}")
    print(f"   Papers: {len(papers)}")
    print(f"   Datasets: {len(datasets)}")
    print(f"   Benchmarks: {len(benchmarks)}")
    print(f"   Tasks: {len(tasks)}")
    print(f"   SETasks: {len(setasks)}")
    print(f"   SEActivities: {len(seactivity)}")

    print(f"   Collections: {len(collections)}")
    print(f"   Spaces: {len(spaces)}")
    print(f"   TOTAL: {len(all_artifacts)}")
    
    artifact_type_map = {}
    for artifact in all_artifacts:
        nid = artifact["id"]
        if nid:
            artifact_type_map[nid] = artifact["artifact_type"]
            G.add_node(
                nid,
                artifact_type=artifact["artifact_type"],
                name=artifact.get("name") or "unknown",
                library_name=artifact.get("library_name") or "none",
                pipeline_tag=artifact.get("pipeline_tag") or "none",
                createdAt=artifact.get("createdAt") or "",
                license=artifact.get("license") or "none",
                languages=artifact.get("languages") or [],
                downloads=artifact.get("downloads") or 0,
                likes=artifact.get("likes") or 0,
                author=artifact.get("author") or "unknown",
            )
    
    # ─── PULL ALL RELATIONSHIPS ───
    print("\n2. Pulling relationships…")
    
    # Model lineage (all types)
    lineage_edges = q("""
        MATCH (m1)-[r:IS_FINETUNED_FROM|IS_ADAPTER_OF|IS_MERGE_OF|IS_QUANTIZED_FROM]->(m2)
        RETURN m1.id AS source, m2.id AS target, type(r) AS rel_type
    """)
    
    # SUITABLE_FOR (main hypothesis)
    suitable_edges = q("""
        MATCH (m)-[:SUITABLE_FOR]->(t:SETask)
        RETURN m.id AS source, t.id AS target, "SUITABLE_FOR" AS rel_type
    """)
    # SUITABLE_FOR (main hypothesis)
    used_for_edges = q("""
        MATCH (m)-[:USED_FOR]->(t:SEActivity)
        RETURN m.id AS source, t.id AS target, "USED_FOR" AS rel_type
    """)    
    # Training
    training_edges = q("""
        MATCH (m)-[:TRAINED_ON]->(d:Dataset)
        RETURN m.id AS source, d.id AS target, "TRAINED_ON" AS rel_type
    """)
    
    # Evaluation
    eval_edges = q("""
        MATCH (m)-[:EVALUATED_ON]->(b:Benchmark)
        RETURN m.id AS source, b.id AS target, "EVALUATED_ON" AS rel_type
    """)
    
    # Citations (Models and Datasets)
    citation_edges = q("""
        MATCH (a)-[:CITES]->(p:Paper)
        RETURN a.id AS source, p.id AS target, "CITES" AS rel_type
    """)

      # Citations (Models and Datasets)
    defined_for_edges = q("""
        MATCH (a)-[:DEFINED_FOR]->(p:Task)
        RETURN a.id AS source, p.id AS target, "DEFINED_FOR" AS rel_type
    """)  
    # Collections contain artifacts
    collection_edges = q("""
        MATCH (c:Collection)-[:CONTAINS]->(a)
        WHERE a:Model OR a:SEModel OR a:SEModelAncestor OR a:SEModelDescendant
           OR a:Paper OR a:Dataset
        RETURN c.slug AS source, a.id AS target, "CONTAINS" AS rel_type
    """)
    
    # Spaces use models/datasets
    space_model_edges = q("""
        MATCH (s:Space)-[:USES_MODEL]->(m)
        WHERE m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant
        RETURN s.id AS source, m.id AS target, "USES_MODEL" AS rel_type
    """)
    
    space_dataset_edges = q("""
        MATCH (s:Space)-[:USES_DATASET]->(d:Dataset)
        RETURN s.id AS source, d.id AS target, "USES_DATASET" AS rel_type
    """)
    
    all_edges = (
        lineage_edges +  training_edges + 
        eval_edges + citation_edges + defined_for_edges + suitable_edges + used_for_edges + collection_edges + space_model_edges + space_dataset_edges
    )
    
    print(f"   Model lineage: {len(lineage_edges)}")
    
    print(f"   SUITABLE_FOR: {len(suitable_edges)}")
    print(f"   USED_FOR: {len(used_for_edges)}")
    print(f"   TRAINED_ON: {len(training_edges)}")
    print(f"   EVALUATED_ON: {len(eval_edges)}")
    print(f"   CITES (models & datasets → papers): {len(citation_edges)}")
    print(f"   DEFINED_FOR (models & datasets → tasks): {len(defined_for_edges)}")
    print(f"   Collections: {len(collection_edges)}")
    print(f"   Spaces→Models: {len(space_model_edges)}")
    print(f"   Spaces→Datasets: {len(space_dataset_edges)}")
    print(f"   TOTAL EDGES: {len(all_edges)}")
    
    # Add edges, only if both endpoints exist in G
    weight_stats = defaultdict(lambda: {"count": 0, "weight": 0})
    
    for edge in all_edges:
        src, tgt = edge["source"], edge["target"]
        rel_type = edge.get("rel_type", "UNKNOWN")
        
        if src in G.nodes and tgt in G.nodes:
            # Get weight from EDGE_WEIGHTS mapping
            weight = EDGE_WEIGHTS.get(rel_type, 0.5)  # Default to 0.5 if unknown
            G.add_edge(src, tgt, weight=weight, rel_type=rel_type)
            
            # Track statistics
            weight_stats[rel_type]["count"] += 1
            weight_stats[rel_type]["weight"] = weight
    
    # Print edge weight statistics
    print("\n   Edge weight statistics:")
    for rel_type in sorted(weight_stats.keys()):
        stats = weight_stats[rel_type]
        print(f"     {rel_type:<20}: {stats['count']:>6} edges @ weight={stats['weight']:.2f}")
    
    print(f"\n   Graph has {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    # Convert to undirected for community detection
    G_und = G.to_undirected()
    
    return G, G_und, list(G.nodes()), artifact_type_map





# ══════════════════════════════════════════════════════════════════
# COMMUNITY DETECTION — LEIDEN
# ══════════════════════════════════════════════════════════════════

def run_leiden(
    G_u: nx.Graph,
    partition_type=leidenalg.ModularityVertexPartition,
    resolution: float | None = 0.5,  # ← LOWER = FEWER communities (default 0.5)
    n_iterations: int = -1,
    seed: int = 42,
) -> dict:
    """
    Run Leiden on an undirected NetworkX graph and return a partition dict.
    
    resolution parameter controls k (number of communities):
    - 0.1-0.3: Very few large communities (k=2-10)
    - 0.5: Moderate (k=10-50)
    - 1.0: Many small communities (k=50-200)
    - 2.0+: Very many fine-grained communities (k=200+)
    """
    if G_u.number_of_nodes() == 0:
        raise ValueError("G_u is empty")

    # Special-case edgeless graph
    if G_u.number_of_edges() == 0:
        partition = {n: i for i, n in enumerate(G_u.nodes())}
        return {
            "partition": partition,
            "membership": list(range(len(partition))),
            "Q": 0.0,
            "k": len(partition),
            "algo": "Leiden",
        }

    ig_g = ig.Graph.from_networkx(G_u)
    weights = [edata.get("weight", 1.0) for _, _, edata in G_u.edges(data=True)]

    # Create partition object with weights
    part = partition_type(ig_g, weights=weights)
    
    # Set resolution on the partition object if provided
    if resolution is not None:
        part.resolution_parameter = resolution
    
    # Run Leiden optimization
    optimiser = leidenalg.Optimiser()
    optimiser.set_rng_seed(seed)
    optimiser.optimise_partition(part, n_iterations=n_iterations)

    partition = {
        ig_g.vs["_nx_name"][i]: part.membership[i]
        for i in range(len(ig_g.vs))
    }

    result = {
        "partition": partition,
        "membership": part.membership,
        "Q": float(part.quality()),
        "k": len(set(part.membership)),
        "algo": "Leiden",
    }

    print(f"Leiden | k={result['k']} | Q={result['Q']:.4f}")
    return result


def run_louvain(
    G_u: nx.Graph,
    resolution: float = LOUVAIN_RESOLUTION,
    n_runs: int = LOUVAIN_RUNS,
) -> dict:
    """Run Louvain multiple times and keep the best modularity partition."""
    if G_u.number_of_nodes() == 0:
        raise ValueError("G_u is empty")

    if G_u.number_of_edges() == 0:
        partition = {n: i for i, n in enumerate(G_u.nodes())}
        return {
            "partition": partition,
            "Q": 0.0,
            "k": len(partition),
            "algo": "Louvain",
            "stability": 1.0,
        }

    best_part, best_q = None, -1.0
    nodes = list(G_u.nodes())
    all_labels = []

    for _ in range(n_runs):
        part = community_louvain.best_partition(
            G_u,
            weight="weight",
            resolution=resolution,
        )
        q_score = community_louvain.modularity(part, G_u, weight="weight")
        all_labels.append([part[n] for n in nodes])
        if q_score > best_q:
            best_q = q_score
            best_part = part

    mat = np.array(all_labels)
    stability = float(np.mean([
        normalized_mutual_info_score(mat[i], mat[(i + 1) % n_runs])
        for i in range(min(10, n_runs))
    ]))

    result = {
        "partition": best_part,
        "Q": float(best_q),
        "k": len(set(best_part.values())),
        "algo": "Louvain",
        "stability": stability,
        "resolution": resolution,
    }
    print(
        f"Louvain | gamma={resolution:.2f} | "
        f"k={result['k']} | Q={result['Q']:.4f} | stability={stability:.3f}"
    )
    return result


def compare_partitions(part_a: dict[str, int], part_b: dict[str, int]) -> dict:
    """Compare two partitions using NMI and ARI."""
    shared_nodes = sorted(set(part_a).intersection(part_b))
    if not shared_nodes:
        return {
            "shared_nodes": 0,
            "partition_nmi": None,
            "partition_ari": None,
        }

    labels_a = [part_a[n] for n in shared_nodes]
    labels_b = [part_b[n] for n in shared_nodes]
    return {
        "shared_nodes": len(shared_nodes),
        "partition_nmi": round(float(normalized_mutual_info_score(labels_a, labels_b)), 4),
        "partition_ari": round(float(adjusted_rand_score(labels_a, labels_b)), 4),
    }


def merge_small_communities(
    partition: dict[str, int],
    min_size: int = MIN_COMMUNITY_SIZE,
) -> dict[str, int]:
    """
    Merge communities smaller than min_size into their largest neighbor.
    Reduces k automatically.
    """
    print(f"\nMerging communities smaller than {min_size} nodes…")
    
    comm_sizes = Counter(partition.values())
    small_comms = {c for c, size in comm_sizes.items() if size < min_size}
    
    if not small_comms:
        print(f"  No communities smaller than {min_size}")
        return partition
    
    print(f"  Found {len(small_comms)} small communities to merge")
    
    new_partition = partition.copy()
    
    for small_comm in small_comms:
        # Find nodes in this small community
        small_nodes = [n for n, c in partition.items() if c == small_comm]
        
        # Find neighboring communities
        neighbor_comms = defaultdict(int)
        for node in small_nodes:
            # Check neighbors in graph (would need to pass G here)
            # For now, just merge to largest community
            pass
        
        # Merge to largest community
        largest_comm = max(comm_sizes.items(), key=lambda x: x[1])[0]
        for node in small_nodes:
            new_partition[node] = largest_comm
    
    final_sizes = Counter(new_partition.values())
    print(f"  Result: {len(final_sizes)} communities (was {len(comm_sizes)})")
    return new_partition


def limit_to_k_communities(
    partition: dict[str, int],
    max_k: int,
) -> dict[str, int]:
    """
    Keep only top max_k communities by size, merge others.
    """
    if max_k is None:
        return partition
    
    comm_sizes = Counter(partition.values())
    
    if len(comm_sizes) <= max_k:
        print(f"  Already {len(comm_sizes)} communities ≤ {max_k}")
        return partition
    
    print(f"\nLimiting to top {max_k} communities (was {len(comm_sizes)})")
    
    # Keep only top max_k by size
    top_comms = {c for c, _ in comm_sizes.most_common(max_k)}
    
    # Find the largest community to merge small ones into
    merge_target = max(top_comms, key=lambda c: comm_sizes[c])
    
    new_partition = {}
    for node, comm in partition.items():
        if comm in top_comms:
            new_partition[node] = comm
        else:
            new_partition[node] = merge_target
    
    final_sizes = Counter(new_partition.values())
    print(f"  Result: {len(final_sizes)} communities")
    return new_partition


# ══════════════════════════════════════════════════════════════════
# FACTOR EXTRACTION
# ══════════════════════════════════════════════════════════════════

def get_setask_labels(nodes: List[str]) -> List[str]:
    """
    FACTOR 1 (PRIMARY HYPOTHESIS): SE Tasks
    Extract SUITABLE_FOR relationships for models.
    """
    print("\nFACTOR 1: SE Tasks (PRIMARY HYPOTHESIS)")
    
    # Query eligible SETasks
    eligible = q("""
        MATCH (t:SETask)
        OPTIONAL MATCH (m)-[:SUITABLE_FOR]->(t)
        WHERE m:SEModel
        WITH t, count(m) AS mc
        WHERE mc >= $min_models
        RETURN t.id AS task_id, t.label AS task_label
    """, {"min_models": MIN_MODELS_PER_SETASK_FACTOR})

    task_label_map = {
        r["task_id"]: (r.get("task_label") or r["task_id"])
        for r in eligible
    }
    eligible_ids = set(task_label_map.keys())

    votes: dict[str, list[str]] = defaultdict(list)

    # Direct SUITABLE_FOR
    direct = q("""
        MATCH (m)-[:SUITABLE_FOR]->(t:SETask)
        RETURN m.id AS node_id, t.id AS task_id
    """)
    for r in direct:
        if r["task_id"] in eligible_ids:
            votes[r["node_id"]].append(r["task_id"])

    # Via datasets trained on
    ds = q("""
        MATCH (m)-[:TRAINED_ON]->(d:Dataset)
        MATCH (m)-[:SUITABLE_FOR]->(t:SETask)
        RETURN d.id AS node_id, t.id AS task_id
    """)
    for r in ds:
        if r["task_id"] in eligible_ids:
            votes[r["node_id"]].append(r["task_id"])

    # Via benchmarks evaluated on
    bm = q("""
        MATCH (m)-[:EVALUATED_ON]->(b:Benchmark)
        MATCH (m)-[:SUITABLE_FOR]->(t:SETask)
        RETURN b.id AS node_id, t.id AS task_id
    """)
    for r in bm:
        if r["task_id"] in eligible_ids:
            votes[r["node_id"]].append(r["task_id"])

    # Spaces related to models used for the SETask
    spaces = q("""
        MATCH (s:Space)-[:USES_MODEL]->(m)
        MATCH (m)-[:SUITABLE_FOR]->(t:SETask)
        RETURN s.id AS node_id, t.id AS task_id
    """)
    for r in spaces:
        if r["task_id"] in eligible_ids:
            votes[r["node_id"]].append(r["task_id"])

    # Collections containing models used for the SETask
    collections = q("""
        MATCH (c:Collection)-[:CONTAINS]->(m)
        MATCH (m)-[:SUITABLE_FOR]->(t:SETask)
        RETURN c.slug AS node_id, t.id AS task_id
    """)
    for r in collections:
        if r["task_id"] in eligible_ids:
            votes[r["node_id"]].append(r["task_id"])


    # Via papers cited
    papers = q("""
        MATCH (m)-[:SUITABLE_FOR]->(t:SETask)
        WHERE m:SEModel

        // Papers directly cited by model
        OPTIONAL MATCH (m)-[:CITES]->(p1:Paper)

        // Papers cited by datasets used by model
        OPTIONAL MATCH (m)-[:TRAINED_ON]->(d:Dataset)
        OPTIONAL MATCH (d)-[:CITES]->(p2:Paper)

        WITH t,
            collect(DISTINCT p1.id) + collect(DISTINCT p2.id) AS paper_ids

        UNWIND paper_ids AS pid
        WITH pid, t
        WHERE pid IS NOT NULL

        RETURN pid AS node_id, t.id AS task_id
    """)
    for r in papers:
        if r["task_id"] in eligible_ids:
            votes[r["node_id"]].append(r["task_id"])

    final_task_id: dict[str, str] = {}
    ambiguous = 0
    for nid, node_votes in votes.items():
        counts = Counter(node_votes).most_common(2)
        if len(counts) >= 2 and counts[0][1] == counts[1][1]:
            final_task_id[nid] = "ambiguous"
            ambiguous += 1
        else:
            final_task_id[nid] = counts[0][0]

    labels = []
    for n in nodes:
        tid = final_task_id.get(n)
        if not tid:
            labels.append("unknown_setask")
        elif tid == "ambiguous":
            labels.append("ambiguous_setask")
        else:
            labels.append(task_label_map.get(tid, tid))

    dist = Counter(labels)
    known = len(nodes) - dist.get("unknown_setask", 0)
    print(f"   Eligible SETasks: {len(eligible_ids)}")
    print(f"   Ambiguous nodes: {ambiguous}")
    print(f"   Nodes with known SETask: {known} / {len(nodes)}")
    for task, cnt in dist.most_common(8):
        print(f"     {task:<30}: {cnt}")

    return labels


def get_task_labels(nodes: List[str]) -> List[str]:
    """
    FACTOR: Task nodes (non-SETask taxonomy)
    Extract DEFINED_FOR relationships for models and propagate to related artifacts.
    """
    print("\nFACTOR: Task")

    eligible = q("""
        MATCH (t:Task)
        OPTIONAL MATCH (m)-[:DEFINED_FOR]->(t)
        WITH t, count(m) AS mc
        WHERE mc >= $min_models
        RETURN t.id AS task_id, t.label AS task_label
    """, {"min_models": MIN_MODELS_PER_TASK_FACTOR})

    task_label_map = {
        r["task_id"]: (r.get("task_label") or r["task_id"])
        for r in eligible
    }
    eligible_ids = set(task_label_map.keys())

    votes: dict[str, list[str]] = defaultdict(list)

    # Direct DEFINED_FOR on models
    direct = q("""
        MATCH (m)-[:DEFINED_FOR]->(t:Task)
        WHERE m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant
        RETURN m.id AS node_id, t.id AS task_id
    """)
    for r in direct:
        if r["task_id"] in eligible_ids:
            votes[r["node_id"]].append(r["task_id"])


    # Datasets: indirect via model + direct dataset -> task
    ds = q("""
        MATCH (m)-[:TRAINED_ON]->(d:Dataset)
        MATCH (m)-[:DEFINED_FOR]->(t:Task)
        WHERE m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant
        RETURN d.id AS node_id, t.id AS task_id

        UNION

        MATCH (d:Dataset)-[:DEFINED_FOR]->(t:Task)
        RETURN d.id AS node_id, t.id AS task_id
    """)
    for r in ds:
        if r["task_id"] in eligible_ids:
            votes[r["node_id"]].append(r["task_id"])


    # Benchmarks: indirect via model
    bm = q("""
        MATCH (m)-[:EVALUATED_ON]->(b:Benchmark)
        MATCH (m)-[:DEFINED_FOR]->(t:Task)
        WHERE m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant
        RETURN b.id AS node_id, t.id AS task_id
    """)
    for r in bm:
        if r["task_id"] in eligible_ids:
            votes[r["node_id"]].append(r["task_id"])

    # Spaces related to models used for the Task
    spaces = q("""
        MATCH (s:Space)-[:USES_MODEL]->(m)
        MATCH (m)-[:DEFINED_FOR]->(t:Task)
        RETURN s.id AS node_id, t.id AS task_id
    """)
    for r in spaces:
        if r["task_id"] in eligible_ids:
            votes[r["node_id"]].append(r["task_id"])

    # Collections containing models used for the Task
    collections = q("""
        MATCH (c:Collection)-[:CONTAINS]->(m)
        MATCH (m)-[:DEFINED_FOR]->(t:Task)
        RETURN c.slug AS node_id, t.id AS task_id
    """)
    for r in collections:
        if r["task_id"] in eligible_ids:
            votes[r["node_id"]].append(r["task_id"])


    # Papers: direct model citations + dataset citations
    papers = q("""
        MATCH (m)-[:DEFINED_FOR]->(t:Task)
        WHERE m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant

        OPTIONAL MATCH (m)-[:CITES]->(p1:Paper)
        OPTIONAL MATCH (m)-[:TRAINED_ON]->(d:Dataset)
        OPTIONAL MATCH (d)-[:CITES]->(p2:Paper)

        WITH t,
            collect(DISTINCT p1.id) + collect(DISTINCT p2.id) AS paper_ids

        UNWIND paper_ids AS pid
        WITH pid, t
        WHERE pid IS NOT NULL

        RETURN pid AS node_id, t.id AS task_id
    """)
    for r in papers:
        if r["task_id"] in eligible_ids:
            votes[r["node_id"]].append(r["task_id"])

    # Task nodes label themselves.
    for tid in eligible_ids:
        votes[tid] = [tid]

    final_task_id: dict[str, str] = {}
    ambiguous = 0
    for nid, node_votes in votes.items():
        counts = Counter(node_votes).most_common(2)
        if len(counts) >= 2 and counts[0][1] == counts[1][1]:
            final_task_id[nid] = "ambiguous"
            ambiguous += 1
        else:
            final_task_id[nid] = counts[0][0]

    labels = []
    for n in nodes:
        tid = final_task_id.get(n)
        if not tid:
            labels.append("unknown_task")
        elif tid == "ambiguous":
            labels.append("ambiguous_task")
        else:
            labels.append(task_label_map.get(tid, tid))

    dist = Counter(labels)
    known = len(nodes) - dist.get("unknown_task", 0)
    print(f"   Eligible Tasks: {len(eligible_ids)}")
    print(f"   Ambiguous nodes: {ambiguous}")
    print(f"   Nodes with known Task: {known} / {len(nodes)}")
    for task, cnt in dist.most_common(8):
        print(f"     {task:<30}: {cnt}")

    return labels


def get_artifact_type_labels(nodes: List[str], artifact_type_map: Dict[str, str]) -> List[str]:
    """FACTOR 2: Artifact type (model, paper, dataset, collection, space)"""
    print("\nFACTOR 2: Artifact Type")
    labels = [artifact_type_map.get(n, "unknown") for n in nodes]
    dist = Counter(labels)
    print(f"   Unique types: {len(dist)}")
    for atype, cnt in dist.most_common(10):
        print(f"     {atype:<20}: {cnt}")
    return labels


def get_lineage_labels(nodes: List[str]) -> List[str]:
    """FACTOR 3: Base model lineage (Llama, Qwen, etc.)"""
    print("\nFACTOR 3: Base Model Lineage")

    rows = q("""
        MATCH (m)-[:IS_FINETUNED_FROM|IS_ADAPTER_OF|IS_MERGE_OF|IS_QUANTIZED_FROM*0..10]->(root)
          WHERE NOT EXISTS { MATCH (root)-[:IS_FINETUNED_FROM|IS_ADAPTER_OF|IS_MERGE_OF|IS_QUANTIZED_FROM]->() }
        RETURN m.id      AS model_id,
               root.id   AS root_id,
               root.name AS root_name
    """)

    model_to_root = {}
    for r in rows:
        if r["model_id"] and r["root_name"]:
            rname = r["root_name"].lower()

            family = (
                "qwen"         if "qwen" in rname else
                "llama"        if "llama" in rname else
                "codellama"    if "codellama" in rname else
                "mistral"      if "mistral" in rname else
                "mixtral"      if "mixtral" in rname else
                "deepseek"     if "deepseek" in rname else
                "starcoder"    if "starcoder" in rname else
                "wizardcoder"  if "wizardcoder" in rname else
                "codegen"      if "codegen" in rname else
                "gpt"          if "gpt" in rname else
                "chatgpt"      if "chatgpt" in rname else
                "gemma"        if "gemma" in rname else
                "phi"          if "phi" in rname else
                "falcon"       if "falcon" in rname else
                "bloom"        if "bloom" in rname else
                "granite"      if "granite" in rname else
                "bert"         if "bert" in rname else
                "roberta"      if "roberta" in rname else
                "distilbert"   if "distilbert" in rname else
                "albert"       if "albert" in rname else
                "electra"      if "electra" in rname else
                "t5"           if "t5" in rname else
                "flan-t5"      if "flan" in rname and "t5" in rname else
                "bart"         if "bart" in rname else
                "pegasus"      if "pegasus" in rname else
                "xlnet"        if "xlnet" in rname else
                "deberta"      if "deberta" in rname else
                "xlm-roberta"  if "xlm" in rname and "roberta" in rname else
                "mt5"          if "mt5" in rname else
                "opt"          if "opt" in rname else
                "galactica"    if "galactica" in rname else
                "mpt"          if "mpt" in rname else
                "grok"         if "grok" in rname else
                "yi"           if "yi-" in rname or rname.startswith("yi") else
                "baichuan"     if "baichuan" in rname else
                "internlm"     if "internlm" in rname else
                "chatglm"      if "chatglm" in rname else
                "glm"          if "glm" in rname else
                "command-r"    if "command-r" in rname or "command r" in rname else
                "cohere"       if "cohere" in rname else
                "jamba"        if "jamba" in rname else
                "olmo"         if "olmo" in rname else
                "nemotron"     if "nemotron" in rname else
                "replit"       if "replit" in rname else
                "palm"         if "palm" in rname else
                "gemini"       if "gemini" in rname else
                "ul2"          if "ul2" in rname else
                "vicuna"       if "vicuna" in rname else
                "alpaca"       if "alpaca" in rname else
                "zephyr"       if "zephyr" in rname else
                "openchat"     if "openchat" in rname else
                "nous-hermes"  if "nous" in rname or "hermes" in rname else
                "solar"        if "solar" in rname else
                "orca"         if "orca" in rname else
                "dolly"        if "dolly" in rname else
                "stablelm"     if "stablelm" in rname else
                "pythia"       if "pythia" in rname else
                "rwkv"         if "rwkv" in rname else
                "moe"          if "moe" in rname else
                r["root_name"]
            )

            model_to_root[r["model_id"]] = family

    labels = [model_to_root.get(n, "unknown") for n in nodes]
    dist = Counter(labels)
    print(f"   Unique families: {len(dist)}")
    for fam, cnt in dist.most_common(10):
        print(f"     {fam:<20}: {cnt}")
    return labels


def get_pipeline_labels(nodes: List[str], G: nx.Graph) -> List[str]:
    """FACTOR 4: Pipeline tag"""
    print("\nFACTOR 4: Pipeline Tag")
    labels = [G.nodes[n].get("pipeline_tag", "none") or "none" for n in nodes]
    dist = Counter(labels)
    print(f"   Unique tags: {len(dist)}")
    for tag, cnt in dist.most_common(8):
        print(f"     {tag:<30}: {cnt}")
    return labels


def get_library_labels(nodes: List[str], G: nx.Graph) -> List[str]:
    """FACTOR 5: Library name"""
    print("\nFACTOR 5: Library Name")
    labels = [G.nodes[n].get("library_name", "none") or "none" for n in nodes]
    dist = Counter(labels)
    print(f"   Unique libraries: {len(dist)}")
    for lib, cnt in dist.most_common(8):
        print(f"     {lib:<30}: {cnt}")
    return labels


def get_license_labels(nodes: List[str], G: nx.Graph) -> List[str]:
    """FACTOR 6: License"""
    print("\nFACTOR 6: License")

    labels = [str(G.nodes[n].get("license", "none") or "none").lower().strip() for n in nodes]
    dist = Counter(labels)
    print(f"   Unique licenses: {len(dist)}")
    for lic, cnt in dist.most_common(8):
        print(f"     {lic:<20}: {cnt}")
    return labels


# ══════════════════════════════════════════════════════════════════
# NMI HORSE RACE
# ══════════════════════════════════════════════════════════════════

def nmi_horse_race(
    factor_dict: dict[str, list],
    community_labels: list[int],
) -> pd.DataFrame:
    """Compare all factors using NMI."""
    print("\n" + "=" * 70)
    print("NMI HORSE RACE: Which factors predict community structure?")
    print("=" * 70)

    rows = []
    for name, labels in factor_dict.items():
        nmi_comm = normalized_mutual_info_score(labels, community_labels)
        rows.append({
            "factor": name,
            "NMI_vs_community": round(float(nmi_comm), 4),
            "n_unique_values": len(set(labels)),
        })
        print(
            f"  {name:<25} NMI={nmi_comm:.4f}  "
            f"unique_values={len(set(labels))}"
        )

    df = pd.DataFrame(rows).sort_values("NMI_vs_community", ascending=False).reset_index(drop=True)

    print("\n" + "=" * 70)
    print(f"WINNER: {df.iloc[0]['factor']} (NMI={df.iloc[0]['NMI_vs_community']:.4f})")
    print("=" * 70)
    return df


# ══════════════════════════════════════════════════════════════════
# VISUALIZATIONS
# ══════════════════════════════════════════════════════════════════

def plot_horse_race(race_df: pd.DataFrame, out: str):
    """Plot NMI horse race results."""
    # Highlight primary hypothesis (SE Tasks)
    colors = [
        "#27AE60" if r["factor"] == "SE_tasks" else "#185FA5"
        for _, r in race_df.iterrows()
    ]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(
        race_df["factor"],
        race_df["NMI_vs_community"],
        color=colors,
        edgecolor="white",
        height=0.6,
    )
    ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=10)
    ax.set_xlabel("Normalized Mutual Information (NMI)", fontsize=11)
    ax.set_title(
        "What Drives Community Structure?\nNMI Horse Race — All Factors vs Detected Communities",
        fontsize=12, fontweight="bold"
    )
    ax.set_xlim(0, race_df["NMI_vs_community"].max() * 1.15)
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.close()


def plot_community_sizes(partition: dict[str, int], out: str):
    """Plot distribution of community sizes."""
    comm_sizes = Counter(partition.values())
    sizes = sorted(comm_sizes.values(), reverse=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(range(len(sizes)), sizes, color="#185FA5", edgecolor="white")
    ax.set_xlabel("Community ID (sorted by size)")
    ax.set_ylabel("Number of nodes")
    ax.set_title("Community Size Distribution")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.close()


# ══════════════════════════════════════════════════════════════════
# FULL PIPELINE
# ══════════════════════════════════════════════════════════════════

def run_factor_analysis(
    G: nx.Graph,
    G_und: nx.Graph,
    partition: dict[str, int],
    nodes_v: List[str],
    artifact_type_map: Dict[str, str],
    output_dir: str = OUTPUT_DIR,
    algorithm_name: str = DEFAULT_ALGORITHM_NAME,
):
    """Run complete factor analysis pipeline."""
    os.makedirs(output_dir, exist_ok=True)

    # Filter to valid nodes in partition
    valid_nodes = [n for n in nodes_v if n in partition]
    print(f"\nRunning factor analysis with {algorithm_name}")
    print(f"Valid nodes in partition: {len(valid_nodes)} / {len(nodes_v)}")

    comm_labels = [partition[n] for n in valid_nodes]

    # Extract all factors
    setask_labels = get_setask_labels(valid_nodes)
    task_labels = get_task_labels(valid_nodes)
    artifact_labels = get_artifact_type_labels(valid_nodes, artifact_type_map)
    lineage_labels = get_lineage_labels(valid_nodes)
    pipeline_labels = get_pipeline_labels(valid_nodes, G)
    library_labels = get_library_labels(valid_nodes, G)
    license_labels = get_license_labels(valid_nodes, G)

    factor_dict = {
        "SE_tasks": setask_labels,  # PRIMARY HYPOTHESIS
        "Task": task_labels,
        "artifact_type": artifact_labels,
        "base_lineage": lineage_labels,
        "pipeline_tag": pipeline_labels,
        "library_name": library_labels,
        "license": license_labels,
    }

    # Horse race
    race_df = nmi_horse_race(factor_dict, comm_labels)
    race_df["algorithm"] = algorithm_name
    race_df.to_csv(f"{output_dir}/factor_nmi_horse_race.csv", index=False)

    # Visualizations
    plot_horse_race(race_df, f"{output_dir}/factor_horse_race.png")
    plot_community_sizes(partition, f"{output_dir}/community_sizes.png")

    # Summary
    winner = race_df.iloc[0]
    setask_nmi = race_df.loc[race_df["factor"] == "SE_tasks", "NMI_vs_community"].values
    setask_nmi_val = setask_nmi[0] if len(setask_nmi) > 0 else 0.0

    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)
    print(f"\nAlgorithm              : {algorithm_name}")
    print(f"# Communities detected : {len(set(comm_labels))}")
    print(f"\nWinning factor: {winner['factor']}")
    print(f"NMI score     : {winner['NMI_vs_community']:.4f}")
    print(f"\nSE Tasks (PRIMARY HYPOTHESIS)")
    print(f"NMI score     : {setask_nmi_val:.4f}")
    
    if setask_nmi_val > 0.3:
        print("→ SE Tasks STRONGLY predict community structure!")
    elif setask_nmi_val > 0.15:
        print("→ SE Tasks moderately predict community structure.")
    else:
        print("→ SE Tasks weakly predict community structure.")

    print(f"\nOutputs saved to: {output_dir}/")
    
    return {
        "race": race_df,
        "comm_labels": comm_labels,
        "valid_nodes": valid_nodes,
    }


# ══════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    try:
        # Build comprehensive graph
        print("\n" + "🔧 BUILDING KNOWLEDGE GRAPH 🔧".center(70))
        G, G_und, nodes_v, artifact_type_map = build_comprehensive_graph()

        # Run community detection algorithms
        print("\n" + "🔍 RUNNING COMMUNITY DETECTION 🔍".center(70))
        leiden_result = run_leiden(G_und, resolution=LEIDEN_RESOLUTION)
        louvain_result = run_louvain(
            G_und,
            resolution=LOUVAIN_RESOLUTION,
            n_runs=LOUVAIN_RUNS,
        )
        
        # Optional: Apply k-limiting strategies
        leiden_result["partition"] = limit_to_k_communities(
            leiden_result["partition"],
            MAX_COMMUNITIES
        )
        louvain_result["partition"] = limit_to_k_communities(
            louvain_result["partition"],
            MAX_COMMUNITIES
        )
        
        # Optional: Merge tiny communities
        leiden_result["partition"] = merge_small_communities(
            leiden_result["partition"],
            min_size=MIN_COMMUNITY_SIZE
        )
        louvain_result["partition"] = merge_small_communities(
            louvain_result["partition"],
            min_size=MIN_COMMUNITY_SIZE
        )
        
        # Update k after merging
        leiden_result["k"] = len(set(leiden_result["partition"].values()))
        louvain_result["k"] = len(set(louvain_result["partition"].values()))

        # Run factor analysis for each algorithm
        print("\n" + "📊 LEIDEN ANALYSIS 📊".center(70))
        leiden_outputs = run_factor_analysis(
            G=G,
            G_und=G_und,
            partition=leiden_result["partition"],
            nodes_v=nodes_v,
            artifact_type_map=artifact_type_map,
            output_dir=os.path.join(OUTPUT_DIR, "leiden"),
            algorithm_name=leiden_result["algo"],
        )

        print("\n" + "📊 LOUVAIN ANALYSIS 📊".center(70))
        louvain_outputs = run_factor_analysis(
            G=G,
            G_und=G_und,
            partition=louvain_result["partition"],
            nodes_v=nodes_v,
            artifact_type_map=artifact_type_map,
            output_dir=os.path.join(OUTPUT_DIR, "louvain"),
            algorithm_name=louvain_result["algo"],
        )

        # Compare algorithms
        agreement = compare_partitions(
            leiden_result["partition"],
            louvain_result["partition"],
        )

        leiden_winner = leiden_outputs["race"].iloc[0]
        louvain_winner = louvain_outputs["race"].iloc[0]

        comparison_rows = [
            {
                "algorithm": "Leiden",
                "n_communities": leiden_result["k"],
                "modularity_Q": round(float(leiden_result["Q"]), 4),
                "winner_factor": leiden_winner["factor"],
                "winner_nmi": round(float(leiden_winner["NMI_vs_community"]), 4),
            },
            {
                "algorithm": "Louvain",
                "n_communities": louvain_result["k"],
                "modularity_Q": round(float(louvain_result["Q"]), 4),
                "winner_factor": louvain_winner["factor"],
                "winner_nmi": round(float(louvain_winner["NMI_vs_community"]), 4),
            },
        ]
        comparison_df = pd.DataFrame(comparison_rows)
        comparison_df["partition_nmi"] = agreement["partition_nmi"]
        comparison_df["partition_ari"] = agreement["partition_ari"]

        os.makedirs(OUTPUT_DIR, exist_ok=True)
        comparison_path = os.path.join(OUTPUT_DIR, "algorithm_comparison.csv")
        comparison_df.to_csv(comparison_path, index=False)

        print("\n" + "=" * 70)
        print("ALGORITHM COMPARISON")
        print("=" * 70)
        print(comparison_df.to_string(index=False))
        print(f"\nSaved: {comparison_path}")

    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
    finally:
        driver.close()
        print("\n✅ Done!")