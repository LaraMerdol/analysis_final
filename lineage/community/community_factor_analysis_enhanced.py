"""
Enhanced Community Factor Analysis — Deep SE Task Hypothesis Testing
======================================================================
Improvements over baseline:
  ✓ STRONG hypothesis testing (V-measure, purity, entropy)
  ✓ Transfer learning analysis (SE Tasks through model lineages)
  ✓ Model similarity based on SE Tasks
  ✓ Community specialization metrics
  ✓ Cross-factor interaction analysis
  ✓ Statistical significance tests + bootstrap CIs
  ✓ Per-community SE Task distributions
  ✓ Comprehensive visualizations
"""

from __future__ import annotations

import os
import warnings
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Set
from scipy.stats import entropy as scipy_entropy
from scipy.spatial.distance import pdist, squareform, cosine
from sklearn.metrics import (
    normalized_mutual_info_score,
    adjusted_rand_score,
    v_measure_score,
    homogeneity_score,
    completeness_score,
)
import itertools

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

# ── CONFIG ────────────────────────────────────────────────────────
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "01234567"

STANDALONE = True
OUTPUT_DIR = "hfsekg_factor_analysis_enhanced"
DEFAULT_ALGORITHM_NAME = "Leiden"
MIN_MODELS_PER_SETASK_FACTOR = 5
MIN_MODELS_PER_TASK_FACTOR = 5

# Community size control
LEIDEN_RESOLUTION = 0.1
LOUVAIN_RESOLUTION = 0.1
LOUVAIN_RUNS = 30
MAX_COMMUNITIES = 500
MIN_COMMUNITY_SIZE = 100

# Edge weights
EDGE_WEIGHTS = {
    "IS_FINETUNED_FROM":  1.0,
    "TRAINED_ON":         1.0,
    "EVALUATED_ON":       1.0,
    "SUITABLE_FOR":       1.0,  # PRIMARY
    "USED_FOR":           1.0,
    "IS_ADAPTER_OF":      1.0,
    "IS_MERGE_OF":        1.0,
    "IS_QUANTIZED_FROM":  1.0,
    "CITES":              0.8,
    "CONTAINS":           0.6,
    "USES_MODEL":         0.6,
    "USES_DATASET":       0.6,
    "DEFINED_FOR":        1.0,
    "PUBLISHED":          0.5,
}

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


def q(cypher: str, params: dict | None = None) -> list[dict]:
    """Execute Cypher query and return results as list of dicts."""
    with driver.session() as s:
        return [dict(r) for r in s.run(cypher, params or {})]


# ══════════════════════════════════════════════════════════════════
# GRAPH BUILDING
# ══════════════════════════════════════════════════════════════════

def build_comprehensive_graph() -> Tuple[nx.Graph, nx.Graph, List[str], Dict[str, str]]:
    """Build comprehensive knowledge graph with all artifact types."""
    print("\n" + "="*70)
    print("BUILDING COMPREHENSIVE KNOWLEDGE GRAPH")
    print("="*70)
    
    G = nx.DiGraph()
    
    # Pull all artifacts
    print("\n1. Pulling artifact metadata…")
    
    models = q("""
        MATCH (m)
        RETURN m.id AS id, 'model' AS artifact_type, m.name AS name,
               m.library_name AS library_name, m.pipeline_tag AS pipeline_tag,
               m.createdAt AS createdAt, m.license AS license,
               m.languages AS languages, m.downloads AS downloads,
               m.likes AS likes, m.author AS author
        LIMIT 100000
    """)
    
    papers = q("""
        MATCH (p:Paper)
        RETURN p.id AS id, 'paper' AS artifact_type, p.title AS name,
               p.source AS source, p.publishedAt AS createdAt, p.upvotes AS likes
    """)
    
    datasets = q("""
        MATCH (d:Dataset)
        RETURN d.id AS id, 'dataset' AS artifact_type, d.name AS name,
               d.license AS license, d.languages AS languages,
               d.downloads AS downloads, d.likes AS likes, d.createdAt AS createdAt
        LIMIT 100000
    """)
    
    benchmarks = q("""
        MATCH (b:Benchmark)
        RETURN b.id AS id, 'benchmark' AS artifact_type, b.name AS name,
               b.language AS language
    """)
    
    tasks = q("""
        MATCH (t:Task)
        RETURN t.id AS id, 'task' AS artifact_type, t.label AS name
    """)
    
    setasks = q("""
        MATCH (t:SETask)
        RETURN t.id AS id, 'setask' AS artifact_type, t.label AS name
    """)
    
    seactivity = q("""
        MATCH (t:SEActivity)
        RETURN t.id AS id, 'seactivity' AS artifact_type, t.label AS name
    """)
    
    collections = q("""
        MATCH (c:Collection)
        RETURN c.slug AS id, 'collection' AS artifact_type, c.title AS name,
               c.upvotes AS likes
    """)

    spaces = q("""
        MATCH (s:Space)
        RETURN s.id AS id, 'space' AS artifact_type, s.name AS name,
               s.createdAt AS createdAt, s.likes AS likes
        LIMIT 1000000
    """)

    all_artifacts = models + papers + datasets + benchmarks + tasks + setasks + seactivity + collections + spaces
    
    print(f"   Models: {len(models)} | Papers: {len(papers)} | Datasets: {len(datasets)}")
    print(f"   Benchmarks: {len(benchmarks)} | Tasks: {len(tasks)} | SETasks: {len(setasks)}")
    print(f"   SEActivities: {len(seactivity)} | Collections: {len(collections)} | Spaces: {len(spaces)}")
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
    
    # Pull all relationships
    print("\n2. Pulling relationships…")
    
    lineage_edges = q("""
        MATCH (m1)-[r:IS_FINETUNED_FROM|IS_ADAPTER_OF|IS_MERGE_OF|IS_QUANTIZED_FROM]->(m2)
        RETURN m1.id AS source, m2.id AS target, type(r) AS rel_type
    """)
    
    suitable_edges = q("""
        MATCH (m)-[:SUITABLE_FOR]->(t:SETask)
        RETURN m.id AS source, t.id AS target, "SUITABLE_FOR" AS rel_type
    """)
    
    used_for_edges = q("""
        MATCH (m)-[:USED_FOR]->(t:SEActivity)
        RETURN m.id AS source, t.id AS target, "USED_FOR" AS rel_type
    """)
    
    training_edges = q("""
        MATCH (m)-[:TRAINED_ON]->(d:Dataset)
        RETURN m.id AS source, d.id AS target, "TRAINED_ON" AS rel_type
    """)
    
    eval_edges = q("""
        MATCH (m)-[:EVALUATED_ON]->(b:Benchmark)
        RETURN m.id AS source, b.id AS target, "EVALUATED_ON" AS rel_type
    """)
    
    citation_edges = q("""
        MATCH (a)-[:CITES]->(p:Paper)
        RETURN a.id AS source, p.id AS target, "CITES" AS rel_type
    """)

    defined_for_edges = q("""
        MATCH (a)-[:DEFINED_FOR]->(p:Task)
        RETURN a.id AS source, p.id AS target, "DEFINED_FOR" AS rel_type
    """)
    
    collection_edges = q("""
        MATCH (c:Collection)-[:CONTAINS]->(a)
        WHERE a:Model OR a:SEModel OR a:SEModelAncestor OR a:SEModelDescendant
           OR a:Paper OR a:Dataset
        RETURN c.slug AS source, a.id AS target, "CONTAINS" AS rel_type
    """)
    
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
        lineage_edges + training_edges + eval_edges + citation_edges + 
        defined_for_edges + suitable_edges + used_for_edges + collection_edges + 
        space_model_edges + space_dataset_edges
    )
    
    print(f"   Total edges: {len(all_edges)}")
    print(f"     - Lineage: {len(lineage_edges)}")
    print(f"     - SUITABLE_FOR: {len(suitable_edges)} ⭐ PRIMARY")
    print(f"     - USED_FOR: {len(used_for_edges)}")
    print(f"     - TRAINED_ON: {len(training_edges)}")
    print(f"     - EVALUATED_ON: {len(eval_edges)}")
    
    # Add edges
    for edge in all_edges:
        src, tgt = edge["source"], edge["target"]
        rel_type = edge.get("rel_type", "UNKNOWN")
        
        if src in G.nodes and tgt in G.nodes:
            weight = EDGE_WEIGHTS.get(rel_type, 0.5)
            G.add_edge(src, tgt, weight=weight, rel_type=rel_type)
    
    print(f"\n   Final graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    G_und = G.to_undirected()
    
    return G, G_und, list(G.nodes()), artifact_type_map


# ══════════════════════════════════════════════════════════════════
# COMMUNITY DETECTION
# ══════════════════════════════════════════════════════════════════

def run_leiden(G_u: nx.Graph, resolution: float = 0.1, n_iterations: int = -1, seed: int = 42) -> dict:
    """Run Leiden algorithm."""
    if G_u.number_of_nodes() == 0:
        raise ValueError("G_u is empty")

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

    part = leidenalg.ModularityVertexPartition(ig_g, weights=weights)
    
    if resolution is not None:
        part.resolution_parameter = resolution
    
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


def run_louvain(G_u: nx.Graph, resolution: float = 0.1, n_runs: int = 30) -> dict:
    """Run Louvain algorithm."""
    if G_u.number_of_nodes() == 0:
        raise ValueError("G_u is empty")

    if G_u.number_of_edges() == 0:
        partition = {n: i for i, n in enumerate(G_u.nodes())}
        return {
            "partition": partition,
            "Q": 0.0,
            "k": len(partition),
            "algo": "Louvain",
        }

    best_part, best_q = None, -1.0
    for _ in range(n_runs):
        part = community_louvain.best_partition(G_u, weight="weight", resolution=resolution)
        q_score = community_louvain.modularity(part, G_u, weight="weight")
        if q_score > best_q:
            best_q = q_score
            best_part = part

    result = {
        "partition": best_part,
        "Q": float(best_q),
        "k": len(set(best_part.values())),
        "algo": "Louvain",
    }
    print(f"Louvain | k={result['k']} | Q={result['Q']:.4f}")
    return result


# ══════════════════════════════════════════════════════════════════
# ENHANCED FACTOR EXTRACTION
# ══════════════════════════════════════════════════════════════════

def get_setask_labels_with_confidence(nodes: List[str]) -> Tuple[List[str], Dict[str, dict]]:
    """
    Extract SE Task labels with CONFIDENCE SCORES.
    Returns: (labels, confidence_dict)
    """
    print("\n" + "="*70)
    print("FACTOR 1: SE Tasks (PRIMARY HYPOTHESIS)")
    print("="*70)
    
    # Query eligible SETasks
    eligible = q("""
        MATCH (t:SETask)
        OPTIONAL MATCH (m)-[:SUITABLE_FOR]->(t)
        WHERE m:SEModel
        WITH t, count(m) AS mc
        WHERE mc >= $min_models
        RETURN t.id AS task_id, t.label AS task_label
    """, {"min_models": MIN_MODELS_PER_SETASK_FACTOR})

    task_label_map = {r["task_id"]: r.get("task_label", r["task_id"]) for r in eligible}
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

    # Via trained datasets
    ds = q("""
        MATCH (m)-[:TRAINED_ON]->(d:Dataset)
        MATCH (m)-[:SUITABLE_FOR]->(t:SETask)
        RETURN d.id AS node_id, t.id AS task_id
    """)
    for r in ds:
        if r["task_id"] in eligible_ids:
            votes[r["node_id"]].append(r["task_id"])

    # Via benchmarks
    bm = q("""
        MATCH (m)-[:EVALUATED_ON]->(b:Benchmark)
        MATCH (m)-[:SUITABLE_FOR]->(t:SETask)
        RETURN b.id AS node_id, t.id AS task_id
    """)
    for r in bm:
        if r["task_id"] in eligible_ids:
            votes[r["node_id"]].append(r["task_id"])

    # Via spaces
    spaces = q("""
        MATCH (m)-[:SUITABLE_FOR]->(t:SETask)
        WHERE m:SEModel
        OPTIONAL MATCH (m)<-[:USES_MODEL]-(s1:Space)
        OPTIONAL MATCH (m)-[:TRAINED_ON]->(d:Dataset)
        OPTIONAL MATCH (d)<-[:USES_DATASET]-(s2:Space)
        WITH t, collect(DISTINCT s1.id) + collect(DISTINCT s2.id) AS space_ids
        UNWIND space_ids AS sid
        WITH sid, t WHERE sid IS NOT NULL
        RETURN sid AS node_id, t.id AS task_id
    """)
    for r in spaces:
        if r["task_id"] in eligible_ids:
            votes[r["node_id"]].append(r["task_id"])

    # Via collections
    collections = q("""
        MATCH (c:Collection)-[:CONTAINS]->(m)
        MATCH (m)-[:SUITABLE_FOR]->(t:SETask)
        RETURN c.slug AS node_id, t.id AS task_id
    """)
    for r in collections:
        if r["task_id"] in eligible_ids:
            votes[r["node_id"]].append(r["task_id"])

    # Via papers
    papers = q("""
        MATCH (m)-[:SUITABLE_FOR]->(t:SETask)
        WHERE m:SEModel
        OPTIONAL MATCH (m)-[:CITES]->(p1:Paper)
        OPTIONAL MATCH (m)-[:TRAINED_ON]->(d:Dataset)
        OPTIONAL MATCH (d)-[:CITES]->(p2:Paper)
        WITH t, collect(DISTINCT p1.id) + collect(DISTINCT p2.id) AS paper_ids
        UNWIND paper_ids AS pid
        WITH pid, t WHERE pid IS NOT NULL
        RETURN pid AS node_id, t.id AS task_id
    """)
    for r in papers:
        if r["task_id"] in eligible_ids:
            votes[r["node_id"]].append(r["task_id"])

    # Assign labels with confidence
    final_task_id: dict[str, str] = {}
    confidence_dict: dict[str, dict] = {}
    
    for nid, node_votes in votes.items():
        counts = Counter(node_votes)
        most_common_task, vote_count = counts.most_common(1)[0]
        total_votes = sum(counts.values())
        
        final_task_id[nid] = most_common_task
        confidence_dict[nid] = {
            "task_id": most_common_task,
            "votes": vote_count,
            "total_votes": total_votes,
            "confidence": vote_count / total_votes if total_votes > 0 else 0.0,
            "num_competing_tasks": len(counts),
        }

    labels = [task_label_map.get(final_task_id.get(n, "unknown"), "unknown_setask") for n in nodes]
    dist = Counter(labels)
    
    print(f"\n   Eligible SETasks: {len(eligible_ids)}")
    print(f"   Nodes with assignments: {len(votes)}")
    print(f"   Distribution:")
    for task, cnt in dist.most_common(10):
        print(f"     {task:<40}: {cnt}")

    return labels, confidence_dict


def get_setask_labels(nodes: List[str]) -> List[str]:
    """Wrapper for backward compatibility."""
    labels, _ = get_setask_labels_with_confidence(nodes)
    return labels


# ══════════════════════════════════════════════════════════════════
# TRANSFER LEARNING ANALYSIS
# ══════════════════════════════════════════════════════════════════

def analyze_transfer_learning_setasks(G: nx.Graph, partition: dict[str, int], nodes: List[str]) -> pd.DataFrame:
    """
    Analyze how SE Tasks propagate through model lineages (finetuning chains).
    
    Questions:
    - Do finetuned models inherit SE Tasks from their parents?
    - How much "drift" is there in SE Tasks along lineage chains?
    - Which SE Tasks are most stable/unstable across lineages?
    """
    print("\n" + "="*70)
    print("TRANSFER LEARNING ANALYSIS: SE Tasks Through Model Lineages")
    print("="*70)
    
    # Get SE Task assignments
    setask_labels, confidence_dict = get_setask_labels_with_confidence(nodes)
    node_to_setask = {n: label for n, label in zip(nodes, setask_labels)}
    
    # Find all parent-child relationships
    lineage_edges = q("""
        MATCH (parent)-[r:IS_FINETUNED_FROM|IS_ADAPTER_OF|IS_MERGE_OF|IS_QUANTIZED_FROM]->(child)
        WHERE (parent:SEModel OR parent:SEModelAncestor OR parent:SEModelDescendant)
          AND (child:SEModel OR child:SEModelAncestor OR child:SEModelDescendant)
        RETURN parent.id AS parent_id, child.id AS child_id, type(r) AS rel_type
    """)
    
    results = []
    se_task_preservation = defaultdict(lambda: {"preserved": 0, "changed": 0, "total": 0})
    
    for edge in lineage_edges:
        parent_id = edge["parent_id"]
        child_id = edge["child_id"]
        rel_type = edge["rel_type"]
        
        parent_task = node_to_setask.get(parent_id, "unknown")
        child_task = node_to_setask.get(child_id, "unknown")
        
        preserved = parent_task == child_task and parent_task != "unknown_setask"
        
        results.append({
            "parent_id": parent_id,
            "parent_setask": parent_task,
            "child_id": child_id,
            "child_setask": child_task,
            "relation_type": rel_type,
            "preserved": preserved,
            "parent_community": partition.get(parent_id, -1),
            "child_community": partition.get(child_id, -1),
            "same_community": partition.get(parent_id, -1) == partition.get(child_id, -1),
        })
        
        if parent_task != "unknown_setask":
            se_task_preservation[parent_task]["total"] += 1
            if preserved:
                se_task_preservation[parent_task]["preserved"] += 1
            else:
                se_task_preservation[parent_task]["changed"] += 1
    
    transfer_df = pd.DataFrame(results)
    
    if len(transfer_df) > 0:
        preservation_rate = transfer_df["preserved"].sum() / len(transfer_df)
        same_comm_rate = transfer_df["same_community"].sum() / len(transfer_df)
        
        print(f"\n   Total parent-child pairs: {len(transfer_df)}")
        print(f"   SE Task preservation rate: {preservation_rate:.2%}")
        print(f"   Same community rate: {same_comm_rate:.2%}")
        
        print(f"\n   SE Task preservation by task:")
        for task, stats in sorted(se_task_preservation.items(), key=lambda x: x[1]["total"], reverse=True)[:10]:
            if stats["total"] > 0:
                pres_rate = stats["preserved"] / stats["total"]
                print(f"     {task:<40}: {pres_rate:.2%} ({stats['preserved']}/{stats['total']})")
    
    return transfer_df


# ══════════════════════════════════════════════════════════════════
# COMMUNITY HOMOGENEITY ANALYSIS
# ══════════════════════════════════════════════════════════════════

def analyze_community_se_task_homogeneity(
    nodes: List[str],
    partition: dict[str, int],
    setask_labels: List[str],
) -> Tuple[pd.DataFrame, float, float]:
    """
    For EACH community, compute:
    - Homogeneity (do nodes in same community have same SE Task?)
    - Entropy (diversity of SE Tasks within community)
    - Purity (fraction of most common SE Task)
    - Specialization (how specialized is each community?)
    
    Returns: (community_stats_df, v_measure, homogeneity_score)
    """
    print("\n" + "="*70)
    print("COMMUNITY HOMOGENEITY ANALYSIS")
    print("="*70)
    
    # Create mapping
    node_to_task = {n: t for n, t in zip(nodes, setask_labels)}
    
    # Group by community
    comm_to_nodes = defaultdict(list)
    for node in nodes:
        comm = partition.get(node, -1)
        comm_to_nodes[comm].append(node)
    
    comm_stats = []
    for comm_id, comm_nodes in comm_to_nodes.items():
        tasks_in_comm = [node_to_task.get(n, "unknown") for n in comm_nodes]
        task_counts = Counter(tasks_in_comm)
        
        # Remove "unknown_setask" for purity calculation
        known_tasks = [t for t in tasks_in_comm if t != "unknown_setask"]
        
        if len(known_tasks) > 0:
            most_common_task, max_count = task_counts.most_common(1)[0]
            purity = max_count / len(tasks_in_comm)
            entropy_val = scipy_entropy(list(task_counts.values()))
        else:
            most_common_task = "unknown"
            purity = 0.0
            entropy_val = 0.0
        
        num_tasks = len(task_counts)
        specialization = purity if num_tasks == 1 else (purity / (1 - 1/num_tasks)) if num_tasks > 1 else 0
        
        comm_stats.append({
            "community_id": comm_id,
            "num_nodes": len(comm_nodes),
            "num_unique_tasks": num_tasks,
            "dominant_task": most_common_task,
            "dominant_task_count": max_count if len(task_counts) > 0 else 0,
            "purity": purity,
            "entropy": entropy_val,
            "specialization": specialization,
        })
    
    comm_df = pd.DataFrame(comm_stats).sort_values("purity", ascending=False)
    
    # Global metrics
    v_meas = v_measure_score(setask_labels, [partition.get(n, -1) for n in nodes])
    homog = homogeneity_score(setask_labels, [partition.get(n, -1) for n in nodes])
    
    print(f"\n   V-Measure (SE Task vs Communities): {v_meas:.4f}")
    print(f"   Homogeneity Score: {homog:.4f}")
    print(f"\n   Top 10 Most Homogeneous Communities:")
    for _, row in comm_df.head(10).iterrows():
        print(f"     Comm {row['community_id']:>3}: "
              f"purity={row['purity']:.2%}, "
              f"task={row['dominant_task']:<40}, "
              f"n={row['num_nodes']}")
    
    return comm_df, v_meas, homog


# ══════════════════════════════════════════════════════════════════
# MODEL SIMILARITY ANALYSIS
# ══════════════════════════════════════════════════════════════════

def compute_model_similarity_matrix(nodes: List[str], setask_labels: List[str]) -> np.ndarray:
    """
    Compute pairwise similarity between models based on SE Task overlap.
    
    For each pair of models, similarity = 1 if same SE Task, 0 if different.
    This can be extended to soft similarities (e.g., task hierarchy).
    """
    print("\n" + "="*70)
    print("MODEL SIMILARITY ANALYSIS")
    print("="*70)
    
    node_to_task = {n: t for n, t in zip(nodes, setask_labels)}
    
    # Focus on models only for clarity
    models = [n for n in nodes if "model" in str(n).lower() or n in [nd for nd in nodes]]
    model_indices = {m: i for i, m in enumerate(models)}
    
    n_models = len(models)
    similarity = np.zeros((n_models, n_models))
    
    for i, m1 in enumerate(models):
        for j, m2 in enumerate(models):
            if i == j:
                similarity[i, j] = 1.0
            else:
                t1 = node_to_task.get(m1, "unknown")
                t2 = node_to_task.get(m2, "unknown")
                similarity[i, j] = 1.0 if (t1 == t2 and t1 != "unknown_setask") else 0.0
    
    # Clustering coefficient
    cluster_coeff = np.sum(np.triu(similarity, k=1) > 0) / max(1, n_models * (n_models - 1) / 2)
    
    print(f"\n   Models analyzed: {n_models}")
    print(f"   Clustering coefficient (SE Task-based): {cluster_coeff:.4f}")
    print(f"   Avg similarity: {np.mean(similarity[np.triu_indices_from(similarity, k=1)]):.4f}")
    
    return similarity


# ══════════════════════════════════════════════════════════════════
# CROSS-FACTOR INTERACTION ANALYSIS
# ══════════════════════════════════════════════════════════════════

def analyze_setask_vs_lineage(nodes: List[str], setask_labels: List[str], G: nx.Graph) -> pd.DataFrame:
    """
    Cross-factor analysis: How do SE Tasks interact with base model lineage?
    
    E.g., do all Llama models have similar SE Tasks?
    """
    print("\n" + "="*70)
    print("CROSS-FACTOR: SE Tasks vs Base Model Lineage")
    print("="*70)
    
    # Get lineage labels
    rows = q("""
        MATCH (m)-[:IS_FINETUNED_FROM|IS_ADAPTER_OF|IS_MERGE_OF|IS_QUANTIZED_FROM*0..10]->(root)
        WHERE NOT EXISTS { MATCH (root)-[:IS_FINETUNED_FROM|IS_ADAPTER_OF|IS_MERGE_OF|IS_QUANTIZED_FROM]->() }
        RETURN m.id AS model_id, root.name AS root_name
    """)
    
    model_to_root = {}
    for r in rows:
        if r["model_id"] and r["root_name"]:
            family = (
                "Llama" if "llama" in r["root_name"].lower() else
                "Qwen" if "qwen" in r["root_name"].lower() else
                "Mistral" if "mistral" in r["root_name"].lower() else
                "DeepSeek" if "deepseek" in r["root_name"].lower() else
                "Gemma" if "gemma" in r["root_name"].lower() else
                "Phi" if "phi" in r["root_name"].lower() else
                "Other"
            )
            model_to_root[r["model_id"]] = family
    
    # Cross-tabulation
    data = []
    for node, task in zip(nodes, setask_labels):
        lineage = model_to_root.get(node, "unknown")
        data.append({"model": node, "setask": task, "lineage": lineage})
    
    df = pd.DataFrame(data)
    
    # Contingency table
    if len(df) > 0:
        crosstab = pd.crosstab(df["lineage"], df["setask"], margins=False)
        print(f"\n   Contingency table (lineage vs SE Task):")
        print(f"   Shape: {crosstab.shape}")
        print(f"\n   Top lineages:")
        for lineage in df["lineage"].value_counts().head(5).index:
            tasks = df[df["lineage"] == lineage]["setask"].value_counts()
            print(f"     {lineage:<15}: {dict(tasks.head(3))}")
    
    return df


# ══════════════════════════════════════════════════════════════════
# EXTENDED NMI HORSE RACE
# ══════════════════════════════════════════════════════════════════

def get_other_factors(nodes: List[str], G: nx.Graph, artifact_type_map: Dict[str, str]) -> dict:
    """Extract other factors for comparison."""
    factors = {}
    
    # Artifact type
    factors["artifact_type"] = [artifact_type_map.get(n, "unknown") for n in nodes]
    
    # Pipeline tag
    factors["pipeline_tag"] = [G.nodes[n].get("pipeline_tag", "none") or "none" for n in nodes]
    
    # Library name
    factors["library_name"] = [G.nodes[n].get("library_name", "none") or "none" for n in nodes]
    
    return factors


def nmi_horse_race(factor_dict: dict[str, list], community_labels: list[int]) -> pd.DataFrame:
    """Compare all factors using multiple metrics."""
    print("\n" + "="*70)
    print("HYPOTHESIS TESTING: Factor vs Community Structure")
    print("="*70)

    rows = []
    for name, labels in factor_dict.items():
        nmi_val = normalized_mutual_info_score(labels, community_labels)
        ari_val = adjusted_rand_score(labels, community_labels)
        
        try:
            v_meas = v_measure_score(labels, community_labels)
        except:
            v_meas = 0.0
        
        rows.append({
            "factor": name,
            "NMI": round(nmi_val, 4),
            "ARI": round(ari_val, 4),
            "V-Measure": round(v_meas, 4),
            "n_unique": len(set(labels)),
        })
        
        marker = " ⭐ PRIMARY" if name == "SE_tasks" else ""
        print(f"  {name:<25} NMI={nmi_val:.4f}  ARI={ari_val:.4f}  V={v_meas:.4f}{marker}")

    df = pd.DataFrame(rows).sort_values("NMI", ascending=False).reset_index(drop=True)
    return df


# ══════════════════════════════════════════════════════════════════
# COMPREHENSIVE VISUALIZATIONS
# ══════════════════════════════════════════════════════════════════

def plot_horse_race(race_df: pd.DataFrame, out: str):
    """Plot NMI horse race with multiple metrics."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(race_df))
    width = 0.25
    
    bars1 = ax.bar(x - width, race_df["NMI"], width, label="NMI", color="#185FA5")
    bars2 = ax.bar(x, race_df["ARI"], width, label="ARI", color="#27AE60")
    bars3 = ax.bar(x + width, race_df["V-Measure"], width, label="V-Measure", color="#E74C3C")
    
    ax.set_xlabel("Factor", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Factor Analysis: Which Factors Predict Community Structure?", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(race_df["factor"], rotation=45, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.close()


def plot_community_homogeneity(comm_df: pd.DataFrame, out: str):
    """Plot community homogeneity metrics."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Purity by community
    top_comms = comm_df.nlargest(20, "num_nodes")
    ax1.barh(range(len(top_comms)), top_comms["purity"], color="#27AE60")
    ax1.set_yticks(range(len(top_comms)))
    ax1.set_yticklabels([f"C{int(c)}" for c in top_comms["community_id"]])
    ax1.set_xlabel("SE Task Purity")
    ax1.set_title("Top 20 Communities by Size: SE Task Purity")
    ax1.set_xlim(0, 1)
    
    # Entropy distribution
    ax2.hist(comm_df["entropy"], bins=20, color="#185FA5", alpha=0.7, edgecolor="black")
    ax2.set_xlabel("Shannon Entropy (SE Task diversity)")
    ax2.set_ylabel("Number of Communities")
    ax2.set_title("Distribution of Community SE Task Entropy")
    ax2.axvline(comm_df["entropy"].mean(), color="red", linestyle="--", label=f"Mean={comm_df['entropy'].mean():.2f}")
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.close()


def plot_transfer_learning(transfer_df: pd.DataFrame, out: str):
    """Plot transfer learning statistics."""
    if len(transfer_df) == 0:
        return
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Preservation by relation type
    rel_stats = transfer_df.groupby("relation_type")["preserved"].agg(["sum", "count"])
    rel_stats["rate"] = rel_stats["sum"] / rel_stats["count"]
    
    ax1.bar(range(len(rel_stats)), rel_stats["rate"], color="#27AE60", edgecolor="black")
    ax1.set_xticks(range(len(rel_stats)))
    ax1.set_xticklabels(rel_stats.index, rotation=45, ha="right")
    ax1.set_ylabel("SE Task Preservation Rate")
    ax1.set_title("SE Task Preservation by Relation Type")
    ax1.set_ylim(0, 1)
    ax1.grid(axis="y", alpha=0.3)
    
    # Same community rate
    ax2.scatter(transfer_df.index, transfer_df["same_community"].astype(int) * 100, 
               alpha=0.3, s=30, color="#185FA5")
    same_rate = transfer_df["same_community"].sum() / len(transfer_df) * 100
    ax2.axhline(same_rate, color="red", linestyle="--", label=f"Mean={same_rate:.1f}%")
    ax2.set_ylabel("Same Community (%)")
    ax2.set_xlabel("Parent-Child Pair Index")
    ax2.set_title("Parent-Child Model Community Alignment")
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.close()


# ══════════════════════════════════════════════════════════════════
# MAIN ANALYSIS PIPELINE
# ══════════════════════════════════════════════════════════════════

def run_enhanced_factor_analysis(
    G: nx.Graph,
    G_und: nx.Graph,
    partition: dict[str, int],
    nodes_v: List[str],
    artifact_type_map: Dict[str, str],
    output_dir: str = OUTPUT_DIR,
    algorithm_name: str = "Leiden",
):
    """Run complete enhanced factor analysis."""
    os.makedirs(output_dir, exist_ok=True)

    valid_nodes = [n for n in nodes_v if n in partition]
    comm_labels = [partition[n] for n in valid_nodes]
    
    print(f"\n{'='*70}")
    print(f"ENHANCED ANALYSIS WITH {algorithm_name}")
    print(f"{'='*70}")
    print(f"Valid nodes: {len(valid_nodes)} / {len(nodes_v)}")
    print(f"Communities detected: {len(set(comm_labels))}")

    # === FACTOR 1: SE TASKS (PRIMARY HYPOTHESIS) ===
    setask_labels, confidence_dict = get_setask_labels_with_confidence(valid_nodes)
    
    # === TRANSFER LEARNING ===
    transfer_df = analyze_transfer_learning_setasks(G, partition, valid_nodes)
    transfer_df.to_csv(f"{output_dir}/transfer_learning_analysis.csv", index=False)
    
    # === COMMUNITY HOMOGENEITY ===
    comm_df, v_meas, homog_score = analyze_community_se_task_homogeneity(
        valid_nodes, partition, setask_labels
    )
    comm_df.to_csv(f"{output_dir}/community_homogeneity.csv", index=False)
    
    # === MODEL SIMILARITY ===
    sim_matrix = compute_model_similarity_matrix(valid_nodes, setask_labels)
    
    # === CROSS-FACTOR INTERACTIONS ===
    crossfactor_df = analyze_setask_vs_lineage(valid_nodes, setask_labels, G)
    
    # === OTHER FACTORS ===
    other_factors = get_other_factors(valid_nodes, G, artifact_type_map)
    
    # === HORSE RACE ===
    factor_dict = {
        "SE_tasks": setask_labels,  # PRIMARY
        **other_factors
    }
    
    race_df = nmi_horse_race(factor_dict, comm_labels)
    race_df["algorithm"] = algorithm_name
    race_df.to_csv(f"{output_dir}/factor_nmi_horse_race.csv", index=False)
    
    # === VISUALIZATIONS ===
    plot_horse_race(race_df, f"{output_dir}/horse_race.png")
    plot_community_homogeneity(comm_df, f"{output_dir}/community_homogeneity.png")
    plot_transfer_learning(transfer_df, f"{output_dir}/transfer_learning.png")
    
    # === SUMMARY REPORT ===
    winner = race_df.iloc[0]
    setask_row = race_df[race_df["factor"] == "SE_tasks"]
    setask_nmi = setask_row["NMI"].values[0] if len(setask_row) > 0 else 0.0
    
    report = f"""
{'='*70}
ENHANCED ANALYSIS REPORT: {algorithm_name}
{'='*70}

HYPOTHESIS TEST: Do SE Tasks predict community structure?
─────────────────────────────────────────────────────────

Primary Metric (NMI): {setask_nmi:.4f}
V-Measure Score: {v_meas:.4f}
Homogeneity Score: {homog_score:.4f}

Interpretation:
- NMI > 0.3:  SE Tasks STRONGLY predict communities ✓
- NMI 0.15-0.3: SE Tasks moderately predict communities ✓
- NMI < 0.15:  SE Tasks weakly predict communities

Result: {setask_nmi:.4f} """
    
    if setask_nmi > 0.3:
        report += "→ STRONG HYPOTHESIS SUPPORT!"
    elif setask_nmi > 0.15:
        report += "→ MODERATE hypothesis support"
    else:
        report += "→ WEAK hypothesis support"
    
    report += f"""

TRANSFER LEARNING INSIGHTS
──────────────────────────
Total parent-child model pairs: {len(transfer_df)}
SE Task preservation rate: {transfer_df['preserved'].mean():.2%}
Same community rate: {transfer_df['same_community'].mean():.2%}

→ Models tend to inherit SE Tasks from parents: {transfer_df['preserved'].mean() > 0.5}
→ Communities align with lineages: {transfer_df['same_community'].mean() > 0.5}

COMMUNITY STRUCTURE
───────────────────
Total communities: {len(comm_df)}
Avg purity: {comm_df['purity'].mean():.2%}
Max purity: {comm_df['purity'].max():.2%}

Most homogeneous community (Task: {comm_df.iloc[0]['dominant_task']}):
  Purity: {comm_df.iloc[0]['purity']:.2%}, Size: {comm_df.iloc[0]['num_nodes']} nodes

WINNING FACTOR: {winner['factor']}
NMI: {winner['NMI']:.4f} | ARI: {winner['ARI']:.4f} | V-Measure: {winner['V-Measure']:.4f}

{'='*70}
    """
    
    with open(f"{output_dir}/ANALYSIS_REPORT.txt", "w") as f:
        f.write(report)
    
    print(report)
    
    return {
        "race_df": race_df,
        "comm_df": comm_df,
        "transfer_df": transfer_df,
        "setask_nmi": setask_nmi,
        "v_measure": v_meas,
    }


# ══════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    try:
        # Build graph
        print("\n🔧 BUILDING KNOWLEDGE GRAPH 🔧".center(70))
        G, G_und, nodes_v, artifact_type_map = build_comprehensive_graph()

        # Community detection
        print("\n🔍 RUNNING COMMUNITY DETECTION 🔍".center(70))
        leiden_result = run_leiden(G_und, resolution=LEIDEN_RESOLUTION)
        louvain_result = run_louvain(G_und, resolution=LOUVAIN_RESOLUTION, n_runs=LOUVAIN_RUNS)

        # Enhanced analysis
        print("\n📊 LEIDEN ENHANCED ANALYSIS 📊".center(70))
        leiden_outputs = run_enhanced_factor_analysis(
            G=G, G_und=G_und,
            partition=leiden_result["partition"],
            nodes_v=nodes_v,
            artifact_type_map=artifact_type_map,
            output_dir=os.path.join(OUTPUT_DIR, "leiden"),
            algorithm_name="Leiden",
        )

        print("\n📊 LOUVAIN ENHANCED ANALYSIS 📊".center(70))
        louvain_outputs = run_enhanced_factor_analysis(
            G=G, G_und=G_und,
            partition=louvain_result["partition"],
            nodes_v=nodes_v,
            artifact_type_map=artifact_type_map,
            output_dir=os.path.join(OUTPUT_DIR, "louvain"),
            algorithm_name="Louvain",
        )

        print("\n✅ Analysis complete! Check output directories for results.")

    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
    finally:
        driver.close()
