"""
SEModel-only Community Analysis

Clusters ONLY (:SEModel) nodes.

Other model types such as SEModelAncestor / SEModelDescendant are NOT clustered.
They can still be used indirectly as signals, e.g. two SEModels sharing the same
finetune base, adapter base, merge base, or quantized base.

Runs a single experiment:
    1. without_task_edges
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

from neo4j import GraphDatabase
from scipy.stats import entropy as scipy_entropy
from sklearn.metrics import (
    normalized_mutual_info_score,
    adjusted_rand_score,
    v_measure_score,
    homogeneity_score,
    completeness_score,
)


# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "01234567"

OUTPUT_DIR = "hfsekg_semodel_only_clustering"

MIN_MODELS_PER_SETASK = 5
MIN_MODELS_PER_TASK = 5

MAX_MODELS_PER_SHARED_CONTEXT = 500

LEIDEN_RESOLUTION = 0.1
LOUVAIN_RESOLUTION = 0.1
LOUVAIN_RUNS = 30

EDGE_WEIGHTS = {
    "IS_FINETUNED_FROM": 1.0,
    "IS_ADAPTER_OF": 0.95,
    "IS_MERGE_OF": 0.9,
    "IS_QUANTIZED_FROM": 0.85,

    "SHARES_FINETUNE_BASE": 0.85,
    "SHARES_ADAPTER_BASE": 0.80,
    "SHARES_MERGE_BASE": 0.75,
    "SHARES_QUANTIZED_BASE": 0.75,

    "SUITABLE_FOR_SAME_SETASK": 0.95,
    "DEFINED_FOR_SAME_TASK": 0.75,

    "TRAINED_ON_SAME": 0.7,
    "EVALUATED_ON_SAME": 0.7,
    "CITES_SAME_PAPER": 0.5,
    "USED_IN_SAME_SPACE": 0.5,
    "IN_SAME_COLLECTION": 0.5,
}


driver = GraphDatabase.driver(
    NEO4J_URI,
    auth=(NEO4J_USER, NEO4J_PASSWORD),
)


def q(cypher: str, params: dict | None = None) -> list[dict]:
    with driver.session() as s:
        return [dict(r) for r in s.run(cypher, params or {})]


# ─────────────────────────────────────────────
# GRAPH BUILDING
# ─────────────────────────────────────────────

def add_shared_context_edges(
    all_edges_data: list,
    rel_type: str,
    weight: float,
    cypher: str,
    count_name: str,
    params: dict | None = None,
) -> None:
    rows = q(cypher, params or {})

    print(f"     {rel_type:<30}: {len(rows):>8} pairs")

    for e in rows:
        if not e.get("source") or not e.get("target"):
            continue

        all_edges_data.append({
            "source": e["source"],
            "target": e["target"],
            "rel_type": rel_type,
            "weight": weight,
            "evidence": f"{count_name}:{e.get('count', 1)}",
        })


def build_semodel_graph(
    include_setask_edges: bool = True,
    include_task_edges: bool = True,
) -> Tuple[nx.DiGraph, nx.Graph, List[str], pd.DataFrame]:

    print("\n" + "=" * 80)
    print("BUILDING GRAPH WITH ONLY :SEModel NODES")
    print("=" * 80)

    G = nx.DiGraph()

    semodels = q("""
        MATCH (m:SEModel)
        RETURN m.id AS id,
               m.name AS name,
               m.license AS license,
               m.region AS region,
               m.downloads AS downloads,
               m.likes AS likes,
               m.author AS author
        LIMIT 100000
    """)

    for model in semodels:
        mid = model.get("id")
        if not mid:
            continue

        G.add_node(
            mid,
            name=model.get("name") or "unknown",
            license=model.get("license") or "none",
            region=model.get("region") or "unknown",
            downloads=model.get("downloads") or 0,
            likes=model.get("likes") or 0,
            author=model.get("author") or "unknown",
        )

    model_ids = set(G.nodes())

    print(f"SEModel nodes: {len(model_ids)}")

    all_edges_data = []

    print("\nPulling edge evidence...")

    # Direct SEModel-to-SEModel relationships only.
    direct = q("""
        MATCH (m1:SEModel)-[r:IS_FINETUNED_FROM|IS_ADAPTER_OF|IS_MERGE_OF|IS_QUANTIZED_FROM]->(m2:SEModel)
        RETURN m1.id AS source,
               m2.id AS target,
               type(r) AS rel_type
    """)

    print(f"     {'DIRECT_MODEL_REL':<30}: {len(direct):>8} pairs")

    for e in direct:
        all_edges_data.append({
            "source": e["source"],
            "target": e["target"],
            "rel_type": e["rel_type"],
            "weight": EDGE_WEIGHTS.get(e["rel_type"], 0.5),
            "evidence": "direct",
        })

    # Shared finetune base.
    # base can be any model-like node, but clustered nodes are only m:SEModel.
    add_shared_context_edges(
        all_edges_data,
        "SHARES_FINETUNE_BASE",
        EDGE_WEIGHTS["SHARES_FINETUNE_BASE"],
        """
        MATCH (base)<-[:IS_FINETUNED_FROM]-(m:SEModel)
        WITH base, collect(DISTINCT m.id) AS model_ids
        WHERE size(model_ids) >= 2 AND size(model_ids) <= $max_models
        UNWIND range(0, size(model_ids) - 2) AS i
        UNWIND range(i + 1, size(model_ids) - 1) AS j
        RETURN model_ids[i] AS source,
               model_ids[j] AS target,
               count(*) AS count
        """,
        "shared_finetune_base",
        {"max_models": MAX_MODELS_PER_SHARED_CONTEXT},
    )

    add_shared_context_edges(
        all_edges_data,
        "SHARES_ADAPTER_BASE",
        EDGE_WEIGHTS["SHARES_ADAPTER_BASE"],
        """
        MATCH (base)<-[:IS_ADAPTER_OF]-(m:SEModel)
        WITH base, collect(DISTINCT m.id) AS model_ids
        WHERE size(model_ids) >= 2 AND size(model_ids) <= $max_models
        UNWIND range(0, size(model_ids) - 2) AS i
        UNWIND range(i + 1, size(model_ids) - 1) AS j
        RETURN model_ids[i] AS source,
               model_ids[j] AS target,
               count(*) AS count
        """,
        "shared_adapter_base",
        {"max_models": MAX_MODELS_PER_SHARED_CONTEXT},
    )

    add_shared_context_edges(
        all_edges_data,
        "SHARES_MERGE_BASE",
        EDGE_WEIGHTS["SHARES_MERGE_BASE"],
        """
        MATCH (base)<-[:IS_MERGE_OF]-(m:SEModel)
        WITH base, collect(DISTINCT m.id) AS model_ids
        WHERE size(model_ids) >= 2 AND size(model_ids) <= $max_models
        UNWIND range(0, size(model_ids) - 2) AS i
        UNWIND range(i + 1, size(model_ids) - 1) AS j
        RETURN model_ids[i] AS source,
               model_ids[j] AS target,
               count(*) AS count
        """,
        "shared_merge_base",
        {"max_models": MAX_MODELS_PER_SHARED_CONTEXT},
    )

    add_shared_context_edges(
        all_edges_data,
        "SHARES_QUANTIZED_BASE",
        EDGE_WEIGHTS["SHARES_QUANTIZED_BASE"],
        """
        MATCH (base)<-[:IS_QUANTIZED_FROM]-(m:SEModel)
        WITH base, collect(DISTINCT m.id) AS model_ids
        WHERE size(model_ids) >= 2 AND size(model_ids) <= $max_models
        UNWIND range(0, size(model_ids) - 2) AS i
        UNWIND range(i + 1, size(model_ids) - 1) AS j
        RETURN model_ids[i] AS source,
               model_ids[j] AS target,
               count(*) AS count
        """,
        "shared_quantized_base",
        {"max_models": MAX_MODELS_PER_SHARED_CONTEXT},
    )

    if include_setask_edges:
        add_shared_context_edges(
            all_edges_data,
            "SUITABLE_FOR_SAME_SETASK",
            EDGE_WEIGHTS["SUITABLE_FOR_SAME_SETASK"],
            """
            MATCH (t:SETask)<-[:SUITABLE_FOR]-(m:SEModel)
            WITH t, collect(DISTINCT m.id) AS model_ids
            WHERE size(model_ids) >= 2 AND size(model_ids) <= $max_models
            UNWIND range(0, size(model_ids) - 2) AS i
            UNWIND range(i + 1, size(model_ids) - 1) AS j
            RETURN model_ids[i] AS source,
                   model_ids[j] AS target,
                   count(*) AS count
            """,
            "shared_setasks",
            {"max_models": MAX_MODELS_PER_SHARED_CONTEXT},
        )

    if include_task_edges:
        add_shared_context_edges(
            all_edges_data,
            "DEFINED_FOR_SAME_TASK",
            EDGE_WEIGHTS["DEFINED_FOR_SAME_TASK"],
            """
            MATCH (t:Task)<-[:DEFINED_FOR]-(m:SEModel)
            WITH t, collect(DISTINCT m.id) AS model_ids
            WHERE size(model_ids) >= 2 AND size(model_ids) <= $max_models
            UNWIND range(0, size(model_ids) - 2) AS i
            UNWIND range(i + 1, size(model_ids) - 1) AS j
            RETURN model_ids[i] AS source,
                   model_ids[j] AS target,
                   count(*) AS count
            """,
            "shared_tasks",
            {"max_models": MAX_MODELS_PER_SHARED_CONTEXT},
        )

    add_shared_context_edges(
        all_edges_data,
        "TRAINED_ON_SAME",
        EDGE_WEIGHTS["TRAINED_ON_SAME"],
        """
        MATCH (d:Dataset)<-[:TRAINED_ON]-(m:SEModel)
        WITH d, collect(DISTINCT m.id) AS model_ids
        WHERE size(model_ids) >= 2 AND size(model_ids) <= $max_models
        UNWIND range(0, size(model_ids) - 2) AS i
        UNWIND range(i + 1, size(model_ids) - 1) AS j
        RETURN model_ids[i] AS source,
               model_ids[j] AS target,
               count(*) AS count
        """,
        "shared_datasets",
        {"max_models": MAX_MODELS_PER_SHARED_CONTEXT},
    )

    add_shared_context_edges(
        all_edges_data,
        "EVALUATED_ON_SAME",
        EDGE_WEIGHTS["EVALUATED_ON_SAME"],
        """
        MATCH (b:Benchmark)<-[:EVALUATED_ON]-(m:SEModel)
        WITH b, collect(DISTINCT m.id) AS model_ids
        WHERE size(model_ids) >= 2 AND size(model_ids) <= $max_models
        UNWIND range(0, size(model_ids) - 2) AS i
        UNWIND range(i + 1, size(model_ids) - 1) AS j
        RETURN model_ids[i] AS source,
               model_ids[j] AS target,
               count(*) AS count
        """,
        "shared_benchmarks",
        {"max_models": MAX_MODELS_PER_SHARED_CONTEXT},
    )

    add_shared_context_edges(
        all_edges_data,
        "CITES_SAME_PAPER",
        EDGE_WEIGHTS["CITES_SAME_PAPER"],
        """
        MATCH (p:Paper)<-[:CITES]-(m:SEModel)
        WITH p, collect(DISTINCT m.id) AS model_ids
        WHERE size(model_ids) >= 2 AND size(model_ids) <= $max_models
        UNWIND range(0, size(model_ids) - 2) AS i
        UNWIND range(i + 1, size(model_ids) - 1) AS j
        RETURN model_ids[i] AS source,
               model_ids[j] AS target,
               count(*) AS count
        """,
        "shared_papers",
        {"max_models": MAX_MODELS_PER_SHARED_CONTEXT},
    )

    add_shared_context_edges(
        all_edges_data,
        "IN_SAME_COLLECTION",
        EDGE_WEIGHTS["IN_SAME_COLLECTION"],
        """
        MATCH (c:Collection)-[:CONTAINS]->(m:SEModel)
        WITH c, collect(DISTINCT m.id) AS model_ids
        WHERE size(model_ids) >= 2 AND size(model_ids) <= $max_models
        UNWIND range(0, size(model_ids) - 2) AS i
        UNWIND range(i + 1, size(model_ids) - 1) AS j
        RETURN model_ids[i] AS source,
               model_ids[j] AS target,
               count(*) AS count
        """,
        "shared_collections",
        {"max_models": MAX_MODELS_PER_SHARED_CONTEXT},
    )

    add_shared_context_edges(
        all_edges_data,
        "USED_IN_SAME_SPACE",
        EDGE_WEIGHTS["USED_IN_SAME_SPACE"],
        """
        MATCH (s:Space)-[:USES_MODEL]->(m:SEModel)
        WITH s, collect(DISTINCT m.id) AS model_ids
        WHERE size(model_ids) >= 2 AND size(model_ids) <= $max_models
        UNWIND range(0, size(model_ids) - 2) AS i
        UNWIND range(i + 1, size(model_ids) - 1) AS j
        RETURN model_ids[i] AS source,
               model_ids[j] AS target,
               count(*) AS count
        """,
        "shared_spaces",
        {"max_models": MAX_MODELS_PER_SHARED_CONTEXT},
    )

    evidence_df = pd.DataFrame(all_edges_data)

    print("\nConsolidating edges...")

    edges_by_pair = defaultdict(list)

    for edge in all_edges_data:
        src = edge["source"]
        tgt = edge["target"]

        if src not in model_ids or tgt not in model_ids:
            continue

        if src == tgt:
            continue

        pair = tuple(sorted((src, tgt)))
        edges_by_pair[pair].append(edge)

    for (src, tgt), edges in edges_by_pair.items():
        evidence_types = sorted(set(e["rel_type"] for e in edges))

        max_weight = max(e["weight"] for e in edges)
        weight_sum = sum(e["weight"] for e in edges)

        final_weight = max_weight + 0.05 * (len(evidence_types) - 1)

        G.add_edge(
            src,
            tgt,
            weight=final_weight,
            weight_sum=weight_sum,
            max_weight=max_weight,
            evidence_count=len(edges),
            evidence_types=evidence_types,
        )

    print(f"Final graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    if G.number_of_nodes() > 1:
        print(f"Density: {nx.density(G):.6f}")

    return G, G.to_undirected(), list(G.nodes()), evidence_df


# ─────────────────────────────────────────────
# COMMUNITY DETECTION
# ─────────────────────────────────────────────

def run_leiden(G_u: nx.Graph, resolution: float = 0.1, seed: int = 42) -> dict:
    if G_u.number_of_edges() == 0:
        partition = {n: i for i, n in enumerate(G_u.nodes())}
        return {"partition": partition, "Q": 0.0, "k": len(partition), "algo": "Leiden"}

    ig_g = ig.Graph.from_networkx(G_u)
    weights = [edata.get("weight", 1.0) for _, _, edata in G_u.edges(data=True)]

    part = leidenalg.RBConfigurationVertexPartition(
        ig_g,
        weights=weights,
        resolution_parameter=resolution,
    )

    optimiser = leidenalg.Optimiser()
    optimiser.set_rng_seed(seed)
    optimiser.optimise_partition(part, n_iterations=-1)

    partition = {
        ig_g.vs["_nx_name"][i]: part.membership[i]
        for i in range(len(ig_g.vs))
    }

    result = {
        "partition": partition,
        "Q": float(part.quality()),
        "k": len(set(part.membership)),
        "algo": "Leiden",
    }

    print(f"Leiden: k={result['k']}, Q={result['Q']:.4f}")
    return result


def run_louvain(G_u: nx.Graph, resolution: float = 0.1, n_runs: int = 30) -> dict:
    if G_u.number_of_edges() == 0:
        partition = {n: i for i, n in enumerate(G_u.nodes())}
        return {"partition": partition, "Q": 0.0, "k": len(partition), "algo": "Louvain"}

    best_part = None
    best_q = -1.0

    for seed in range(n_runs):
        part = community_louvain.best_partition(
            G_u,
            weight="weight",
            resolution=resolution,
            random_state=seed,
        )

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

    print(f"Louvain: k={result['k']}, Q={result['Q']:.4f}")
    return result


# ─────────────────────────────────────────────
# LABEL EXTRACTION
# ─────────────────────────────────────────────

def extract_model_labels(
    nodes: List[str],
    target_label: str,
    rel_type: str,
    min_models: int,
) -> Tuple[List[str], Dict[str, dict]]:

    print("\n" + "=" * 80)
    print(f"EXTRACTING {target_label} LABELS FROM :SEModel-[:{rel_type}]->(:{target_label})")
    print("=" * 80)

    eligible = q(f"""
        MATCH (m:SEModel)-[:{rel_type}]->(t:{target_label})
        WITH t, count(DISTINCT m) AS model_count
        WHERE model_count >= $min_models
        RETURN coalesce(t.id, t.name, t.label) AS id,
               coalesce(t.label, t.name, t.id) AS label,
               model_count
        ORDER BY model_count DESC
    """, {"min_models": min_models})

    label_map = {
        r["id"]: r["label"]
        for r in eligible
        if r["id"] is not None
    }

    eligible_ids = set(label_map.keys())

    print(f"Eligible {target_label}s: {len(eligible_ids)}")

    rows = q(f"""
        MATCH (m:SEModel)-[:{rel_type}]->(t:{target_label})
        RETURN m.id AS model_id,
               coalesce(t.id, t.name, t.label) AS label_id
    """)

    node_set = set(nodes)
    votes = defaultdict(list)

    for r in rows:
        model_id = r["model_id"]
        label_id = r["label_id"]

        if model_id in node_set and label_id in eligible_ids:
            votes[model_id].append(label_id)

    confidence_dict = {}

    for model_id, model_votes in votes.items():
        counts = Counter(model_votes)
        dominant_id, vote_count = counts.most_common(1)[0]
        total = sum(counts.values())

        confidence_dict[model_id] = {
            "label_id": dominant_id,
            "label": label_map.get(dominant_id, dominant_id),
            "votes": vote_count,
            "total_votes": total,
            "confidence": vote_count / total if total else 0.0,
        }

    unknown = f"unknown_{target_label.lower()}"

    labels = [
        confidence_dict[n]["label"] if n in confidence_dict else unknown
        for n in nodes
    ]

    dist = Counter(labels)

    print(f"Assigned labels: {len(confidence_dict)}/{len(nodes)}")
    for label, count in dist.most_common(15):
        print(f"  {label:<50}: {count:>6}")

    return labels, confidence_dict


# ─────────────────────────────────────────────
# ANALYSIS
# ─────────────────────────────────────────────

def analyze_label_alignment(
    nodes: List[str],
    partition: dict[str, int],
    labels: List[str],
    label_name: str,
    G: nx.Graph,
) -> Tuple[pd.DataFrame, dict]:

    comm_labels = [partition.get(n, -1) for n in nodes]
    node_to_label = dict(zip(nodes, labels))

    comm_to_nodes = defaultdict(list)

    for n in nodes:
        comm_to_nodes[partition.get(n, -1)].append(n)

    rows = []

    for comm_id, comm_nodes in comm_to_nodes.items():
        labs = [node_to_label.get(n, "unknown") for n in comm_nodes]
        counts = Counter(labs)

        dominant_label, dominant_count = counts.most_common(1)[0]
        purity = dominant_count / len(comm_nodes)

        subgraph = G.subgraph(comm_nodes)
        density = nx.density(subgraph.to_undirected()) if subgraph.number_of_nodes() > 1 else 0.0

        rows.append({
            "community_id": comm_id,
            "num_nodes": len(comm_nodes),
            "num_unique_labels": len(counts),
            "dominant_label": dominant_label,
            "dominant_count": dominant_count,
            "purity": purity,
            "entropy": scipy_entropy(list(counts.values())) if counts else 0.0,
            "density": density,
            "label_type": label_name,
        })

    df = pd.DataFrame(rows).sort_values(["num_nodes", "purity"], ascending=[False, False])

    metrics = {
        "NMI": normalized_mutual_info_score(labels, comm_labels),
        "ARI": adjusted_rand_score(labels, comm_labels),
        "V_measure": v_measure_score(labels, comm_labels),
        "homogeneity": homogeneity_score(labels, comm_labels),
        "completeness": completeness_score(labels, comm_labels),
        "avg_purity": df["purity"].mean() if len(df) else 0.0,
        "median_purity": df["purity"].median() if len(df) else 0.0,
    }

    print(f"\n{label_name} alignment:")
    print(f"  NMI:          {metrics['NMI']:.4f}")
    print(f"  ARI:          {metrics['ARI']:.4f}")
    print(f"  V-measure:    {metrics['V_measure']:.4f}")
    print(f"  Homogeneity:  {metrics['homogeneity']:.4f}")
    print(f"  Completeness: {metrics['completeness']:.4f}")
    print(f"  Avg purity:   {metrics['avg_purity']:.2%}")

    return df, metrics


def analyze_edge_composition(partition: dict[str, int], G: nx.Graph) -> pd.DataFrame:
    rows = []
    counter = Counter()

    for u, v, data in G.edges(data=True):
        if u not in partition or v not in partition:
            continue

        if partition[u] != partition[v]:
            continue

        evidence_types = data.get("evidence_types", [])

        for etype in evidence_types:
            counter[etype] += 1

        rows.append({
            "community_id": partition[u],
            "source": u,
            "target": v,
            "weight": data.get("weight", 1.0),
            "evidence_count": data.get("evidence_count", 1),
            "evidence_types": ";".join(evidence_types),
        })

    print("\nWithin-community evidence:")
    for etype, count in counter.most_common():
        print(f"  {etype:<30}: {count:>8}")

    return pd.DataFrame(rows)


def horse_race(
    nodes: List[str],
    partition: dict[str, int],
    setask_labels: List[str],
    task_labels: List[str],
    G: nx.Graph,
) -> pd.DataFrame:

    comm_labels = [partition.get(n, -1) for n in nodes]

    license_labels = [
        G.nodes[n].get("license", "none") or "none"
        for n in nodes
    ]

    region_labels = [
        G.nodes[n].get("region", "unknown") or "unknown"
        for n in nodes
    ]

    author_labels = [
        G.nodes[n].get("author", "unknown") or "unknown"
        for n in nodes
    ]

    lineage_rows = q("""
        MATCH path = (m:SEModel)-[:IS_FINETUNED_FROM|IS_ADAPTER_OF|IS_MERGE_OF|IS_QUANTIZED_FROM*0..10]->(root)
        WHERE NOT EXISTS {
            MATCH (root)-[:IS_FINETUNED_FROM|IS_ADAPTER_OF|IS_MERGE_OF|IS_QUANTIZED_FROM]->()
        }
        RETURN m.id AS model_id,
               coalesce(root.name, root.id) AS root_name
    """)

    model_to_lineage = {}

    for r in lineage_rows:
        model_id = r.get("model_id")
        root_name = r.get("root_name")

        if not model_id or not root_name:
            continue

        low = root_name.lower()

        if "llama" in low:
            family = "Llama"
        elif "qwen" in low:
            family = "Qwen"
        elif "mistral" in low:
            family = "Mistral"
        elif "deepseek" in low:
            family = "DeepSeek"
        elif "bert" in low:
            family = "BERT"
        elif "t5" in low:
            family = "T5"
        elif "gpt" in low:
            family = "GPT"
        else:
            family = "Other"

        model_to_lineage[model_id] = family

    lineage_labels = [
        model_to_lineage.get(n, "Unknown")
        for n in nodes
    ]

    factors = {
        "SETask_suitable_for": setask_labels,
        "Task_defined_for": task_labels,
        "license": license_labels,
        "region": region_labels,
        "author": author_labels,
        "base_lineage": lineage_labels,
    }

    rows = []

    print("\nHorse race:")

    for name, labels in factors.items():
        nmi = normalized_mutual_info_score(labels, comm_labels)
        ari = adjusted_rand_score(labels, comm_labels)
        v = v_measure_score(labels, comm_labels)

        rows.append({
            "factor": name,
            "NMI": nmi,
            "ARI": ari,
            "V_measure": v,
            "n_unique": len(set(labels)),
        })

        print(f"  {name:<25} NMI={nmi:.4f} ARI={ari:.4f} V={v:.4f}")

    return pd.DataFrame(rows).sort_values("NMI", ascending=False)


# ─────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────

def plot_horse_race(race_df: pd.DataFrame, out: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(race_df))
    width = 0.25

    ax.bar(x - width, race_df["NMI"], width, label="NMI")
    ax.bar(x, race_df["ARI"], width, label="ARI")
    ax.bar(x + width, race_df["V_measure"], width, label="V-measure")

    ax.set_xticks(x)
    ax.set_xticklabels(race_df["factor"], rotation=45, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Which factor best explains SEModel communities?")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()


def plot_purity(comm_df: pd.DataFrame, label_name: str, out: str) -> None:
    if len(comm_df) == 0:
        return

    top = comm_df.sort_values("num_nodes", ascending=False).head(20)

    fig, ax = plt.subplots(figsize=(12, 6))

    labels = [
        f"C{int(r.community_id)}\nn={int(r.num_nodes)}"
        for _, r in top.iterrows()
    ]

    ax.bar(range(len(top)), top["purity"])
    ax.set_xticks(range(len(top)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Purity")
    ax.set_title(f"{label_name} purity for largest communities")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()


# ─────────────────────────────────────────────
# RUN PIPELINE
# ─────────────────────────────────────────────

def run_analysis_for_partition(
    G: nx.DiGraph,
    nodes: List[str],
    partition_result: dict,
    output_dir: str,
) -> pd.DataFrame:

    os.makedirs(output_dir, exist_ok=True)

    partition = partition_result["partition"]
    algo = partition_result["algo"]

    print("\n" + "=" * 80)
    print(f"ANALYSIS FOR {algo}")
    print("=" * 80)

    setask_labels, _ = extract_model_labels(
        nodes=nodes,
        target_label="SETask",
        rel_type="SUITABLE_FOR",
        min_models=MIN_MODELS_PER_SETASK,
    )

    task_labels, _ = extract_model_labels(
        nodes=nodes,
        target_label="Task",
        rel_type="DEFINED_FOR",
        min_models=MIN_MODELS_PER_TASK,
    )

    setask_comm_df, setask_metrics = analyze_label_alignment(
        nodes,
        partition,
        setask_labels,
        "SETask",
        G,
    )

    task_comm_df, task_metrics = analyze_label_alignment(
        nodes,
        partition,
        task_labels,
        "Task",
        G,
    )

    edge_df = analyze_edge_composition(partition, G)

    race_df = horse_race(
        nodes,
        partition,
        setask_labels,
        task_labels,
        G,
    )

    model_assignments = pd.DataFrame({
        "model_id": nodes,
        "community_id": [partition.get(n, -1) for n in nodes],
        "SETask_label": setask_labels,
        "Task_label": task_labels,
        "license": [G.nodes[n].get("license", "none") for n in nodes],
        "region": [G.nodes[n].get("region", "unknown") for n in nodes],
        "author": [G.nodes[n].get("author", "unknown") for n in nodes],
    })

    setask_comm_df.to_csv(os.path.join(output_dir, "community_alignment_setask.csv"), index=False)
    task_comm_df.to_csv(os.path.join(output_dir, "community_alignment_task.csv"), index=False)
    edge_df.to_csv(os.path.join(output_dir, "within_community_edges.csv"), index=False)
    race_df.to_csv(os.path.join(output_dir, "factor_comparison.csv"), index=False)
    model_assignments.to_csv(os.path.join(output_dir, "model_community_assignments.csv"), index=False)

    plot_horse_race(race_df, os.path.join(output_dir, "horse_race.png"))
    plot_purity(setask_comm_df, "SETask", os.path.join(output_dir, "setask_purity.png"))
    plot_purity(task_comm_df, "Task", os.path.join(output_dir, "task_purity.png"))

    setask_nmi = float(race_df.loc[race_df["factor"] == "SETask_suitable_for", "NMI"].iloc[0])
    task_nmi = float(race_df.loc[race_df["factor"] == "Task_defined_for", "NMI"].iloc[0])
    winner = race_df.iloc[0]

    report = f"""
============================================================
SEMODEL-ONLY COMMUNITY ANALYSIS — {algo}
============================================================

Clustered nodes:
  ONLY (:SEModel)

Non-clustered model types:
  SEModelAncestor / SEModelDescendant are not nodes.
  They are only used indirectly as shared base signals.

Graph:
  Nodes: {G.number_of_nodes()}
  Edges: {G.number_of_edges()}
  Communities: {len(set(partition.values()))}
  Q/modularity quality: {partition_result.get("Q", 0):.4f}

Main comparison:
  SETask via SUITABLE_FOR NMI: {setask_nmi:.4f}
  Task via DEFINED_FOR NMI:   {task_nmi:.4f}

Winner:
  {winner["factor"]}
  NMI: {winner["NMI"]:.4f}
  ARI: {winner["ARI"]:.4f}
  V-measure: {winner["V_measure"]:.4f}

SETask:
  Avg purity:    {setask_metrics["avg_purity"]:.2%}
  Median purity: {setask_metrics["median_purity"]:.2%}
  Homogeneity:   {setask_metrics["homogeneity"]:.4f}
  Completeness:  {setask_metrics["completeness"]:.4f}

Task:
  Avg purity:    {task_metrics["avg_purity"]:.2%}
  Median purity: {task_metrics["median_purity"]:.2%}
  Homogeneity:   {task_metrics["homogeneity"]:.4f}
  Completeness:  {task_metrics["completeness"]:.4f}

Interpretation:
"""

    if setask_nmi > task_nmi:
        report += "  SETask explains SEModel communities better than generic Task.\n"
    elif task_nmi > setask_nmi:
        report += "  Generic Task explains SEModel communities better than SETask.\n"
    else:
        report += "  SETask and Task explain communities similarly.\n"

    report += """
Rule of thumb:
  NMI > 0.35       strong alignment
  NMI 0.15–0.35    moderate alignment
  NMI < 0.15       weak alignment
============================================================
"""

    with open(os.path.join(output_dir, "ANALYSIS_REPORT.txt"), "w") as f:
        f.write(report)

    print(report)

    return race_df


def run_experiment(
    experiment_name: str,
    include_setask_edges: bool,
    include_task_edges: bool,
) -> pd.DataFrame:

    print("\n" + "#" * 80)
    print(f"EXPERIMENT: {experiment_name}")
    print("#" * 80)

    experiment_dir = os.path.join(OUTPUT_DIR, experiment_name)
    os.makedirs(experiment_dir, exist_ok=True)

    G, G_und, nodes, evidence_df = build_semodel_graph(
        include_setask_edges=include_setask_edges,
        include_task_edges=include_task_edges,
    )

    evidence_df.to_csv(os.path.join(experiment_dir, "raw_edge_evidence.csv"), index=False)

    print("\nRunning Leiden...")
    leiden_result = run_leiden(G_und, LEIDEN_RESOLUTION)

    print("\nRunning Louvain...")
    louvain_result = run_louvain(G_und, LOUVAIN_RESOLUTION, LOUVAIN_RUNS)

    leiden_race = run_analysis_for_partition(
        G,
        nodes,
        leiden_result,
        os.path.join(experiment_dir, "leiden"),
    )

    louvain_race = run_analysis_for_partition(
        G,
        nodes,
        louvain_result,
        os.path.join(experiment_dir, "louvain"),
    )

    leiden_race["experiment"] = experiment_name
    leiden_race["algorithm"] = "Leiden"

    louvain_race["experiment"] = experiment_name
    louvain_race["algorithm"] = "Louvain"

    return pd.concat([leiden_race, louvain_race], ignore_index=True)


if __name__ == "__main__":
    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)

        all_results = [
            run_experiment(
                experiment_name="without_task_edges",
                include_setask_edges=False,
                include_task_edges=False,
            )
        ]

        summary_df = pd.concat(all_results, ignore_index=True)

        summary_path = os.path.join(OUTPUT_DIR, "ALL_EXPERIMENTS_FACTOR_COMPARISON.csv")
        summary_df.to_csv(summary_path, index=False)

        print("\n" + "=" * 80)
        print("FINAL SUMMARY")
        print("=" * 80)

        print(
            summary_df[
                [
                    "experiment",
                    "algorithm",
                    "factor",
                    "NMI",
                    "ARI",
                    "V_measure",
                    "n_unique",
                ]
            ].sort_values(
                ["experiment", "algorithm", "NMI"],
                ascending=[True, True, False],
            )
        )

        print(f"\nDone. Results saved to: {OUTPUT_DIR}/")

    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()

    finally:
        driver.close()