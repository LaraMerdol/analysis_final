"""
HFSEKG — Community Detection at SETask Level
=============================================
Ground truth: 146 SETask nodes (not 5 SEActivity stages)

Why this is MORE interesting than SEActivity-level:
  - Tests whether communities align with specific SE tasks
  - Reveals which tasks naturally co-cluster (task affinity)
  - Can show tasks the SDLC taxonomy groups together but the graph splits
  - Enables a two-level analysis: task clusters → activity mapping

Label source (simpler than SEActivity — no USED_FOR hop needed):
  (Model|SEModel|Ancestor|Descendant)
      -[:SUITABLE_FOR]->
      (SETask)            ← ground truth label

Key difference from SEActivity analysis:
  - 146 classes instead of 5
  - Many tasks will have few models → need minimum support threshold
  - Resolution γ needs to be higher to find k ≈ 146
  - Random NMI baseline is higher with 146 classes (must account for this)
  - Most valuable output: task co-clustering matrix

install:
  pip install neo4j networkx python-louvain leidenalg igraph
              pandas numpy matplotlib seaborn scikit-learn scipy
"""

from collections import Counter, defaultdict
import random

import community as community_louvain
import igraph as ig
import leidenalg
import networkx as nx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from neo4j import GraphDatabase
from scipy.stats import chi2_contingency
from sklearn.metrics import (
    normalized_mutual_info_score,
    adjusted_rand_score,
    homogeneity_completeness_v_measure,
)
from sklearn.preprocessing import LabelEncoder


# ══════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════

NEO4J_URI      = "bolt://localhost:7687"
NEO4J_USER     = "neo4j"
NEO4J_PASSWORD = "01234567"

# Minimum models per SETask to be included in analysis.
# Tasks with fewer models than this are excluded — too sparse
# to make meaningful community comparisons.
MIN_MODELS_PER_TASK = 5

EDGE_WEIGHTS = {
    "IS_FINETUNED_FROM": 1.0,
    "TRAINED_ON":        0.95,
    "EVALUATED_ON":      0.9,
    "SUITABLE_FOR":      0.9,
    "IS_ADAPTER_OF":     0.8,
    "IS_MERGE_OF":       0.8,
    "IS_QUANTIZED_FROM": 0.75,
    "CITES":             0.65,
    "USES_MODEL":        0.6,
    "USES_DATASET":      0.6,
}

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


def q(cypher: str, params: dict = None) -> list[dict]:
    with driver.session() as s:
        return [dict(r) for r in s.run(cypher, params or {})]


# ══════════════════════════════════════════════════════════════════
# 1.  EXPLORE THE SETASK LANDSCAPE
#     Before running anything, understand what you have
# ══════════════════════════════════════════════════════════════════
def write_artifact_communities_to_neo4j(
    partition: dict,
    property_name: str = "artifactCommunity",
    clear_first: bool = False,
    batch_size: int = 1000,
):
    """
    Write detected community ids back to Neo4j for all nodes present
    in the partition map.

    Parameters
    ----------
    partition : dict
        {node_id: community_id}
    property_name : str
        Neo4j property to store, e.g. "artifactCommunity"
    clear_first : bool
        If True, remove the property from all artifact nodes first
    batch_size : int
        Number of rows per UNWIND batch
    """
    print(f"\nWriting communities to Neo4j property: {property_name}")

    if clear_first:
        print("Clearing old community property first …")
        q(f"""
            MATCH (n)
            WHERE n:SEModel OR n:SEModelAncestor OR n:SEModelDescendant
               OR n:Dataset OR n:Benchmark OR n:Paper OR n:SETask
            REMOVE n.{property_name}
        """)

    rows = [{"id": nid, "community": int(cid)} for nid, cid in partition.items()]
    total = len(rows)

    for i in range(0, total, batch_size):
        batch = rows[i:i + batch_size]
        q(f"""
            UNWIND $rows AS row
            MATCH (n {{id: row.id}})
            SET n.{property_name} = row.community
        """, {"rows": batch})
        print(f"  Wrote {min(i + batch_size, total)} / {total}")

    print(f"Done. Stored communities on {total} nodes.")


def write_artifact_communities_with_metadata(
    partition: dict,
    algorithm: str,
    resolution: float = None,
    property_name: str = "artifactCommunity",
    clear_first: bool = False,
    batch_size: int = 1000,
):
    print(f"\nWriting {algorithm} communities to Neo4j …")

    if clear_first:
        q(f"""
            MATCH (n)
            WHERE n:SEModel OR n:SEModelAncestor OR n:SEModelDescendant
               OR n:Dataset OR n:Benchmark OR n:Paper OR n:SETask
            REMOVE n.{property_name}, n.communityAlgorithm, n.communityResolution
        """)

    rows = [{"id": nid, "community": int(cid)} for nid, cid in partition.items()]
    total = len(rows)

    for i in range(0, total, batch_size):
        batch = rows[i:i + batch_size]
        q(f"""
            UNWIND $rows AS row
            MATCH (n {{id: row.id}})
            SET n.{property_name} = row.community,
                n.communityAlgorithm = $algorithm,
                n.communityResolution = $resolution
        """, {
            "rows": batch,
            "algorithm": algorithm,
            "resolution": resolution,
        })
        print(f"  Wrote {min(i + batch_size, total)} / {total}")

    print("Done.")


def preview_written_communities(property_name: str = "artifactCommunity", limit: int = 20):
    rows = q(f"""
        MATCH (n)
        WHERE exists(n.{property_name})
        RETURN n.id AS id, labels(n) AS labels, n.name AS name, n.{property_name} AS community
        ORDER BY community, id
        LIMIT $limit
    """, {"limit": limit})

    df = pd.DataFrame(rows)
    print(f"\nPreview of stored {property_name}:")
    if df.empty:
        print("No rows found.")
    else:
        print(df.to_string(index=False))
    return df


def explore_setasks() -> pd.DataFrame:
    """
    For each SETask: count directly linked models, its parent SEActivity,
    and whether it has enough support for the analysis.
    This is the first thing to run — it tells you which tasks to include.
    """
    rows = q("""
        MATCH (t:SETask)
        OPTIONAL MATCH (t)-[:USED_FOR]->(a:SEActivity)
        OPTIONAL MATCH (m)-[:SUITABLE_FOR]->(t)
        WHERE m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant
        RETURN t.id          AS task_id,
               t.label       AS task_label,
               t.description AS task_desc,
               a.label       AS sdlc_activity,
               count(m)      AS model_count
        ORDER BY model_count DESC
    """)

    df = pd.DataFrame(rows)
    df["included"] = df["model_count"] >= MIN_MODELS_PER_TASK

    print(f"\n=== SETask landscape ===")
    print(f"Total SETasks         : {len(df)}")
    print(f"Tasks with ≥{MIN_MODELS_PER_TASK} models  : {df['included'].sum()}")
    print(f"Tasks with 0 models   : {(df['model_count']==0).sum()}")
    print(f"\nModel count distribution:")
    print(f"  Max    : {df['model_count'].max()}")
    print(f"  Median : {df['model_count'].median():.0f}")
    print(f"  Mean   : {df['model_count'].mean():.1f}")

    print(f"\n=== Tasks per SEActivity ===")
    act_df = df.groupby("sdlc_activity").agg(
        total_tasks    = ("task_id", "count"),
        included_tasks = ("included", "sum"),
        total_models   = ("model_count", "sum"),
    ).reset_index()
    print(act_df.to_string(index=False))

    print(f"\n=== Top 20 tasks by model count ===")
    print(df[df["included"]][
        ["task_label","sdlc_activity","model_count"]
    ].head(20).to_string(index=False))

    return df


# ══════════════════════════════════════════════════════════════════
# 2.  DERIVE SETASK-LEVEL LABELS
#     Simpler than SEActivity — one fewer hop
# ══════════════════════════════════════════════════════════════════

def derive_task_labels(min_models: int = MIN_MODELS_PER_TASK) -> tuple[dict, dict]:
    """
    Returns:
        task_labels  : {node_id: task_id}           primary label
        task_meta    : {task_id: {label, activity}}  task metadata

    Multi-task models → majority vote over SUITABLE_FOR targets.
    Tasks with < min_models are collapsed to "rare_task" (excluded from metrics).
    """

    # Load eligible tasks (above support threshold)
    eligible = q("""
        MATCH (t:SETask)
        OPTIONAL MATCH (a:SEActivity)<-[:USED_FOR]-(t)
        OPTIONAL MATCH (m)-[:SUITABLE_FOR]->(t)
        WHERE m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant
        WITH t, a, count(m) AS mc
        WHERE mc >= $min_models
        RETURN t.id AS task_id, t.label AS task_label,
               a.label AS activity, mc AS model_count
        ORDER BY mc DESC
    """, {"min_models": min_models})

    eligible_ids = {r["task_id"] for r in eligible}
    task_meta    = {r["task_id"]: {"label":    r["task_label"],
                                    "activity": r["activity"],
                                    "count":    r["model_count"]}
                   for r in eligible}

    print(f"\nEligible SETask labels: {len(eligible_ids)} "
          f"(≥{min_models} models each)")

    # Step 1: Direct model labels via SUITABLE_FOR
    print("Deriving direct model labels via SUITABLE_FOR …")
    direct = q("""
        MATCH (m)-[:SUITABLE_FOR]->(t:SETask)
        WHERE m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant
        RETURN m.id AS model_id, t.id AS task_id
    """)

    votes: dict[str, list[str]] = defaultdict(list)
    for r in direct:
        tid = r["task_id"]
        # Only vote with eligible tasks — rare tasks become noise
        if tid in eligible_ids:
            votes[r["model_id"]].append(tid)

    # Step 2: Propagate to Dataset via TRAINED_ON
    print("Propagating to Dataset …")
    ds = q("""
        MATCH (m)-[:SUITABLE_FOR]->(t:SETask)
        MATCH (m)-[:TRAINED_ON]->(d:Dataset)
        WHERE m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant
        RETURN d.id AS node_id, t.id AS task_id
    """)
    for r in ds:
        if r["task_id"] in eligible_ids:
            votes[r["node_id"]].append(r["task_id"])

    # Step 3: Propagate to Benchmark via EVALUATED_ON
    print("Propagating to Benchmark …")
    bm = q("""
        MATCH (m)-[:SUITABLE_FOR]->(t:SETask)
        MATCH (m)-[:EVALUATED_ON]->(b:Benchmark)
        WHERE m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant
        RETURN b.id AS node_id, t.id AS task_id
    """)
    for r in bm:
        if r["task_id"] in eligible_ids:
            votes[r["node_id"]].append(r["task_id"])

    # Step 4: Propagate to Paper via CITES
    print("Propagating to Paper …")
    papers = q("""
        MATCH (m)-[:SUITABLE_FOR]->(t:SETask)
        MATCH (m)-[:CITES]->(p:Paper)
        WHERE m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant
        RETURN p.id AS node_id, t.id AS task_id
    """)
    for r in papers:
        if r["task_id"] in eligible_ids:
            votes[r["node_id"]].append(r["task_id"])

    # Step 5: Propagate to SEModelAncestor
    print("Propagating to SEModelAncestor …")
    anc = q("""
        MATCH (m)-[:SUITABLE_FOR]->(t:SETask)
        MATCH (m)-[:IS_FINETUNED_FROM|IS_ADAPTER_OF]->(a)
        WHERE (m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant)
          AND (a:SEModelAncestor OR a:Model)
        RETURN a.id AS node_id, t.id AS task_id
    """)
    for r in anc:
        if r["task_id"] in eligible_ids:
            votes[r["node_id"]].append(r["task_id"])

    # Step 6: SETask nodes get their own label
    for r in eligible:
        votes[r["task_id"]] = [r["task_id"]]

    # Majority vote
    final: dict[str, str] = {}
    ambiguous = 0
    for nid, v in votes.items():
        counts = Counter(v).most_common(2)
        if len(counts) >= 2 and counts[0][1] == counts[1][1]:
            final[nid] = "ambiguous"
            ambiguous += 1
        else:
            final[nid] = counts[0][0]

    # Summary
    task_dist = Counter(final.values())
    labeled   = sum(1 for v in final.values()
                    if v not in ("ambiguous",))
    print(f"\nLabeled nodes : {labeled}")
    print(f"Ambiguous     : {ambiguous}")
    print(f"Eligible tasks covered: "
          f"{len(task_dist - Counter({'ambiguous':0}))} / {len(eligible_ids)}")

    return final, task_meta


# ══════════════════════════════════════════════════════════════════
# 3.  PULL SUBGRAPH  (same as v2 pipeline — reuse pull_subgraph())
#     Abbreviated here for clarity; import from the main pipeline.
# ══════════════════════════════════════════════════════════════════

def pull_subgraph_for_tasks() -> nx.DiGraph:
    """
    Pull SE subgraph. Same logic as v2 pipeline pull_subgraph().
    Included here so this file is self-contained.
    """
    G = nx.DiGraph()

    # Models
    for r in q("""
        MATCH (m)
        WHERE m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant
        RETURN m.id AS id, labels(m) AS lbls,
               m.name AS name, m.description AS description,
               m.downloads AS downloads, m.likes AS likes,
               m.pipeline_tag AS pipeline_tag, m.author AS author
    """):
        lbls = r.get("lbls") or []
        nt = ("SEModelAncestor"   if "SEModelAncestor"   in lbls else
              "SEModelDescendant" if "SEModelDescendant" in lbls else "SEModel")
        G.add_node(r["id"], node_type=nt,
                   name=r["name"] or "",
                   downloads=r["downloads"] or 0,
                   likes=r["likes"] or 0,
                   pipeline_tag=r["pipeline_tag"] or "")

    # Datasets
    for r in q("MATCH (d:Dataset) RETURN d.id AS id, d.name AS name, "
               "d.downloads AS downloads, d.likes AS likes"):
        G.add_node(r["id"], node_type="Dataset",
                   name=r["name"] or "",
                   downloads=r["downloads"] or 0,
                   likes=r["likes"] or 0, pipeline_tag="")

    # Benchmarks
    for r in q("MATCH (b:Benchmark) RETURN b.id AS id, b.name AS name"):
        G.add_node(r["id"], node_type="Benchmark",
                   name=r["name"] or "", downloads=0, likes=0, pipeline_tag="")

    # Papers
    for r in q("MATCH (p:Paper) RETURN p.id AS id, p.title AS title, "
               "p.upvotes AS upvotes"):
        G.add_node(r["id"], node_type="Paper",
                   name=r["title"] or "", downloads=0,
                   likes=r["upvotes"] or 0, pipeline_tag="")

    # SETask nodes
    for r in q("MATCH (t:SETask) RETURN t.id AS id, t.label AS label"):
        G.add_node(r["id"], node_type="SETask",
                   name=r["label"] or "", downloads=0, likes=0, pipeline_tag="")

    # Edges
    edge_queries = {
        "IS_FINETUNED_FROM": """
            MATCH (a)-[:IS_FINETUNED_FROM]->(b)
            WHERE a:SEModel OR a:SEModelAncestor OR a:SEModelDescendant
            RETURN a.id AS src, b.id AS dst""",
        "IS_ADAPTER_OF": """
            MATCH (a)-[:IS_ADAPTER_OF]->(b)
            WHERE a:SEModel OR a:SEModelAncestor OR a:SEModelDescendant
            RETURN a.id AS src, b.id AS dst""",
        "IS_MERGE_OF": """
            MATCH (a)-[:IS_MERGE_OF]->(b)
            WHERE a:SEModel OR a:SEModelAncestor OR a:SEModelDescendant
            RETURN a.id AS src, b.id AS dst""",
        "IS_QUANTIZED_FROM": """
            MATCH (a)-[:IS_QUANTIZED_FROM]->(b)
            WHERE a:SEModel OR a:SEModelAncestor OR a:SEModelDescendant
            RETURN a.id AS src, b.id AS dst""",
        "TRAINED_ON": """
            MATCH (m)-[:TRAINED_ON]->(d:Dataset)
            WHERE m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant
            RETURN m.id AS src, d.id AS dst""",
        "EVALUATED_ON": """
            MATCH (m)-[:EVALUATED_ON]->(b:Benchmark)
            WHERE m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant
            RETURN m.id AS src, b.id AS dst""",
        "SUITABLE_FOR": """
            MATCH (m)-[:SUITABLE_FOR]->(t:SETask)
            WHERE m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant
            RETURN m.id AS src, t.id AS dst""",
        "CITES": """
            MATCH (m)-[:CITES]->(p:Paper)
            WHERE m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant
            RETURN m.id AS src, p.id AS dst""",
        "USES_MODEL": """
            MATCH (m)-[:USES_MODEL]->(p:Space)
            WHERE m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant
            RETURN m.id AS src, p.id AS dst""",
    }

    for rel, cypher in edge_queries.items():
        w = EDGE_WEIGHTS.get(rel, 0.5)
        added = 0
        for r in q(cypher):
            if r["src"] in G and r["dst"] in G:
                G.add_edge(r["src"], r["dst"], relation=rel, weight=w)
                added += 1
        print(f"  {rel:<22}: {added:6d} edges")

    return G


def to_undirected(G: nx.DiGraph) -> nx.Graph:
    G_u = nx.Graph()
    G_u.add_nodes_from(G.nodes(data=True))
    for u, v, d in G.edges(data=True):
        w = d.get("weight", 0.5)
        if G_u.has_edge(u, v):
            if w > G_u[u][v]["weight"]:
                G_u[u][v].update(d)
        else:
            G_u.add_edge(u, v, **d)
    isolates = list(nx.isolates(G_u))
    G_u.remove_nodes_from(isolates)
    return G_u


# ══════════════════════════════════════════════════════════════════
# 4.  COMMUNITY DETECTION
# ══════════════════════════════════════════════════════════════════

def run_louvain(G_u: nx.Graph, resolution: float = 1.0,
                n_runs: int = 30) -> dict:
    best_part, best_Q = None, -1.0
    nodes = list(G_u.nodes())
    run_labels = []
    for _ in range(n_runs):
        part = community_louvain.best_partition(
            G_u, weight="weight", resolution=resolution)
        Q = community_louvain.modularity(part, G_u, weight="weight")
        run_labels.append([part[n] for n in nodes])
        if Q > best_Q:
            best_Q, best_part = Q, part
    mat = np.array(run_labels)
    stab = float(np.mean([
        normalized_mutual_info_score(mat[i], mat[(i+1)%n_runs])
        for i in range(min(10, n_runs))
    ]))
    k = len(set(best_part.values()))
    print(f"Louvain | γ={resolution:.2f} | k={k} | Q={best_Q:.4f} | stab={stab:.3f}")
    return {"partition": best_part, "Q": best_Q, "k": k,
            "stability": stab, "algo": "Louvain"}


def run_leiden(G_u: nx.Graph) -> dict:
    ig_g    = ig.Graph.from_networkx(G_u)
    weights = [G_u[u][v]["weight"] for u, v in G_u.edges()]
    part    = leidenalg.find_partition(
        ig_g, leidenalg.ModularityVertexPartition,
        weights=weights, n_iterations=-1, seed=42)
    leiden_map = {ig_g.vs["_nx_name"][i]: part.membership[i]
                  for i in range(len(ig_g.vs))}
    k = len(set(part.membership))
    print(f"Leiden  | k={k} | Q={part.modularity:.4f}")
    return {"partition": leiden_map, "Q": part.modularity,
            "k": k, "algo": "Leiden"}


def resolution_sweep_for_tasks(G_u: nx.Graph,
                                node_order: list,
                                task_labels: list,
                                n_tasks: int,
                                resolutions: list = None) -> pd.DataFrame:
    """
    With 146 tasks, you need higher γ values than the SEActivity sweep.
    Target: find γ where k ≈ n_tasks (number of eligible tasks).
    """
    if resolutions is None:
        # Go higher — need to find k ≈ n_tasks
        resolutions = [0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0]

    rows = []
    print(f"\nSweeping resolution (target k ≈ {n_tasks} tasks) …")
    for r in resolutions:
        part   = community_louvain.best_partition(
            G_u, weight="weight", resolution=r)
        labels = [part.get(n, -1) for n in node_order]
        Q      = community_louvain.modularity(part, G_u, weight="weight")
        nmi    = normalized_mutual_info_score(task_labels, labels)
        rows.append({"gamma": r, "k": len(set(labels)),
                     "Q": round(Q,4), "NMI": round(nmi,4)})
        print(f"  γ={r:5.1f}  k={rows[-1]['k']:4d}  Q={Q:.4f}  NMI={nmi:.4f}")

    df = pd.DataFrame(rows)
    best = df.loc[df["NMI"].idxmax()]
    print(f"\nBest NMI at γ={best['gamma']}  "
          f"k={best['k']}  NMI={best['NMI']:.4f}")
    return df


# ══════════════════════════════════════════════════════════════════
# 5.  ALIGNMENT METRICS  (same formulas, different ground truth)
# ══════════════════════════════════════════════════════════════════

def alignment_metrics(task_labels: list, comm_labels: list,
                      name: str = "") -> dict:
    le       = LabelEncoder()
    enc      = le.fit_transform(task_labels)
    nmi      = normalized_mutual_info_score(enc, comm_labels)
    ari      = adjusted_rand_score(enc, comm_labels)
    h, c, v  = homogeneity_completeness_v_measure(enc, comm_labels)
    ct       = pd.crosstab(pd.Series(task_labels, name="SETask"),
                           pd.Series(comm_labels, name="Community"))
    chi2, p, dof, _ = chi2_contingency(ct)
    m = {"algorithm": name, "NMI": round(nmi,4), "ARI": round(ari,4),
         "Homogeneity": round(h,4), "Completeness": round(c,4),
         "V_measure": round(v,4), "chi2_p": round(p,6)}
    print(f"\n{name}: NMI={nmi:.4f} ARI={ari:.4f} "
          f"H={h:.4f} C={c:.4f} V={v:.4f}")
    return m


def permutation_test(task_labels: list, comm_labels: list,
                     n: int = 1000) -> float:
    obs  = normalized_mutual_info_score(task_labels, comm_labels)
    arr  = np.array(LabelEncoder().fit_transform(task_labels))
    null = np.array([
        normalized_mutual_info_score(
            np.random.permutation(arr), comm_labels)
        for _ in range(n)
    ])
    p = float(np.mean(null >= obs))
    print(f"Permutation test: obs={obs:.4f}  "
          f"null={null.mean():.4f}±{null.std():.4f}  p={p:.4f}  "
          f"{'REJECT H0' if p<0.05 else 'fail to reject H0'}")
    return p


# ══════════════════════════════════════════════════════════════════
# 6.  TASK-SPECIFIC ANALYSIS
#     The analyses that are UNIQUE to the SETask level
#     (not possible at SEActivity level)
# ══════════════════════════════════════════════════════════════════

def task_co_clustering_matrix(partition: dict,
                               task_labels: dict,
                               task_meta: dict,
                               node_order: list) -> pd.DataFrame:
    """
    For every pair of SETasks, compute the fraction of nodes
    that have both tasks that land in the SAME community.
    
    High co-clustering = tasks are treated similarly by the ecosystem.
    Low  co-clustering = tasks occupy distinct ecosystem niches.
    
    This is the key novel output at the SETask level.
    """
    # Group nodes by their task label
    task_nodes: dict[str, list] = defaultdict(list)
    for n in node_order:
        label = task_labels.get(n)
        if label and label != "ambiguous" and label in task_meta:
            task_nodes[label].append(n)

    tasks = sorted(task_nodes.keys())
    n_tasks = len(tasks)
    co_matrix = np.zeros((n_tasks, n_tasks))

    for i, t1 in enumerate(tasks):
        for j, t2 in enumerate(tasks):
            if i == j:
                co_matrix[i][j] = 1.0
                continue
            nodes1 = task_nodes[t1]
            nodes2 = task_nodes[t2]
            if not nodes1 or not nodes2:
                continue
            # Fraction of (node1, node2) pairs in the same community
            same = sum(
                1 for n1 in nodes1 for n2 in nodes2
                if partition.get(n1) == partition.get(n2)
            )
            total = len(nodes1) * len(nodes2)
            co_matrix[i][j] = same / total if total > 0 else 0

    task_labels_list = [task_meta[t]["label"] for t in tasks]
    df = pd.DataFrame(co_matrix, index=task_labels_list,
                      columns=task_labels_list)
    return df


def community_task_profile(partition: dict,
                            task_labels: dict,
                            task_meta: dict,
                            node_order: list,
                            top_n: int = 5) -> pd.DataFrame:
    """
    For each detected community: which SETasks dominate it?
    What fraction of the community belongs to each task?
    What SEActivity (parent) do those tasks belong to?

    This tells you WHAT each community represents at the task level.
    """
    comm_task_counts: dict[int, Counter] = defaultdict(Counter)
    for n in node_order:
        cid   = partition.get(n, -1)
        label = task_labels.get(n)
        if label and label != "ambiguous" and label in task_meta:
            comm_task_counts[cid][label] += 1

    rows = []
    for cid, task_counts in sorted(comm_task_counts.items()):
        total   = sum(task_counts.values())
        top     = task_counts.most_common(top_n)
        dom_task = top[0][0] if top else "none"
        purity   = top[0][1] / total if top else 0

        # Map top tasks back to their SEActivity (parent stage)
        activities = Counter(
            task_meta.get(tid, {}).get("activity", "unknown")
            for tid, _ in top
        )
        dom_activity = activities.most_common(1)[0][0]

        rows.append({
            "community":      cid,
            "size":           total,
            "dom_task":       task_meta.get(dom_task, {}).get("label", dom_task),
            "dom_activity":   dom_activity,
            "purity":         round(purity, 3),
            "top_tasks":      [task_meta.get(t,{}).get("label",t)
                                for t,_ in top],
            "top_counts":     [c for _,c in top],
        })

    df = pd.DataFrame(rows).sort_values("purity", ascending=False)
    return df


def tasks_that_never_co_cluster(co_matrix: pd.DataFrame,
                                 threshold: float = 0.1) -> pd.DataFrame:
    """
    Find SETask pairs with near-zero co-clustering score.
    These tasks are structurally isolated from each other in the
    ecosystem — even though the SDLC taxonomy might group them.
    This is a novel empirical finding.
    """
    rows = []
    tasks = list(co_matrix.index)
    for i, t1 in enumerate(tasks):
        for j, t2 in enumerate(tasks):
            if j <= i:
                continue
            score = co_matrix.loc[t1, t2]
            if score < threshold:
                rows.append({
                    "task_1": t1,
                    "task_2": t2,
                    "co_cluster_score": round(score, 4),
                })
    df = (pd.DataFrame(rows)
            .sort_values("co_cluster_score")
            .reset_index(drop=True))
    print(f"\nTask pairs with low co-clustering (< {threshold}): {len(df)}")
    return df


def tasks_that_always_co_cluster(co_matrix: pd.DataFrame,
                                  threshold: float = 0.7) -> pd.DataFrame:
    """
    Find SETask pairs with high co-clustering.
    These tasks are treated as equivalent by the ecosystem
    even if the taxonomy separates them — suggests taxonomy refinement.
    """
    rows = []
    tasks = list(co_matrix.index)
    for i, t1 in enumerate(tasks):
        for j, t2 in enumerate(tasks):
            if j <= i:
                continue
            score = co_matrix.loc[t1, t2]
            if score >= threshold:
                rows.append({
                    "task_1": t1,
                    "task_2": t2,
                    "co_cluster_score": round(score, 4),
                })
    df = (pd.DataFrame(rows)
            .sort_values("co_cluster_score", ascending=False)
            .reset_index(drop=True))
    print(f"\nTask pairs with high co-clustering (≥ {threshold}): {len(df)}")
    if not df.empty:
        print("These tasks may be candidates for merging in a revised taxonomy:")
        print(df.head(10).to_string(index=False))
    return df


def cross_activity_co_clustering(co_matrix: pd.DataFrame,
                                  task_meta: dict) -> pd.DataFrame:
    """
    Aggregate co-clustering scores by SEActivity pair.
    Answers: "Do tasks from the same SDLC activity cluster more than
              tasks from different activities?"
    
    If within-activity co-clustering >> cross-activity:
        → communities align with SDLC activities (validates taxonomy)
    If similar:
        → communities cut across SDLC boundaries (novel finding)
    """
    # Map task label → activity
    label_to_activity = {}
    for tid, meta in task_meta.items():
        label_to_activity[meta["label"]] = meta.get("activity", "unknown")

    within, across = [], []
    tasks = list(co_matrix.index)
    for i, t1 in enumerate(tasks):
        for j, t2 in enumerate(tasks):
            if j <= i:
                continue
            score = co_matrix.loc[t1, t2]
            a1 = label_to_activity.get(t1, "?")
            a2 = label_to_activity.get(t2, "?")
            if a1 == a2:
                within.append(score)
            else:
                across.append(score)

    print(f"\n=== Cross-activity co-clustering analysis ===")
    print(f"Within same SEActivity:    mean={np.mean(within):.4f}  "
          f"median={np.median(within):.4f}  n={len(within)}")
    print(f"Across different activity: mean={np.mean(across):.4f}  "
          f"median={np.median(across):.4f}  n={len(across)}")

    # Activity-level aggregation
    activity_matrix: dict[tuple, list] = defaultdict(list)
    for i, t1 in enumerate(tasks):
        for j, t2 in enumerate(tasks):
            if j <= i:
                continue
            a1 = label_to_activity.get(t1, "?")
            a2 = label_to_activity.get(t2, "?")
            activity_matrix[(a1, a2)].append(co_matrix.loc[t1, t2])

    agg_rows = []
    for (a1, a2), scores in activity_matrix.items():
        agg_rows.append({
            "activity_1": a1,
            "activity_2": a2,
            "mean_co_cluster": round(np.mean(scores), 4),
            "n_pairs": len(scores),
            "type": "within" if a1 == a2 else "cross",
        })
    df = (pd.DataFrame(agg_rows)
            .sort_values("mean_co_cluster", ascending=False))
    print("\n" + df.to_string(index=False))
    return df


# ══════════════════════════════════════════════════════════════════
# 7.  TWO-LEVEL ANALYSIS
#     SETask communities → how do they map to SEActivity?
#     This bridges the two levels of the analysis.
# ══════════════════════════════════════════════════════════════════

def two_level_analysis(partition: dict,
                        task_labels: dict,
                        task_meta: dict,
                        node_order: list) -> pd.DataFrame:
    """
    For each community:
      1. What SETasks dominate it?
      2. What SEActivity do those tasks belong to?
      3. Is the community 'pure' at the activity level even if mixed at task level?

    This shows whether communities that are mixed at the task level
    are still coherent at the activity level.
    """
    comm_activity: dict[int, Counter] = defaultdict(Counter)
    comm_task:     dict[int, Counter] = defaultdict(Counter)

    for n in node_order:
        cid   = partition.get(n, -1)
        label = task_labels.get(n)
        if not label or label == "ambiguous":
            continue
        meta = task_meta.get(label, {})
        if meta:
            comm_task[cid][meta.get("label", label)] += 1
            comm_activity[cid][meta.get("activity", "unknown")] += 1

    rows = []
    for cid in sorted(set(comm_task) | set(comm_activity)):
        tc = comm_task.get(cid, Counter())
        ac = comm_activity.get(cid, Counter())
        total = sum(tc.values())
        if total == 0:
            continue

        dom_task     = tc.most_common(1)[0][0] if tc else "none"
        task_purity  = tc.most_common(1)[0][1] / total if tc else 0
        dom_activity = ac.most_common(1)[0][0] if ac else "none"
        act_purity   = ac.most_common(1)[0][1] / total if ac else 0

        rows.append({
            "community":        cid,
            "size":             total,
            "dom_task":         dom_task,
            "task_purity":      round(task_purity, 3),
            "dom_activity":     dom_activity,
            "activity_purity":  round(act_purity, 3),
            "task_mixed_act_pure": (task_purity < 0.5 and act_purity > 0.7),
        })

    df = pd.DataFrame(rows).sort_values("activity_purity", ascending=False)
    mixed_but_pure = df["task_mixed_act_pure"].sum()
    print(f"\n=== Two-level analysis ===")
    print(f"Communities pure at task level     (purity≥0.7): "
          f"{(df['task_purity']>=0.7).sum()}")
    print(f"Communities pure at activity level (purity≥0.7): "
          f"{(df['activity_purity']>=0.7).sum()}")
    print(f"Mixed at task, pure at activity                : {mixed_but_pure}")
    print("\n(These communities are the most interesting for the paper —")
    print(" they show tasks the graph groups that the SDLC separates.)")
    return df


# ══════════════════════════════════════════════════════════════════
# 8.  VISUALISATIONS
# ══════════════════════════════════════════════════════════════════

def plot_task_co_cluster_heatmap(co_matrix: pd.DataFrame,
                                  task_meta: dict,
                                  out: str = "task_co_cluster.png"):
    """
    Heatmap of task co-clustering, with tasks grouped by SEActivity.
    This is the signature figure for the SETask-level analysis.
    """
    # Sort tasks by activity for visual grouping
    label_to_activity = {
        meta["label"]: meta.get("activity", "unknown")
        for meta in task_meta.values()
    }
    tasks_sorted = sorted(
        co_matrix.index,
        key=lambda t: (label_to_activity.get(t, "z"), t)
    )
    co_sorted = co_matrix.loc[tasks_sorted, tasks_sorted]

    fig, ax = plt.subplots(figsize=(max(12, len(tasks_sorted)//2),
                                     max(10, len(tasks_sorted)//2)))
    sns.heatmap(co_sorted, ax=ax, cmap="Blues", vmin=0, vmax=1,
                linewidths=0.3, linecolor="white",
                xticklabels=True, yticklabels=True)
    ax.set_title("SETask co-clustering matrix\n"
                 "(fraction of nodes from each task pair in same community)",
                 fontsize=12)
    ax.tick_params(axis="both", labelsize=7)
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.show()


def plot_community_task_bars(profile_df: pd.DataFrame,
                              out: str = "community_task_profile.png"):
    """
    For each community, bar chart of its dominant task.
    Color-coded by SEActivity.
    """
    activity_colors = {
        "software_implementation":      "#185FA5",
        "software_maintenance":         "#1D9E75",
        "software_quality_assurance":   "#D85A30",
        "software_design":              "#7F77DD",
        "requirements_engineering":     "#BA7517",
    }
    top20 = profile_df.head(20)
    colors = [activity_colors.get(r["dom_activity"], "#888780")
              for _, r in top20.iterrows()]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(
        [f"C{r['community']}: {r['dom_task'][:30]}"
         for _, r in top20.iterrows()],
        top20["purity"].values,
        color=colors, edgecolor="white"
    )
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.set_xlabel("Community purity (dominant SETask fraction)")
    ax.set_title("Top 20 communities by SETask purity")
    ax.set_xlim(0, 1.15)
    ax.invert_yaxis()

    # Legend
    for act, col in activity_colors.items():
        ax.bar(0, 0, color=col, label=act.replace("_", " "))
    ax.legend(loc="lower right", fontsize=8, title="SEActivity")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.show()
def preview_written_communities(property_name: str = "artifactCommunity", limit: int = 20):
    rows = q(f"""
        MATCH (n)
        WHERE exists(n.{property_name})
        RETURN n.id AS id, labels(n) AS labels, n.name AS name, n.{property_name} AS community
        ORDER BY community, id
        LIMIT $limit
    """, {"limit": limit})

    df = pd.DataFrame(rows)
    print(f"\nPreview of stored {property_name}:")
    if df.empty:
        print("No rows found.")
    else:
        print(df.to_string(index=False))
    return df

def plot_two_level_summary(two_level_df: pd.DataFrame,
                            out: str = "two_level.png"):
    """
    Scatter: task_purity vs activity_purity per community.
    Top-right = pure at both levels.
    Bottom-right = pure at activity, mixed at task = most interesting.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        two_level_df["task_purity"],
        two_level_df["activity_purity"],
        c=two_level_df["size"], cmap="Blues",
        s=60, alpha=0.8, edgecolors="none"
    )
    ax.axhline(0.7, color="#B4B2A9", lw=1, linestyle="--")
    ax.axvline(0.7, color="#B4B2A9", lw=1, linestyle="--")
    ax.set_xlabel("Community purity at SETask level")
    ax.set_ylabel("Community purity at SEActivity level")
    ax.set_title("Two-level purity: SETask vs SEActivity")
    plt.colorbar(scatter, ax=ax, label="Community size")

    # Annotate the interesting quadrant
    ax.text(0.05, 0.95, "Mixed at task,\npure at activity\n(taxonomy over-splits)",
            transform=ax.transAxes, fontsize=8,
            color="#185FA5", va="top")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.show()


# ══════════════════════════════════════════════════════════════════
# 9.  FULL PIPELINE
# ══════════════════════════════════════════════════════════════════

def run_task_level_pipeline(output_dir: str = "results_task_level",
                             louvain_resolution: float = None,
                             min_models: int = MIN_MODELS_PER_TASK):
    import os; os.makedirs(output_dir, exist_ok=True)

    # ── 1. Explore tasks ─────────────────────────────────────────
    print("=" * 60)
    print("STEP 1: Exploring SETask landscape")
    print("=" * 60)
    task_explore = explore_setasks()
    task_explore.to_csv(f"{output_dir}/setask_landscape.csv", index=False)

    # ── 2. Derive SETask labels ──────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 2: Deriving SETask labels")
    print("=" * 60)
    task_labels_map, task_meta = derive_task_labels(min_models=min_models)

    eligible_count = len({v for v in task_labels_map.values()
                          if v not in ("ambiguous",)
                          and v in task_meta})
    print(f"Eligible tasks with labeled nodes: {eligible_count}")

    # ── 3. Pull subgraph ─────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 3: Building subgraph")
    print("=" * 60)
    G   = pull_subgraph_for_tasks()
    G_u = to_undirected(G)

    # Attach SETask labels to nodes
    for nid in G_u.nodes:
        G_u.nodes[nid]["task_label"] = task_labels_map.get(nid, "unlabeled")

    # Prepare labeled node subset
    node_order = list(G_u.nodes())
    all_labels = [G_u.nodes[n]["task_label"] for n in node_order]
    valid      = [(n, l) for n, l in zip(node_order, all_labels)
                  if l not in ("unlabeled", "ambiguous")
                  and l in task_meta]
    nodes_v    = [n for n, _ in valid]
    labels_v   = [l for _, l in valid]
    print(f"Valid labeled nodes: {len(nodes_v)}")
    print(f"Unique tasks covered: {len(set(labels_v))}")

    # ── 4. Resolution sweep ──────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 4: Resolution sweep (targeting k ≈ eligible task count)")
    print("=" * 60)
    sens_df = resolution_sweep_for_tasks(
        G_u, nodes_v, labels_v, n_tasks=eligible_count)
    sens_df.to_csv(f"{output_dir}/resolution_sweep.csv", index=False)

    if louvain_resolution is None:
        # Use the γ with highest NMI
        louvain_resolution = float(
            sens_df.loc[sens_df["NMI"].idxmax(), "gamma"])
        print(f"Auto-selected γ = {louvain_resolution}")

    # ── 5. Community detection ───────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 5: Community detection")
    print("=" * 60)
    lov = run_louvain(G_u, resolution=louvain_resolution, n_runs=30)
    lei = run_leiden(G_u)

    lov_comm = [lov["partition"].get(n, -1) for n in nodes_v]
    lei_comm = [lei["partition"].get(n, -1) for n in nodes_v]
    # ── 5b. Write artifact communities back to Neo4j ─────────────
    
    write_artifact_communities_with_metadata(
        lov["partition"],
        algorithm="Louvain",
        resolution=louvain_resolution,
        property_name="artifactCommunity",
        clear_first=True,
    )
    # Optional: also store Leiden separately
    write_artifact_communities_with_metadata(
        lei["partition"],
        algorithm="Leiden",
        resolution=None,
        property_name="artifactCommunityLeiden",
        clear_first=True,
        batch_size=1000,
    )

    preview_written_communities("artifactCommunity", limit=20)

    # ── 6. Alignment metrics ─────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 6: Alignment metrics (SETask-level ground truth)")
    print("=" * 60)
    m_lov = alignment_metrics(labels_v, lov_comm, "Louvain")
    m_lei = alignment_metrics(labels_v, lei_comm, "Leiden")
    pd.DataFrame([m_lov, m_lei]).to_csv(
        f"{output_dir}/alignment_metrics.csv", index=False)

    # ── 7. Permutation tests ─────────────────────────────────────
    p_lov = permutation_test(labels_v, lov_comm, n=1000)
    p_lei = permutation_test(labels_v, lei_comm, n=1000)

    # ── 8. Task-specific analyses ─────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 7: Task-specific analyses")
    print("=" * 60)

    co_matrix = task_co_clustering_matrix(
        lov["partition"], task_labels_map, task_meta, nodes_v)
    co_matrix.to_csv(f"{output_dir}/task_co_cluster_matrix.csv")

    always_together = tasks_that_always_co_cluster(co_matrix, threshold=0.7)
    always_together.to_csv(
        f"{output_dir}/tasks_always_co_cluster.csv", index=False)

    never_together = tasks_that_never_co_cluster(co_matrix, threshold=0.1)
    never_together.to_csv(
        f"{output_dir}/tasks_never_co_cluster.csv", index=False)

    cross_act = cross_activity_co_clustering(co_matrix, task_meta)
    cross_act.to_csv(
        f"{output_dir}/cross_activity_co_cluster.csv", index=False)

    profile = community_task_profile(
        lov["partition"], task_labels_map, task_meta, nodes_v)
    profile.to_csv(f"{output_dir}/community_task_profile.csv", index=False)

    two_lvl = two_level_analysis(
        lov["partition"], task_labels_map, task_meta, nodes_v)
    two_lvl.to_csv(f"{output_dir}/two_level_analysis.csv", index=False)

    # ── 9. Plots ─────────────────────────────────────────────────
    plot_task_co_cluster_heatmap(
        co_matrix, task_meta,
        f"{output_dir}/task_co_cluster_heatmap.png")
    plot_community_task_bars(
        profile, f"{output_dir}/community_task_profile.png")
    plot_two_level_summary(
        two_lvl, f"{output_dir}/two_level_purity.png")

    print(f"\n✓ Done. Outputs in: {output_dir}/")
    return {
        "louvain": m_lov, "leiden": m_lei,
        "co_matrix": co_matrix,
        "always_together": always_together,
        "never_together": never_together,
        "two_level": two_lvl,
    }


# ══════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # First explore what tasks you have
    task_df = explore_setasks()

    # Then run the full analysis
    results = run_task_level_pipeline(
        output_dir         = "hfsekg_task_level",
        louvain_resolution = None,   # auto-select from sweep
        min_models         = 5,      # minimum models per task
    )
    driver.close()