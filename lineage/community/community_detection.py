"""
HFSEKG Community Detection — Graph-Derived Ground Truth
=========================================================
NO dependency on seTaskGroups or seTaskCluster (stale properties).

Ground truth SDLC labels are derived entirely from the graph:

  PRIMARY (direct):
    (Model|SEModel|Ancestor|Descendant)
        -[:SUITABLE_FOR]-> (SETask)
        -[:USED_FOR]->     (SEActivity)   ← 5 SDLC stages

  PROPAGATED (1-hop, for artifacts with no direct link):
    Dataset   ← models that TRAINED_ON it
    Benchmark ← models that EVALUATED_ON it
    Paper     ← models/datasets that CITES it
    Space     ← models it USES_MODEL
    Ancestor  ← descendant models IS_FINETUNED_FROM / IS_ADAPTER_OF it
    Descendant← ancestor it IS_FINETUNED_FROM from

  Multi-label resolution: majority vote over all incoming labels.
  If tie → label = "ambiguous" (treated as unlabeled in metrics).

SDLC stages (SEActivity nodes, 5 total):
  requirements_engineering | software_design |
  software_implementation  | software_maintenance |
  software_quality_assurance

install:
  pip install neo4j networkx python-louvain leidenalg igraph
              pandas numpy matplotlib seaborn scikit-learn scipy
"""

import random
from collections import Counter, defaultdict

import igraph as ig
import leidenalg
import community as community_louvain
import networkx as nx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from neo4j import GraphDatabase
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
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
NEO4J_PASSWORD = "01234567"      # ← change this

# Edge weights for community detection
# (social edges excluded entirely)
EDGE_WEIGHTS = {
    "IS_FINETUNED_FROM":  1.0,
    "TRAINED_ON":         0.95,
    "EVALUATED_ON":       0.9,
    "SUITABLE_FOR":       0.9,
    "USED_FOR":           0.85,
    "IS_ADAPTER_OF":      0.8,
    "IS_MERGE_OF":        0.8,
    "IS_QUANTIZED_FROM":  0.75,
    "CITES":              0.65,
    "CONTAINS":           0.6,
    "USES_MODEL":         0.6,
    "USES_DATASET":       0.6,
    "DEFINED_FOR":        0.5,
    "RELATED_SPACE":      0.4,
    "PUBLISHED":          0.3,
}

# These are NEVER used as edges — pure social noise
EXCLUDED_RELS = {"FOLLOWS", "LIKES", "AFFILIATED_WITH", "OWNED_BY"}


# ══════════════════════════════════════════════════════════════════
# 0.  CONNECTION HELPER
# ══════════════════════════════════════════════════════════════════

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


def q(cypher: str, params: dict = None) -> list[dict]:
    with driver.session() as s:
        return [dict(r) for r in s.run(cypher, params or {})]


# ══════════════════════════════════════════════════════════════════
# 1.  DERIVE GROUND-TRUTH SDLC LABELS FROM THE GRAPH
#     Pure graph traversal — zero reliance on stored properties
# ══════════════════════════════════════════════════════════════════

def derive_sdlc_labels() -> dict[str, str]:
    """
    Returns {node_id: sdlc_stage} for every artifact that can be
    labeled — directly or by 1-hop propagation.

    Step 1: Direct labels via SUITABLE_FOR → USED_FOR chain.
    Step 2: Propagate to Dataset, Benchmark, Paper, Space,
            SEModelAncestor, SEModelDescendant.
    Step 3: Majority vote for multi-label nodes; ties → "ambiguous".
    """

    label_votes: dict[str, list[str]] = defaultdict(list)

    # ── Step 1: Direct model labels ──────────────────────────────
    print("Step 1: Deriving direct model labels via SUITABLE_FOR …")
    direct = q("""
        MATCH (m)-[:SUITABLE_FOR]->(t:SETask)-[:USED_FOR]->(a:SEActivity)
        WHERE m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant
        RETURN m.id AS model_id, a.label AS sdlc_stage
    """)
    for r in direct:
        if r["model_id"] and r["sdlc_stage"]:
            label_votes[r["model_id"]].append(r["sdlc_stage"])
    directly_labeled = len(label_votes)
    print(f"  → {directly_labeled} models directly labeled")

    # ── Step 2a: Propagate to Dataset ────────────────────────────
    print("Step 2a: Propagating to Dataset nodes …")
    ds_prop = q("""
        MATCH (m)-[:SUITABLE_FOR]->(t:SETask)-[:USED_FOR]->(a:SEActivity)
        MATCH (m)-[:TRAINED_ON]->(d:Dataset)
        WHERE m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant
        RETURN d.id AS node_id, a.label AS sdlc_stage
    """)
    for r in ds_prop:
        if r["node_id"] and r["sdlc_stage"]:
            label_votes[r["node_id"]].append(r["sdlc_stage"])
    print(f"  → {len(set(r['node_id'] for r in ds_prop))} dataset nodes "
          f"received votes")

    # ── Step 2b: Propagate to Benchmark ──────────────────────────
    print("Step 2b: Propagating to Benchmark nodes …")
    bm_prop = q("""
        MATCH (m)-[:SUITABLE_FOR]->(t:SETask)-[:USED_FOR]->(a:SEActivity)
        MATCH (m)-[:EVALUATED_ON]->(b:Benchmark)
        WHERE m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant
        RETURN b.id AS node_id, a.label AS sdlc_stage
    """)
    for r in bm_prop:
        if r["node_id"] and r["sdlc_stage"]:
            label_votes[r["node_id"]].append(r["sdlc_stage"])
    print(f"  → {len(set(r['node_id'] for r in bm_prop))} benchmark nodes "
          f"received votes")

    # ── Step 2c: Propagate to Paper ──────────────────────────────
    print("Step 2c: Propagating to Paper nodes …")
    paper_prop = q("""
        MATCH (m)-[:SUITABLE_FOR]->(t:SETask)-[:USED_FOR]->(a:SEActivity)
        MATCH (m)-[:CITES]->(p:Paper)
        WHERE m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant
        RETURN p.id AS node_id, a.label AS sdlc_stage
    """)
    for r in paper_prop:
        if r["node_id"] and r["sdlc_stage"]:
            label_votes[r["node_id"]].append(r["sdlc_stage"])
    print(f"  → {len(set(r['node_id'] for r in paper_prop))} paper nodes "
          f"received votes")

    # ── Step 2d: Propagate to Space ──────────────────────────────
    print("Step 2d: Propagating to Space nodes …")
    space_prop = q("""
        MATCH (m)-[:SUITABLE_FOR]->(t:SETask)-[:USED_FOR]->(a:SEActivity)
        MATCH (s:Space)-[:USES_MODEL]->(m)
        WHERE m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant
        RETURN s.id AS node_id, a.label AS sdlc_stage
    """)
    for r in space_prop:
        if r["node_id"] and r["sdlc_stage"]:
            label_votes[r["node_id"]].append(r["sdlc_stage"])
    print(f"  → {len(set(r['node_id'] for r in space_prop))} space nodes "
          f"received votes")

    # ── Step 2e: Propagate to SEModelAncestor ────────────────────
    # An ancestor gets the label of the SE models it spawned
    print("Step 2e: Propagating to SEModelAncestor nodes …")
    anc_prop = q("""
        MATCH (m)-[:SUITABLE_FOR]->(t:SETask)-[:USED_FOR]->(a:SEActivity)
        MATCH (m)-[:IS_FINETUNED_FROM|IS_ADAPTER_OF]->(anc)
        WHERE (m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant)
          AND (anc:SEModelAncestor OR anc:Model)
        RETURN anc.id AS node_id, a.label AS sdlc_stage
    """)
    for r in anc_prop:
        if r["node_id"] and r["sdlc_stage"]:
            label_votes[r["node_id"]].append(r["sdlc_stage"])
    print(f"  → {len(set(r['node_id'] for r in anc_prop))} ancestor nodes "
          f"received votes")

    # ── Step 2f: Propagate to SEModelDescendant ──────────────────
    # A descendant gets the label of the labeled model it was derived from
    print("Step 2f: Propagating to SEModelDescendant nodes …")
    desc_prop = q("""
        MATCH (m)-[:SUITABLE_FOR]->(t:SETask)-[:USED_FOR]->(a:SEActivity)
        MATCH (desc)-[:IS_FINETUNED_FROM|IS_QUANTIZED_FROM]->(m)
        WHERE (m:SEModel OR m:SEModelAncestor)
          AND desc:SEModelDescendant
        RETURN desc.id AS node_id, a.label AS sdlc_stage
    """)
    for r in desc_prop:
        if r["node_id"] and r["sdlc_stage"]:
            label_votes[r["node_id"]].append(r["sdlc_stage"])
    print(f"  → {len(set(r['node_id'] for r in desc_prop))} descendant nodes "
          f"received votes")

    # ── Step 2g: SETask and SEActivity get their own labels ───────
    task_labels = q("""
        MATCH (t:SETask)-[:USED_FOR]->(a:SEActivity)
        RETURN t.id AS node_id, a.label AS sdlc_stage
    """)
    for r in task_labels:
        label_votes[r["node_id"]] = [r["sdlc_stage"]]

    activity_labels = q("MATCH (a:SEActivity) RETURN a.id AS node_id, a.label AS sdlc_stage")
    for r in activity_labels:
        label_votes[r["node_id"]] = [r["sdlc_stage"]]

    # ── Step 3: Majority vote ─────────────────────────────────────
    print("\nStep 3: Resolving multi-label votes …")
    final_labels: dict[str, str] = {}
    ambiguous_count = 0
    for node_id, votes in label_votes.items():
        counts = Counter(votes)
        top    = counts.most_common(2)
        if len(top) >= 2 and top[0][1] == top[1][1]:
            final_labels[node_id] = "ambiguous"
            ambiguous_count += 1
        else:
            final_labels[node_id] = top[0][0]

    # Summary
    stage_dist = Counter(final_labels.values())
    print(f"\n=== Derived label distribution ===")
    print(f"  Total labeled nodes : {len(final_labels)}")
    print(f"  Ambiguous (tie)     : {ambiguous_count}")
    for stage, cnt in sorted(stage_dist.items()):
        print(f"  {stage:<40}: {cnt}")

    return final_labels


def label_coverage_report(sdlc_labels: dict[str, str],
                           G: nx.DiGraph) -> pd.DataFrame:
    """
    Report how many nodes of each type got a label vs. stayed unlabeled.
    Helps assess the quality of label propagation.
    """
    rows = []
    ntype_total   = Counter()
    ntype_labeled = Counter()
    for nid, data in G.nodes(data=True):
        nt = data.get("node_type", "unknown")
        ntype_total[nt] += 1
        if sdlc_labels.get(nid, "unlabeled") not in ("unlabeled", "ambiguous"):
            ntype_labeled[nt] += 1

    for nt in ntype_total:
        total   = ntype_total[nt]
        labeled = ntype_labeled[nt]
        rows.append({
            "node_type":        nt,
            "total":            total,
            "labeled":          labeled,
            "coverage_pct":     round(100 * labeled / total, 1) if total else 0,
        })
    df = pd.DataFrame(rows).sort_values("coverage_pct", ascending=False)
    print("\n=== Label coverage per node type ===")
    print(df.to_string(index=False))
    return df


# ══════════════════════════════════════════════════════════════════
# 2.  PULL SUBGRAPH FROM NEO4J
# ══════════════════════════════════════════════════════════════════

def pull_subgraph() -> nx.DiGraph:
    """
    Pull SE-relevant nodes and edges into NetworkX.
    No seTaskGroups / seTaskCluster used anywhere.
    """
    G = nx.DiGraph()

    # ── Nodes ─────────────────────────────────────────────────────

    # SE Models (all three subtypes)
    print("Pulling model nodes …")
    for r in q("""
        MATCH (m)
        WHERE m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant
        RETURN m.id AS id, labels(m) AS lbls,
               m.name AS name, m.description AS description,
               m.downloads AS downloads, m.likes AS likes,
               m.pipeline_tag AS pipeline_tag,
               m.library_name AS library_name,
               m.createdAt AS createdAt, m.license AS license,
               m.author AS author
    """):
        lbls = r.get("lbls") or []
        nt = ("SEModelAncestor"   if "SEModelAncestor"   in lbls else
              "SEModelDescendant" if "SEModelDescendant" in lbls else "SEModel")
        G.add_node(r["id"], node_type=nt,
                   name=r["name"] or "",
                   description=r["description"] or "",
                   downloads=r["downloads"] or 0,
                   likes=r["likes"] or 0,
                   pipeline_tag=r["pipeline_tag"] or "",
                   card_text=" ".join(filter(None, [
                       r["description"], r["pipeline_tag"],
                       r["library_name"], r["author"],
                   ])))

    # Datasets
    print("Pulling dataset nodes …")
    for r in q("""
        MATCH (d:Dataset)
        RETURN d.id AS id, d.name AS name,
               d.description AS description,
               d.downloads AS downloads, d.likes AS likes
    """):
        G.add_node(r["id"], node_type="Dataset",
                   name=r["name"] or "",
                   description=r["description"] or "",
                   downloads=r["downloads"] or 0,
                   likes=r["likes"] or 0,
                   card_text=r["description"] or "")

    # Benchmarks
    print("Pulling benchmark nodes …")
    for r in q("""
        MATCH (b:Benchmark)
        RETURN b.id AS id, b.name AS name, b.language AS language
    """):
        G.add_node(r["id"], node_type="Benchmark",
                   name=r["name"] or "", description=r["language"] or "",
                   downloads=0, likes=0,
                   card_text=r["name"] or "")

    # Papers
    print("Pulling paper nodes …")
    for r in q("""
        MATCH (p:Paper)
        RETURN p.id AS id, p.title AS title,
               p.summary AS summary, p.upvotes AS upvotes
    """):
        G.add_node(r["id"], node_type="Paper",
                   name=r["title"] or "",
                   description=r["summary"] or "",
                   downloads=0, likes=r["upvotes"] or 0,
                   card_text=" ".join(filter(None,
                                [r["title"], r["summary"]])))

    # SETask + SEActivity (taxonomy backbone nodes)
    print("Pulling SETask / SEActivity nodes …")
    for r in q("""
        MATCH (t:SETask)-[:USED_FOR]->(a:SEActivity)
        RETURN t.id AS tid, t.label AS tlabel, t.description AS tdesc,
               a.id AS aid, a.label AS alabel
    """):
        G.add_node(r["tid"], node_type="SETask",
                   name=r["tlabel"] or "", description=r["tdesc"] or "",
                   downloads=0, likes=0, card_text=r["tlabel"] or "")
        G.add_node(r["aid"], node_type="SEActivity",
                   name=r["alabel"] or "", description="",
                   downloads=0, likes=0, card_text=r["alabel"] or "")

    print(f"Total nodes pulled: {G.number_of_nodes()}")

    # ── Edges ─────────────────────────────────────────────────────

    edge_queries = {
        "IS_FINETUNED_FROM": """
            MATCH (a)-[r:IS_FINETUNED_FROM]->(b)
            WHERE (a:SEModel OR a:SEModelAncestor OR a:SEModelDescendant)
            RETURN a.id AS src, b.id AS dst,
                   r.confidence AS conf, r.evidence AS ev
        """,
        "IS_ADAPTER_OF": """
            MATCH (a)-[r:IS_ADAPTER_OF]->(b)
            WHERE (a:SEModel OR a:SEModelAncestor OR a:SEModelDescendant)
            RETURN a.id AS src, b.id AS dst,
                   r.confidence AS conf, r.evidence AS ev
        """,
        "IS_MERGE_OF": """
            MATCH (a)-[r:IS_MERGE_OF]->(b)
            WHERE (a:SEModel OR a:SEModelAncestor OR a:SEModelDescendant)
            RETURN a.id AS src, b.id AS dst,
                   r.confidence AS conf, r.evidence AS ev
        """,
        "IS_QUANTIZED_FROM": """
            MATCH (a)-[r:IS_QUANTIZED_FROM]->(b)
            WHERE (a:SEModel OR a:SEModelAncestor OR a:SEModelDescendant)
            RETURN a.id AS src, b.id AS dst,
                   r.confidence AS conf, r.evidence AS ev
        """,
        "TRAINED_ON": """
            MATCH (m)-[:TRAINED_ON]->(d:Dataset)
            WHERE (m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant)
            RETURN m.id AS src, d.id AS dst,
                   null AS conf, null AS ev
        """,
        "EVALUATED_ON": """
            MATCH (m)-[r:EVALUATED_ON]->(b:Benchmark)
            WHERE (m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant)
            RETURN m.id AS src, b.id AS dst,
                   r.metric AS conf, toString(r.score) AS ev
        """,
        "SUITABLE_FOR": """
            MATCH (m)-[r:SUITABLE_FOR]->(t:SETask)
            WHERE (m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant)
            RETURN m.id AS src, t.id AS dst,
                   r.reasoning AS conf, null AS ev
        """,
        "USED_FOR": """
            MATCH (t:SETask)-[:USED_FOR]->(a:SEActivity)
            RETURN t.id AS src, a.id AS dst,
                   null AS conf, null AS ev
        """,
        "CITES": """
            MATCH (m)-[:CITES]->(p:Paper)
            WHERE (m:SEModel OR m:SEModelAncestor
                   OR m:SEModelDescendant OR m:Dataset)
            RETURN m.id AS src, p.id AS dst,
                   null AS conf, null AS ev
        """,
        "USES_MODEL": """
            MATCH (s:Space)-[:USES_MODEL]->(m)
            WHERE (m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant)
            RETURN s.id AS src, m.id AS dst,
                   null AS conf, null AS ev
        """,
    }

    print("\nPulling edges …")
    for rel, cypher in edge_queries.items():
        records, added = q(cypher), 0
        for r in records:
            if r["src"] in G.nodes and r["dst"] in G.nodes:
                G.add_edge(r["src"], r["dst"],
                           relation=rel,
                           weight=EDGE_WEIGHTS.get(rel, 0.5),
                           confidence=r.get("conf") or "",
                           evidence=r.get("ev") or "")
                added += 1
        print(f"  {rel:<25}: {added:6d} edges")

    print(f"\nFinal graph: {G.number_of_nodes()} nodes, "
          f"{G.number_of_edges()} edges")
    return G


def attach_labels(G: nx.DiGraph,
                  sdlc_labels: dict[str, str]) -> nx.DiGraph:
    """Attach derived SDLC labels to graph nodes in-place."""
    for nid in G.nodes:
        G.nodes[nid]["sdlc_stage"] = sdlc_labels.get(nid, "unlabeled")
    labeled = sum(1 for _, d in G.nodes(data=True)
                  if d["sdlc_stage"] not in ("unlabeled", "ambiguous"))
    print(f"Labels attached: {labeled} / {G.number_of_nodes()} nodes labeled")
    return G


def to_undirected(G: nx.DiGraph) -> nx.Graph:
    """Symmetrize; keep max weight per pair."""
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
    print(f"Undirected: {G_u.number_of_nodes()} nodes, "
          f"{G_u.number_of_edges()} edges "
          f"({len(isolates)} isolates removed)")
    return G_u


# ══════════════════════════════════════════════════════════════════
# 3.  COMMUNITY DETECTION
# ══════════════════════════════════════════════════════════════════

def run_louvain(G_u: nx.Graph,
                resolution: float = 1.0,
                n_runs: int = 30) -> dict:
    best_part, best_Q = None, -1.0
    nodes = list(G_u.nodes())
    all_labels = []
    for _ in range(n_runs):
        part = community_louvain.best_partition(
            G_u, weight="weight", resolution=resolution)
        Q = community_louvain.modularity(part, G_u, weight="weight")
        all_labels.append([part[n] for n in nodes])
        if Q > best_Q:
            best_Q, best_part = Q, part
    mat  = np.array(all_labels)
    stab = float(np.mean([
        normalized_mutual_info_score(mat[i], mat[(i+1) % n_runs])
        for i in range(min(10, n_runs))
    ]))
    k = len(set(best_part.values()))
    print(f"\nLouvain | γ={resolution:.2f} | k={k} | "
          f"Q={best_Q:.4f} | stability NMI={stab:.3f}")
    return {"partition": best_part, "Q": best_Q,
            "k": k, "stability": stab, "algo": "Louvain"}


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


def resolution_sweep(G_u: nx.Graph,
                     node_order: list,
                     sdlc: list,
                     resolutions: list = None) -> pd.DataFrame:
    if resolutions is None:
        resolutions = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]
    rows = []
    for r in resolutions:
        part   = community_louvain.best_partition(
            G_u, weight="weight", resolution=r)
        labels = [part.get(n, -1) for n in node_order]
        Q      = community_louvain.modularity(part, G_u, weight="weight")
        nmi    = normalized_mutual_info_score(sdlc, labels)
        rows.append({"gamma": r, "k": len(set(labels)),
                     "Q": round(Q, 4), "NMI": round(nmi, 4)})
        print(f"  γ={r:.2f}  k={rows[-1]['k']:3d}  Q={Q:.4f}  NMI={nmi:.4f}")
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════
# 4.  ALIGNMENT METRICS
# ══════════════════════════════════════════════════════════════════

def alignment_metrics(sdlc: list, communities: list,
                      name: str = "") -> dict:
    le       = LabelEncoder()
    sdlc_enc = le.fit_transform(sdlc)
    nmi  = normalized_mutual_info_score(sdlc_enc, communities)
    ari  = adjusted_rand_score(sdlc_enc, communities)
    h, c, v  = homogeneity_completeness_v_measure(sdlc_enc, communities)
    ct       = pd.crosstab(pd.Series(sdlc, name="SDLC"),
                           pd.Series(communities, name="Community"))
    chi2, p, dof, _ = chi2_contingency(ct)
    m = {"algorithm": name,
         "NMI": round(nmi,4), "ARI": round(ari,4),
         "Homogeneity": round(h,4), "Completeness": round(c,4),
         "V_measure": round(v,4),
         "chi2_p": round(p,6), "dof": dof}
    print(f"\n{name}: NMI={nmi:.4f}  ARI={ari:.4f}  "
          f"H={h:.4f}  C={c:.4f}  V={v:.4f}  chi2_p={p:.4f}")
    return m


def permutation_test(sdlc: list, communities: list,
                     n: int = 1000) -> float:
    obs = normalized_mutual_info_score(sdlc, communities)
    arr = np.array(LabelEncoder().fit_transform(sdlc))
    null = []
    for _ in range(n):
        np.random.shuffle(arr)
        null.append(normalized_mutual_info_score(arr, communities))
    null = np.array(null)
    p    = float(np.mean(null >= obs))
    sig  = "*** significant" if p < 0.05 else "(not significant)"
    print(f"Permutation test (n={n}): "
          f"obs={obs:.4f}  null={null.mean():.4f}±{null.std():.4f}  "
          f"p={p:.4f} {sig}")
    return p


# ══════════════════════════════════════════════════════════════════
# 5.  BASELINES
#     Compared against graph-based communities.
#     NOTE: seTaskCluster / seTaskGroups intentionally absent.
# ══════════════════════════════════════════════════════════════════

def baseline_random(sdlc: list, k: int) -> float:
    nmis = [normalized_mutual_info_score(
                sdlc, [random.randint(0, k-1) for _ in sdlc])
            for _ in range(30)]
    v = float(np.mean(nmis))
    print(f"Random partition     NMI = {v:.4f}  (expected ~0)")
    return v


def baseline_kmeans_metadata(G: nx.DiGraph,
                              node_order: list,
                              sdlc: list,
                              k: int) -> float:
    """
    k-means on numeric node metadata only (no graph structure, no text).
    Features: downloads, likes, pipeline_tag (encoded).
    If graph NMI >> this → graph structure is genuinely informative.
    """
    le   = LabelEncoder()
    tags = le.fit_transform(
        [G.nodes[n].get("pipeline_tag", "") or "" for n in node_order])
    X = np.column_stack([
        [G.nodes[n].get("downloads", 0) for n in node_order],
        [G.nodes[n].get("likes",     0) for n in node_order],
        tags,
    ]).astype(float)
    X /= (X.max(axis=0) + 1e-9)
    km  = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
    nmi = normalized_mutual_info_score(sdlc, km.labels_)
    print(f"Metadata k-means     NMI = {nmi:.4f}  (no graph, no text)")
    return nmi


def baseline_kmeans_text(G: nx.DiGraph,
                          node_order: list,
                          sdlc: list,
                          k: int) -> float:
    """
    k-means on sentence embeddings of model card text (description + pipeline_tag).
    Requires: pip install sentence-transformers
    If graph NMI >> this → graph structure adds info beyond text alone.
    """
    try:
        from sentence_transformers import SentenceTransformer
        texts = [G.nodes[n].get("card_text", "") or "" for n in node_order]
        model = SentenceTransformer("all-MiniLM-L6-v2")
        emb   = model.encode(texts, show_progress_bar=True, batch_size=64)
        km    = KMeans(n_clusters=k, random_state=42, n_init=10).fit(emb)
        nmi   = normalized_mutual_info_score(sdlc, km.labels_)
        print(f"Text k-means         NMI = {nmi:.4f}  (card text, no graph)")
        return nmi
    except ImportError:
        print("sentence-transformers not installed — skipping text baseline")
        return 0.0


# ══════════════════════════════════════════════════════════════════
# 6.  COMMUNITY CHARACTERIZATION
# ══════════════════════════════════════════════════════════════════

def characterize(G: nx.DiGraph,
                 partition: dict,
                 sdlc_labels: dict) -> pd.DataFrame:
    """
    Per community: size, dominant SDLC stage, purity,
    dominant node type, top-3 models by downloads,
    most common pipeline_tag.
    """
    comm_nodes = defaultdict(list)
    for nid, cid in partition.items():
        comm_nodes[cid].append(nid)

    rows = []
    for cid, members in sorted(comm_nodes.items()):
        stage_c = Counter(sdlc_labels.get(n, "unlabeled") for n in members)
        ntype_c = Counter(G.nodes[n].get("node_type","?") for n in members)
        tag_c   = Counter(
            G.nodes[n].get("pipeline_tag","") or "none"
            for n in members
            if G.nodes[n].get("node_type","") in
               ("SEModel","SEModelAncestor","SEModelDescendant")
        )
        dom_stage   = stage_c.most_common(1)[0][0]
        purity      = stage_c[dom_stage] / len(members)
        dom_type    = ntype_c.most_common(1)[0][0]
        dom_tag     = tag_c.most_common(1)[0][0] if tag_c else "n/a"
        top3        = sorted(members,
                             key=lambda n: G.nodes[n].get("downloads",0),
                             reverse=True)[:3]
        top3_names  = [G.nodes[n].get("name") or n for n in top3]
        rows.append({
            "community":    cid,
            "size":         len(members),
            "dom_sdlc":     dom_stage,
            "purity":       round(purity, 3),
            "dom_node_type":dom_type,
            "dom_pipeline": dom_tag,
            "top3_models":  ", ".join(top3_names),
            "stage_dist":   dict(stage_c.most_common()),
        })

    df = pd.DataFrame(rows).sort_values("purity", ascending=False)
    print("\n=== Community characterization ===")
    print(df[["community","size","dom_sdlc","purity",
              "dom_pipeline","top3_models"]].to_string(index=False))
    return df


# ══════════════════════════════════════════════════════════════════
# 7.  WRITE BACK TO NEO4J
# ══════════════════════════════════════════════════════════════════

def write_communities(partition: dict,
                      prop: str = "artifactCommunity",
                      batch_size: int = 500):
    """Write detected community IDs back to `artifactCommunity` in Neo4j."""
    items   = [{"id": nid, "comm": int(cid)}
               for nid, cid in partition.items()]
    written = 0
    with driver.session() as s:
        for i in range(0, len(items), batch_size):
            batch = items[i:i+batch_size]
            s.run(f"""
                UNWIND $batch AS row
                MATCH (n {{id: row.id}})
                SET n.{prop} = row.comm
            """, {"batch": batch})
            written += len(batch)
    print(f"Wrote {prop} to {written} nodes in Neo4j")


def write_derived_labels(sdlc_labels: dict[str, str],
                          prop: str = "derivedSdlcStage",
                          batch_size: int = 500):
    """
    Optionally persist the graph-derived SDLC labels to a new property.
    Uses `derivedSdlcStage` (NOT seTaskGroups) to avoid overwriting old data.
    """
    items   = [{"id": nid, "stage": stage}
               for nid, stage in sdlc_labels.items()
               if stage not in ("unlabeled", "ambiguous")]
    written = 0
    with driver.session() as s:
        for i in range(0, len(items), batch_size):
            batch = items[i:i+batch_size]
            s.run(f"""
                UNWIND $batch AS row
                MATCH (n {{id: row.id}})
                SET n.{prop} = row.stage
            """, {"batch": batch})
            written += len(batch)
    print(f"Wrote {prop} to {written} nodes in Neo4j")


# ══════════════════════════════════════════════════════════════════
# 8.  VISUALISATIONS
# ══════════════════════════════════════════════════════════════════

def plot_heatmap(sdlc: list, comms: list,
                 name: str = "Louvain", out: str = "heatmap.png"):
    ct   = pd.crosstab(pd.Series(comms, name="Community"),
                       pd.Series(sdlc,  name="SDLC"))
    ct_n = ct.div(ct.sum(axis=1), axis=0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 6))
    ct_n.plot(kind="bar", stacked=True, ax=a1, colormap="tab10",
              edgecolor="white", linewidth=0.3)
    a1.set_title(f"SDLC composition per {name} community")
    a1.set_xlabel("Community ID"); a1.set_ylabel("Proportion")
    a1.legend(title="SDLC stage", bbox_to_anchor=(1.02,1),
              loc="upper left", fontsize=8)
    a1.tick_params(axis="x", rotation=45)
    sns.heatmap(ct, annot=True, fmt="d", cmap="Blues",
                ax=a2, linewidths=0.3, linecolor="white")
    a2.set_title(f"Contingency — {name} vs SDLC")
    a2.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.show()


def plot_resolution_curve(df: pd.DataFrame,
                           out: str = "resolution.png"):
    fig, a1 = plt.subplots(figsize=(9, 4))
    a2 = a1.twinx()
    a1.plot(df["gamma"], df["NMI"], "o-", color="#185FA5",
            lw=2, label="NMI vs derived SDLC")
    a2.plot(df["gamma"], df["k"],   "s--", color="#D85A30",
            lw=2, label="k communities")
    a1.axvline(x=1.0, color="#B4B2A9", linestyle=":", lw=1)
    a1.set_xlabel("Resolution γ")
    a1.set_ylabel("NMI vs SDLC stages", color="#185FA5")
    a2.set_ylabel("k detected communities", color="#D85A30")
    a1.set_title("Louvain resolution sensitivity\n"
                 "(SDLC labels from graph traversal)")
    h1,l1 = a1.get_legend_handles_labels()
    h2,l2 = a2.get_legend_handles_labels()
    a1.legend(h1+h2, l1+l2, loc="upper right")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.show()


def plot_label_propagation_sankey(sdlc_labels: dict,
                                   out: str = "label_sources.png"):
    """
    Bar chart showing how many nodes got their label from
    direct SUITABLE_FOR vs propagation (for the paper methods section).
    """
    direct_q = q("""
        MATCH (m)-[:SUITABLE_FOR]->(t:SETask)-[:USED_FOR]->(a:SEActivity)
        WHERE m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant
        RETURN m.id AS mid
    """)
    direct_ids = {r["mid"] for r in direct_q}

    source_counts = defaultdict(int)
    for nid, stage in sdlc_labels.items():
        if stage in ("unlabeled", "ambiguous"):
            continue
        source_counts["direct (SUITABLE_FOR)"  if nid in direct_ids
                      else "propagated (1-hop)"] += 1

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.barh(list(source_counts.keys()),
            list(source_counts.values()),
            color=["#185FA5","#1D9E75"])
    for i,(k,v) in enumerate(source_counts.items()):
        ax.text(v+30, i, str(v), va="center", fontsize=10)
    ax.set_xlabel("Number of labeled nodes")
    ax.set_title("SDLC label source breakdown\n"
                 "(graph-traversal derived, no stored properties used)")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.show()


def plot_baselines(results: dict, out: str = "baselines.png"):
    labels = list(results.keys())
    values = [results[k] for k in labels]
    colors = ["#B4B2A9","#5DCAA5","#AFA9EC",
              "#185FA5","#0F6E56"][:len(labels)]
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(labels, values, color=colors,
                   edgecolor="white", height=0.5)
    ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.set_xlabel("NMI vs derived SDLC stages")
    ax.set_title("Community detection vs baselines")
    ax.set_xlim(0, max(values)*1.25)
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.show()


# ══════════════════════════════════════════════════════════════════
# 9.  FULL PIPELINE
# ══════════════════════════════════════════════════════════════════

def run_pipeline(output_dir: str = "results",
                 louvain_resolution: float = 1.0,
                 run_text_baseline: bool = False,
                 write_back: bool = True):
    import os; os.makedirs(output_dir, exist_ok=True)

    # ── 1. Derive ground-truth labels purely from graph ───────────
    print("=" * 60)
    print("STEP 1: Deriving SDLC labels from graph relationships")
    print("=" * 60)
    sdlc_labels = derive_sdlc_labels()

    # ── 2. Pull subgraph ─────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 2: Pulling subgraph from Neo4j")
    print("=" * 60)
    G = pull_subgraph()
    G = attach_labels(G, sdlc_labels)

    # Coverage report
    cov = label_coverage_report(sdlc_labels, G)
    cov.to_csv(f"{output_dir}/label_coverage.csv", index=False)

    # Label source visualisation (for paper methods section)
    plot_label_propagation_sankey(
        sdlc_labels, f"{output_dir}/label_sources.png")

    # ── 3. Prepare undirected graph ──────────────────────────────
    G_u = to_undirected(G)

    # Labeled nodes only (exclude unlabeled + ambiguous)
    node_order = list(G_u.nodes())
    all_sdlc   = [G_u.nodes[n]["sdlc_stage"] for n in node_order]
    valid_mask = [s not in ("unlabeled", "ambiguous") for s in all_sdlc]
    nodes_v    = [n for n, m in zip(node_order, valid_mask) if m]
    sdlc_v     = [s for s, m in zip(all_sdlc,   valid_mask) if m]
    print(f"\nValid labeled nodes for metrics: {len(nodes_v)}")

    # ── 4. Resolution sweep ──────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 3: Resolution sensitivity sweep")
    print("=" * 60)
    sens = resolution_sweep(G_u, nodes_v, sdlc_v)
    sens.to_csv(f"{output_dir}/resolution_sweep.csv", index=False)
    plot_resolution_curve(sens, f"{output_dir}/resolution_curve.png")

    # ── 5. Community detection ───────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 4: Community detection")
    print("=" * 60)
    lov = run_louvain(G_u, resolution=louvain_resolution, n_runs=30)
    lei = run_leiden(G_u)

    lov_labels = [lov["partition"].get(n, -1) for n in nodes_v]
    lei_labels = [lei["partition"].get(n, -1) for n in nodes_v]

    # ── 6. Alignment metrics ─────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 5: Alignment metrics")
    print("=" * 60)
    m_lov = alignment_metrics(sdlc_v, lov_labels, "Louvain")
    m_lei = alignment_metrics(sdlc_v, lei_labels, "Leiden")
    pd.DataFrame([m_lov, m_lei]).to_csv(
        f"{output_dir}/alignment_metrics.csv", index=False)

    # ── 7. Permutation tests ─────────────────────────────────────
    p_lov = permutation_test(sdlc_v, lov_labels)
    p_lei = permutation_test(sdlc_v, lei_labels)

    # ── 8. Baselines ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 6: Baseline comparisons")
    print("=" * 60)
    k = lov["k"]
    baselines = {
        "Random partition":    baseline_random(sdlc_v, k),
        "Metadata k-means":    baseline_kmeans_metadata(
                                   G, nodes_v, sdlc_v, k),
    }
    if run_text_baseline:
        baselines["Text k-means"] = baseline_kmeans_text(
                                        G, nodes_v, sdlc_v, k)
    baselines["Louvain (graph)"] = m_lov["NMI"]
    baselines["Leiden  (graph)"] = m_lei["NMI"]
    plot_baselines(baselines, f"{output_dir}/baselines.png")

    # ── 9. Community characterization ────────────────────────────
    char = characterize(G, lov["partition"], sdlc_labels)
    char.to_csv(f"{output_dir}/community_characterization.csv", index=False)

    # ── 10. Visualisations ────────────────────────────────────────
    plot_heatmap(sdlc_v, lov_labels, "Louvain",
                 f"{output_dir}/louvain_heatmap.png")
    plot_heatmap(sdlc_v, lei_labels, "Leiden",
                 f"{output_dir}/leiden_heatmap.png")

    # ── 11. Write back to Neo4j ───────────────────────────────────
    if write_back:
        print("\n" + "=" * 60)
        print("STEP 7: Writing results back to Neo4j")
        print("=" * 60)
        write_communities(lov["partition"], prop="artifactCommunity")
        write_derived_labels(sdlc_labels,   prop="derivedSdlcStage")

    print(f"\n✓ Pipeline complete. Outputs in: {output_dir}/")
    return {"louvain": m_lov, "leiden": m_lei,
            "baselines": baselines, "char": char,
            "sdlc_labels": sdlc_labels}


# ══════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    results = run_pipeline(
        output_dir          = "hfsekg_results",
        louvain_resolution  = 1.0,      # tune after resolution sweep
        run_text_baseline   = False,    # True if sentence-transformers installed
        write_back          = True,     # writes derivedSdlcStage + artifactCommunity
    )
    driver.close()