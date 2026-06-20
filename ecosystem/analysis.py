"""
Community Factor Analysis — What Drives the Communities?
=========================================================
Answers: if communities don't align with SDLC, what DO they align with?

Six factors tested via NMI horse race:
  1. Base model lineage  (IS_FINETUNED_FROM ancestry)
  2. Pipeline tag        (text-generation, fill-mask, etc.)
  3. Library / framework (transformers, GGUF, PEFT, etc.)
  4. Creation year/month (temporal cohort)
  5. Programming language
  6. Benchmark sharing   (betweenness centrality)

All results are comparable — every factor produces one NMI score
against community labels, ranked in a single table.

Prerequisites:
  - Run hfsekg_neo4j_pipeline_v2.py first to get:
      G              : the NetworkX subgraph
      G_und          : undirected version
      louvain_result : from run_louvain()
      leiden_result  : from run_leiden()
      nodes_v        : labeled node list
      sdlc_v         : SDLC labels for nodes_v

  OR set STANDALONE = True to re-pull everything from Neo4j.
"""

import warnings
warnings.filterwarnings("ignore")

from collections import Counter, defaultdict

import networkx as nx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from neo4j import GraphDatabase
from sklearn.metrics import normalized_mutual_info_score
from sklearn.preprocessing import LabelEncoder

# ── CONFIG ────────────────────────────────────────────────────────
NEO4J_URI      = "bolt://localhost:7687"
NEO4J_USER     = "neo4j"
NEO4J_PASSWORD = "01234567"      # ← change

STANDALONE     = True   # True = re-pull graph; False = import from pipeline
OUTPUT_DIR     = "hfsekg_factor_analysis"

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

def q(cypher, params=None):
    with driver.session() as s:
        return [dict(r) for r in s.run(cypher, params or {})]


# ══════════════════════════════════════════════════════════════════
# HELPER — attach extra node properties pulled from Neo4j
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

def enrich_graph_nodes(G: nx.DiGraph) -> nx.DiGraph:
    """
    Pull library_name, pipeline_tag, createdAt, languages
    and attach to graph nodes. Safe to call even if properties
    already exist — will overwrite with fresh data.
    """
    print("Enriching graph nodes with factor properties …")
    rows = q("""
        MATCH (m)
        WHERE m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant
        RETURN m.id           AS id,
               m.library_name AS library_name,
               m.pipeline_tag AS pipeline_tag,
               m.createdAt    AS createdAt,
               m.languages    AS languages,
               m.downloads    AS downloads,
               m.likes        AS likes,
               m.author       AS author
    """)
    for r in rows:
        nid = r["id"]
        if nid in G.nodes:
            G.nodes[nid]["library_name"] = r["library_name"] or "none"
            G.nodes[nid]["pipeline_tag"] = r["pipeline_tag"] or "none"
            G.nodes[nid]["createdAt"]    = r["createdAt"]    or ""
            G.nodes[nid]["languages"]    = r["languages"]    or []
            G.nodes[nid]["downloads"]    = r["downloads"]    or 0
            G.nodes[nid]["likes"]        = r["likes"]        or 0
            G.nodes[nid]["author"]       = r["author"]       or "unknown"

    print(f"  Enriched {len(rows)} model nodes")
    return G


# ══════════════════════════════════════════════════════════════════
# FACTOR 1 — BASE MODEL LINEAGE
# The core hypothesis: communities = fine-tuning families
# ══════════════════════════════════════════════════════════════════

def derive_root_ancestor(G: nx.DiGraph,
                          node_id: str,
                          lineage_rels: set = None) -> str:
    """
    Walk IS_FINETUNED_FROM / IS_ADAPTER_OF / IS_MERGE_OF edges
    upward to find the root ancestor name.
    Returns the root node's name, or 'unknown' if none found.
    """
    if lineage_rels is None:
        lineage_rels = {"IS_FINETUNED_FROM", "IS_ADAPTER_OF",
                        "IS_MERGE_OF", "IS_QUANTIZED_FROM"}
    visited = set()
    current = node_id
    while True:
        visited.add(current)
        parents = [
            v for u, v, d in G.out_edges(current, data=True)
            if d.get("relation") in lineage_rels and v not in visited
        ]
        if not parents:
            break
        current = parents[0]    # take first parent (single-path assumption)
    name = G.nodes.get(current, {}).get("name", "") or current
    return name if current != node_id else "self_root"


def build_lineage_labels(G: nx.DiGraph,
                          nodes: list) -> tuple[list, pd.DataFrame]:
    """
    For each node in `nodes`, derive its root ancestor name.
    Returns:
        lineage_labels : list of root ancestor names (same order as nodes)
        summary_df     : top ancestors by descendant count
    """
    print("\nFactor 1: Deriving lineage labels …")

    # Pull ancestry from Neo4j (faster than Python graph traversal)
    rows = q("""
        MATCH (m)-[:IS_FINETUNED_FROM*0..10]->(root)
        WHERE (m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant)
          AND NOT EXISTS { MATCH (root)-[:IS_FINETUNED_FROM]->() }
        RETURN m.id      AS model_id,
               root.id   AS root_id,
               root.name AS root_name
    """)

    model_to_root = {}
    for r in rows:
        if r["model_id"] and r["root_name"]:
            # Normalize family names
            rname = r["root_name"].lower()
            family = (
                "qwen"      if "qwen"      in rname else
                "llama"     if "llama"     in rname else
                "mistral"   if "mistral"   in rname else
                "deepseek"  if "deepseek"  in rname else
                "codellama" if "codellama" in rname else
                "starcoder" if "starcoder" in rname else
                "gpt"       if "gpt"       in rname else
                "gemma"     if "gemma"     in rname else
                "phi"       if "phi"       in rname else
                "falcon"    if "falcon"    in rname else
                "bloom"     if "bloom"     in rname else
                "granite"   if "granite"   in rname else
                r["root_name"]      # keep exact name if no family match
            )
            model_to_root[r["model_id"]] = family

    lineage_labels = [model_to_root.get(n, "unknown") for n in nodes]

    # Summary
    dist = Counter(lineage_labels)
    summary = pd.DataFrame(dist.most_common(20),
                            columns=["base_family", "descendant_count"])
    print(f"  Unique base families found: {len(dist)}")
    print(f"  Top 10:")
    for fam, cnt in dist.most_common(10):
        print(f"    {fam:<20}: {cnt}")

    return lineage_labels, summary


# ══════════════════════════════════════════════════════════════════
# FACTOR 2 — PIPELINE TAG
# ══════════════════════════════════════════════════════════════════

def get_pipeline_labels(G: nx.Graph, nodes: list) -> list:
    print("\nFactor 2: Extracting pipeline_tag labels …")
    labels = [G.nodes[n].get("pipeline_tag", "none") or "none"
              for n in nodes]
    dist = Counter(labels)
    print(f"  Unique pipeline tags: {len(dist)}")
    for tag, cnt in dist.most_common(8):
        print(f"    {tag:<30}: {cnt}")
    return labels


# ══════════════════════════════════════════════════════════════════
# FACTOR 3 — LIBRARY / FRAMEWORK
# ══════════════════════════════════════════════════════════════════

def get_library_labels(G: nx.Graph, nodes: list) -> list:
    print("\nFactor 3: Extracting library_name labels …")
    labels = [G.nodes[n].get("library_name", "none") or "none"
              for n in nodes]
    dist = Counter(labels)
    print(f"  Unique libraries: {len(dist)}")
    for lib, cnt in dist.most_common(8):
        print(f"    {lib:<30}: {cnt}")
    return labels


# ══════════════════════════════════════════════════════════════════
# FACTOR 4 — CREATION TIME (temporal cohort)
# ══════════════════════════════════════════════════════════════════

def get_temporal_labels(G: nx.Graph, nodes: list,
                         granularity: str = "quarter") -> list:
    """
    granularity: 'year' | 'quarter' | 'month'
    """
    print(f"\nFactor 4: Extracting temporal labels (granularity={granularity}) …")

    def to_period(ts: str) -> str:
        if not ts or len(ts) < 7:
            return "unknown"
        try:
            year  = ts[:4]
            month = int(ts[5:7])
            if granularity == "year":
                return year
            elif granularity == "quarter":
                q = (month - 1) // 3 + 1
                return f"{year}-Q{q}"
            else:
                return ts[:7]   # YYYY-MM
        except Exception:
            return "unknown"

    labels = [to_period(G.nodes[n].get("createdAt", "")) for n in nodes]
    dist = Counter(labels)
    print(f"  Unique periods: {len(dist)}")
    for period, cnt in sorted(dist.items())[-8:]:
        print(f"    {period:<12}: {cnt}")
    return labels


# ══════════════════════════════════════════════════════════════════
# FACTOR 5 — PROGRAMMING LANGUAGE
# ══════════════════════════════════════════════════════════════════

def get_language_labels(G: nx.Graph, nodes: list) -> list:
    print("\nFactor 5: Extracting language labels …")

    def primary_lang(langs):
        if not langs:
            return "none"
        # Normalize
        clean = [l.lower().strip() for l in langs if l]
        if not clean:
            return "none"
        # Collapse variants
        for l in clean:
            if "python" in l: return "python"
            if "java"   in l and "script" not in l: return "java"
            if "javascript" in l or "js" == l: return "javascript"
            if "typescript" in l: return "typescript"
            if "c++" in l or "cpp" in l: return "cpp"
            if "rust" in l: return "rust"
            if "go"   == l: return "go"
            if "ruby" in l: return "ruby"
        return clean[0]

    labels = [primary_lang(G.nodes[n].get("languages", [])) for n in nodes]
    dist = Counter(labels)
    print(f"  Unique languages: {len(dist)}")
    for lang, cnt in dist.most_common(8):
        print(f"    {lang:<20}: {cnt}")
    return labels


# ══════════════════════════════════════════════════════════════════
# FACTOR 6 — AUTHOR / PUBLISHER
# Some organizations (Qwen team, Meta, Mistral AI) publish entire
# model families — author can proxy for lineage when lineage edges
# are sparse.
# ══════════════════════════════════════════════════════════════════

def get_author_labels(G: nx.Graph, nodes: list) -> list:
    print("\nFactor 6: Extracting author labels …")
    labels = [G.nodes[n].get("author", "unknown") or "unknown"
              for n in nodes]
    dist = Counter(labels)
    print(f"  Unique authors: {len(dist)}")
    for auth, cnt in dist.most_common(10):
        print(f"    {auth:<30}: {cnt}")
    return labels


# ══════════════════════════════════════════════════════════════════
# NMI HORSE RACE — rank all factors by NMI vs community
# ══════════════════════════════════════════════════════════════════

def nmi_horse_race(factor_dict: dict[str, list],
                   community_labels: list,
                   sdlc_nmi: float = 0.085) -> pd.DataFrame:
    """
    Compute NMI(factor → community) for every factor.
    Also compute NMI(factor → SDLC) for cross-factor comparison.

    factor_dict : {factor_name: list_of_labels}  same order as community_labels
    sdlc_labels must be in factor_dict under key 'SDLC_activity'
    """
    print("\n" + "=" * 60)
    print("NMI HORSE RACE")
    print("=" * 60)

    sdlc_labels = factor_dict.get("SDLC_activity", [])
    rows = []

    for name, labels in factor_dict.items():
        # NMI vs community
        nmi_comm = normalized_mutual_info_score(labels, community_labels)

        # NMI vs SDLC (how much does this factor correlate with SDLC?)
        nmi_sdlc = (normalized_mutual_info_score(labels, sdlc_labels)
                    if sdlc_labels and name != "SDLC_activity" else 1.0)

        n_unique = len(set(labels))
        rows.append({
            "factor":          name,
            "NMI_vs_community": round(nmi_comm, 4),
            "NMI_vs_SDLC":     round(nmi_sdlc, 4),
            "n_unique_values": n_unique,
        })
        print(f"  {name:<22} NMI→community={nmi_comm:.4f}  "
              f"NMI→SDLC={nmi_sdlc:.4f}  k={n_unique}")

    df = pd.DataFrame(rows).sort_values(
        "NMI_vs_community", ascending=False
    ).reset_index(drop=True)

    print(f"\n{'='*60}")
    print(f"WINNER: {df.iloc[0]['factor']} "
          f"(NMI={df.iloc[0]['NMI_vs_community']:.4f})")
    print(f"SDLC baseline: {sdlc_nmi:.4f}")
    print(f"Winner is {df.iloc[0]['NMI_vs_community']/sdlc_nmi:.1f}× "
          f"stronger than SDLC")
    return df


# ══════════════════════════════════════════════════════════════════
# LINEAGE PURITY PER COMMUNITY
# Deep-dive: for each community, what % share the same base family?
# ══════════════════════════════════════════════════════════════════

def lineage_purity_per_community(nodes: list,
                                  community_labels: list,
                                  lineage_labels: list) -> pd.DataFrame:
    """
    Per community: dominant base family, purity, size.
    High purity = community IS a lineage family.
    """
    print("\nLineage purity per community …")

    comm_lineage = defaultdict(list)
    for n, c, l in zip(nodes, community_labels, lineage_labels):
        comm_lineage[c].append(l)

    rows = []
    for comm_id, families in comm_lineage.items():
        counts = Counter(families)
        dom    = counts.most_common(1)[0]
        rows.append({
            "community":     comm_id,
            "size":          len(families),
            "dom_family":    dom[0],
            "purity":        round(dom[1] / len(families), 3),
            "n_families":    len(counts),
            "top3_families": [f for f, _ in counts.most_common(3)],
        })

    df = pd.DataFrame(rows).sort_values("purity", ascending=False)

    high_purity = (df["purity"] >= 0.7).sum()
    print(f"  Communities with lineage purity ≥ 0.70: "
          f"{high_purity} / {len(df)} "
          f"({100*high_purity/len(df):.0f}%)")
    print(f"  Mean purity: {df['purity'].mean():.3f}")
    print(f"\n  Top 15 by purity:")
    print(df[["community","size","dom_family","purity",
              "n_families"]].head(15).to_string(index=False))
    return df


# ══════════════════════════════════════════════════════════════════
# BENCHMARK BETWEENNESS
# Which benchmarks bridge the most communities?
# ══════════════════════════════════════════════════════════════════

def benchmark_betweenness_analysis(G_und: nx.Graph, partition: dict) -> pd.DataFrame:
    """
    For each Benchmark node:
      - How many communities does it connect?
      - Which communities?
      - Which metrics/scores appear on those benchmark links?

    Uses the in-memory partition directly, so it works with any algorithm
    and does not require writing community ids back to Neo4j.
    """
    print("\nBenchmark cross-community analysis …")

    rows = q("""
        MATCH (m)-[r:EVALUATED_ON]->(b:Benchmark)
        WHERE (m:SEModel OR m:SEModelAncestor OR m:SEModelDescendant)
        RETURN b.id     AS bm_id,
               b.name   AS bm_name,
               m.id     AS model_id,
               r.metric AS metric,
               r.score  AS score
        ORDER BY b.name
    """)

    bm_data = defaultdict(lambda: {
        "models": set(),
        "communities": set(),
        "metrics": set(),
        "scores": [],
    })

    for r in rows:
        model_id = r["model_id"]
        if model_id not in partition:
            continue

        b = r["bm_id"]
        bm_data[b]["models"].add(model_id)
        bm_data[b]["communities"].add(partition[model_id])

        if r["metric"]:
            bm_data[b]["metrics"].add(r["metric"])
        if r["score"] is not None:
            bm_data[b]["scores"].append(r["score"])

        bm_data[b]["name"] = r["bm_name"]

    result_rows = []
    for bm_id, d in bm_data.items():
        scores = d["scores"]
        result_rows.append({
            "benchmark": d.get("name", bm_id),
            "n_models": len(d["models"]),
            "n_communities": len(d["communities"]),
            "communities": sorted(d["communities"]),
            "metrics": list(d["metrics"])[:3],
            "mean_score": round(float(np.mean(scores)), 4) if scores else None,
            "is_bridge": len(d["communities"]) > 1,
        })

    df = pd.DataFrame(result_rows).sort_values(
        "n_communities", ascending=False
    ).reset_index(drop=True)

    bridges = df[df["is_bridge"]]
    print(f"  Total benchmarks evaluated: {len(df)}")
    print(f"  Cross-community bridges    : {len(bridges)}")
    print(f"\n  Top 15 cross-community benchmarks:")
    print(df[["benchmark", "n_models", "n_communities", "metrics"]].head(15).to_string(index=False))
    return df


# ══════════════════════════════════════════════════════════════════
# COMMUNITY PROFILE TABLE
# Combine all factors into one per-community summary
# ══════════════════════════════════════════════════════════════════

def build_community_profile(nodes: list,
                              community_labels: list,
                              factor_dict: dict[str, list]) -> pd.DataFrame:
    """
    For each community, show the dominant value of every factor.
    This is the interpretive table for the paper.
    """
    print("\nBuilding community profile table …")

    comm_data = defaultdict(lambda: defaultdict(list))
    for i, (node, comm) in enumerate(zip(nodes, community_labels)):
        for fname, flabels in factor_dict.items():
            comm_data[comm][fname].append(flabels[i])

    rows = []
    for comm_id, factors in comm_data.items():
        row = {"community": comm_id,
               "size": len(factors[list(factors.keys())[0]])}
        for fname, vals in factors.items():
            counts = Counter(vals)
            dom    = counts.most_common(1)[0]
            row[f"dom_{fname}"] = dom[0]
            row[f"pur_{fname}"] = round(dom[1] / len(vals), 3)
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("size", ascending=False)
    print(f"  Profile built for {len(df)} communities")
    return df


# ══════════════════════════════════════════════════════════════════
# VISUALISATIONS
# ══════════════════════════════════════════════════════════════════

def plot_horse_race(race_df: pd.DataFrame,
                    out: str = "factor_horse_race.png"):
    """Horizontal bar chart — NMI vs community for every factor."""
    colors = ["#185FA5" if r["factor"] != "SDLC_activity"
              else "#A32D2D"
              for _, r in race_df.iterrows()]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(race_df["factor"],
                   race_df["NMI_vs_community"],
                   color=colors, edgecolor="white", height=0.55)
    ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=9)
    ax.set_xlabel("NMI vs detected community labels")
    ax.set_title("What drives community structure?\n"
                 "NMI horse race — all factors vs community",
                 fontsize=11)
    ax.set_xlim(0, race_df["NMI_vs_community"].max() * 1.2)
    ax.invert_yaxis()

    # Reference line: SDLC NMI
    sdlc_val = race_df.loc[
        race_df["factor"] == "SDLC_activity", "NMI_vs_community"
    ].values
    if len(sdlc_val):
        ax.axvline(sdlc_val[0], color="#A32D2D", linestyle="--",
                   lw=1, label=f"SDLC baseline ({sdlc_val[0]:.4f})")
        ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.show()


def plot_lineage_purity_distribution(lineage_df: pd.DataFrame,
                                      out: str = "lineage_purity.png"):
    """Histogram of per-community lineage purity scores."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Left: purity histogram
    axes[0].hist(lineage_df["purity"], bins=20,
                 color="#185FA5", edgecolor="white", linewidth=0.5)
    axes[0].axvline(0.7, color="#A32D2D", linestyle="--", lw=1.5,
                    label="0.70 threshold")
    axes[0].set_xlabel("Lineage purity (dominant family fraction)")
    axes[0].set_ylabel("Number of communities")
    axes[0].set_title("Distribution of lineage purity per community")
    axes[0].legend()

    # Right: top families by total descendants
    top = (lineage_df.groupby("dom_family")["size"]
                     .sum()
                     .sort_values(ascending=False)
                     .head(12))
    colors = plt.cm.Blues(
        np.linspace(0.4, 0.9, len(top)))[::-1]
    axes[1].barh(top.index, top.values,
                 color=colors, edgecolor="white")
    axes[1].set_xlabel("Total nodes in communities dominated by this family")
    axes[1].set_title("Top base model families by community size")
    axes[1].invert_yaxis()

    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.show()


def plot_factor_vs_sdlc(race_df: pd.DataFrame,
                         out: str = "factor_sdlc_scatter.png"):
    """
    Scatter: NMI_vs_community (x) vs NMI_vs_SDLC (y).
    Factors top-right = both drive communities AND correlate with SDLC.
    Factors top-left  = drive communities but NOT SDLC (alternative organizing principle).
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    for _, r in race_df.iterrows():
        color = "#185FA5" if r["NMI_vs_community"] > 0.085 else "#B4B2A9"
        ax.scatter(r["NMI_vs_community"], r["NMI_vs_SDLC"],
                   s=100, color=color, zorder=3, edgecolors="white", lw=0.5)
        ax.annotate(r["factor"],
                    (r["NMI_vs_community"], r["NMI_vs_SDLC"]),
                    textcoords="offset points", xytext=(6, 3),
                    fontsize=9, color=color)

    # Reference lines
    sdlc_val = race_df.loc[
        race_df["factor"] == "SDLC_activity", "NMI_vs_community"
    ].values
    if len(sdlc_val):
        ax.axvline(sdlc_val[0], color="#A32D2D", linestyle=":",
                   lw=1, alpha=0.7)
    ax.axhline(0.5, color="#B4B2A9", linestyle=":", lw=1, alpha=0.7)

    ax.set_xlabel("NMI vs community labels (community predictor)")
    ax.set_ylabel("NMI vs SDLC stages (SDLC correlation)")
    ax.set_title("Factor map: community predictor vs SDLC correlation\n"
                 "Top-left = drives communities but NOT SDLC → alternative organizer")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.show()


def plot_benchmark_bridges(bm_df: pd.DataFrame,
                            out: str = "benchmark_bridges.png"):
    """Bar chart: benchmarks by number of communities spanned."""
    top = bm_df[bm_df["is_bridge"]].head(15)
    if top.empty:
        print("No cross-community benchmarks found.")
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(top["benchmark"], top["n_communities"],
                   color="#1D9E75", edgecolor="white", height=0.55)
    ax2 = ax.twiny()
    ax2.barh(top["benchmark"], top["n_models"],
             color="#185FA580", edgecolor="white", height=0.55)
    ax.bar_label(bars, fmt="%d", padding=3, fontsize=9)
    ax.set_xlabel("Communities spanned", color="#1D9E75")
    ax2.set_xlabel("Models evaluated", color="#185FA5")
    ax.set_title("Benchmark cross-community bridges\n"
                 "(benchmarks that evaluate models across multiple communities)")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.show()


def plot_community_profile_heatmap(profile_df: pd.DataFrame,
                                    out: str = "community_profile_heatmap.png"):
    """
    Heatmap showing purity of each factor per community (top 20 communities).
    Reveals which communities are well-explained by which factors.
    """
    purity_cols = [c for c in profile_df.columns if c.startswith("pur_")]
    factor_names = [c.replace("pur_", "") for c in purity_cols]

    top20 = profile_df.head(20)[["community", "size"] + purity_cols].copy()
    top20.index = [f"C{int(r['community'])} (n={r['size']})"
                   for _, r in top20.iterrows()]
    matrix = top20[purity_cols].rename(
        columns=dict(zip(purity_cols, factor_names)))

    fig, ax = plt.subplots(figsize=(len(factor_names)*1.5 + 2, 8))
    sns.heatmap(matrix.astype(float), ax=ax,
                cmap="YlOrRd", vmin=0, vmax=1,
                annot=True, fmt=".2f", linewidths=0.3,
                linecolor="white", annot_kws={"size": 8})
    ax.set_title("Factor purity per community (top 20 by size)\n"
                 "Higher = community is more homogeneous on that factor",
                 fontsize=11)
    ax.set_xlabel("Factor")
    ax.set_ylabel("Community")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.show()


# ══════════════════════════════════════════════════════════════════
# FULL PIPELINE
# ══════════════════════════════════════════════════════════════════

def run_factor_analysis(G: nx.DiGraph,
                         G_und: nx.Graph,
                         partition: dict,
                         nodes_v: list,
                         sdlc_v: list,
                         output_dir: str = OUTPUT_DIR,
                         algorithm_name: str = "CommunityDetection"):
    """
    Main entry point.

    Parameters
    ----------
    G                 : directed subgraph (from pipeline v2)
    G_und             : undirected version
    partition : {node_id: community_int}
    nodes_v           : labeled node list (same order as sdlc_v)
    sdlc_v            : SDLC labels for nodes_v
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    # ── Enrich graph with factor properties ──────────────────────
    G = enrich_graph_nodes(G)

    # ── Community labels for nodes_v ─────────────────────────────
    comm_labels = [partition.get(n, -1) for n in nodes_v]

    # ── Derive all factor labels ──────────────────────────────────
    lineage_labels, lineage_summary = build_lineage_labels(G, nodes_v)
    lineage_summary.to_csv(f"{output_dir}/lineage_families.csv", index=False)

    pipeline_labels  = get_pipeline_labels(G_und, nodes_v)
    library_labels   = get_library_labels(G_und, nodes_v)
    temporal_labels  = get_temporal_labels(G_und, nodes_v, granularity="quarter")
    language_labels  = get_language_labels(G_und, nodes_v)
    author_labels    = get_author_labels(G_und, nodes_v)

    # ── NMI horse race ────────────────────────────────────────────
    factor_dict = {
        "SDLC_activity": sdlc_v,
        "base_lineage":  lineage_labels,
        "pipeline_tag":  pipeline_labels,
        "library_name":  library_labels,
        "creation_time": temporal_labels,
        "language":      language_labels,
        "author":        author_labels,
    }

    race_df = nmi_horse_race(factor_dict, comm_labels)
    race_df.to_csv(f"{output_dir}/factor_nmi_horse_race.csv", index=False)

    # ── Deep-dive: lineage purity per community ───────────────────
    lineage_purity_df = lineage_purity_per_community(
        nodes_v, comm_labels, lineage_labels)
    lineage_purity_df.to_csv(
        f"{output_dir}/lineage_purity_per_community.csv", index=False)

    # ── Benchmark bridge analysis ─────────────────────────────────
    bm_df = benchmark_betweenness_analysis(G_und, partition)
    bm_df.to_csv(f"{output_dir}/benchmark_bridges.csv", index=False)

    # ── Community profile table ───────────────────────────────────
    profile_df = build_community_profile(
        nodes_v, comm_labels, factor_dict)
    profile_df.to_csv(f"{output_dir}/community_profiles.csv", index=False)

    # ── Visualisations ────────────────────────────────────────────
    plot_horse_race(
        race_df, f"{output_dir}/factor_horse_race.png")
    plot_lineage_purity_distribution(
        lineage_purity_df, f"{output_dir}/lineage_purity.png")
    plot_factor_vs_sdlc(
        race_df, f"{output_dir}/factor_sdlc_scatter.png")
    plot_benchmark_bridges(
        bm_df, f"{output_dir}/benchmark_bridges.png")
    plot_community_profile_heatmap(
        profile_df, f"{output_dir}/community_profile_heatmap.png")

    # ── Print interpretation guide ────────────────────────────────
    winner = race_df.iloc[0]
    sdlc_nmi = race_df.loc[
        race_df["factor"]=="SDLC_activity","NMI_vs_community"
    ].values[0]

    print("\n" + "=" * 60)
    print("INTERPRETATION GUIDE")
    print("=" * 60)
    print(f"\nWinning factor  : {winner['factor']}")
    print(f"NMI             : {winner['NMI_vs_community']:.4f}")
    print(f"vs SDLC baseline: {sdlc_nmi:.4f} "
          f"({winner['NMI_vs_community']/sdlc_nmi:.1f}× stronger)")

    if winner["NMI_vs_SDLC"] < 0.2:
        print("\n→ Winner is INDEPENDENT of SDLC stages.")
        print("  This confirms the community organizing principle is orthogonal")
        print("  to SE task taxonomy — a key finding for the paper.")
    else:
        print("\n→ Winner correlates WITH SDLC stages.")
        print("  The organizing principle partially aligns with SE taxonomy.")

    print(f"\nOutputs saved in: {output_dir}/")
    return {
        "race":          race_df,
        "lineage":       lineage_purity_df,
        "benchmarks":    bm_df,
        "profiles":      profile_df,
        "factor_dict":   factor_dict,
        "comm_labels":   comm_labels,
    }

import igraph as ig
import leidenalg
import networkx as nx

def run_leiden(
    G_u: nx.Graph,
    partition_type=leidenalg.ModularityVertexPartition,
    resolution: float | None = None,
    n_iterations: int = -1,
    seed: int = 42,
) -> dict:
    """
    Run Leiden on an undirected NetworkX graph and return a partition dict.

    Parameters
    ----------
    G_u : nx.Graph
        Undirected NetworkX graph.
    partition_type :
        Usually leidenalg.ModularityVertexPartition.
        You can also use CPMVertexPartition, etc.
    resolution : float | None
        Optional resolution parameter. Only passed when supported by the
        chosen partition_type.
    n_iterations : int
        -1 means keep optimizing until no improvement.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    dict with:
        partition : {node_id: community_id}
        membership: list[int]
        Q         : modularity / quality score
        k         : number of communities
        algo      : "Leiden"
    """
    if G_u.number_of_nodes() == 0:
        raise ValueError("G_u is empty")

    # Convert NetworkX -> igraph
    ig_g = ig.Graph.from_networkx(G_u)

    # Edge weights in igraph edge order
    if "weight" in next(iter(G_u.edges(data=True)))[2]:
        weights = [edata.get("weight", 1.0) for _, _, edata in G_u.edges(data=True)]
    else:
        weights = None

    kwargs = {
        "weights": weights,
        "n_iterations": n_iterations,
        "seed": seed,
    }

    # Only pass resolution when requested
    if resolution is not None:
        kwargs["resolution_parameter"] = resolution

    part = leidenalg.find_partition(
        ig_g,
        partition_type,
        **kwargs,
    )

    # Map back to NetworkX node ids
    partition = {
        ig_g.vs["_nx_name"][i]: part.membership[i]
        for i in range(len(ig_g.vs))
    }

    return {
        "partition": partition,
        "membership": part.membership,
        "Q": part.quality(),
        "k": len(set(part.membership)),
        "algo": "Leiden",
    }
# ══════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    if STANDALONE:
        # ── Re-pull everything from scratch ───────────────────────
        import sys
        sys.path.insert(0, ".")
        from community_detection import (
            derive_sdlc_labels, pull_subgraph, attach_labels,
            to_undirected, run_louvain
        )
        sdlc_labels_map = derive_sdlc_labels()
        G               = pull_subgraph()
        G               = attach_labels(G, sdlc_labels_map)
        G_und           = to_undirected(G)

        node_order = list(G_und.nodes())
        all_sdlc   = [G_und.nodes[n]["sdlc_stage"] for n in node_order]
        valid      = [(n, s) for n, s in zip(node_order, all_sdlc)
                      if s not in ("unlabeled", "ambiguous")]
        nodes_v    = [n for n, _ in valid]
        sdlc_v     = [s for _, s in valid]

        result = run_leiden(G_und)
        partition = result["partition"]

    else:
        # ── Import from your already-running pipeline ─────────────
        # Paste this block right after run_pipeline() returns in
        # hfsekg_neo4j_pipeline_v2.py, or run as:
        #
        #   results = run_pipeline(...)
        #   G, G_und      = results["G"], results["G_und"]         # add these to run_pipeline return
        #   nodes_v       = results["nodes_v"]
        #   sdlc_v        = results["sdlc_v"]
        #   partition     = results["louvain"]["partition"]
        #
        # For a quick standalone test, set STANDALONE=True above.
        print("Set STANDALONE=True or import from your pipeline.")
        print("See the comment above for integration instructions.")
        raise SystemExit(0)

    results = run_factor_analysis(
        G            = G,
        G_und        = G_und,
        partition = partition,
        nodes_v      = nodes_v,
        sdlc_v       = sdlc_v,
        output_dir   = OUTPUT_DIR,
    )

    driver.close()