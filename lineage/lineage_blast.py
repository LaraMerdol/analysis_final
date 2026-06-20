"""
HFSEKG Lineage Blast Analysis
==============================
Two analyses for the lineage subgraph:

1. LINEAGE CASCADE ANALYSIS
   Given a model, trace the full cascade through the lineage tree:
   - How many generations deep does the impact reach?
   - Which intermediate (non-SE) models propagate the risk?
   - What reuse types carry the cascade (finetune → quantize → adapter)?
   - Per-generation breakdown of affected models

2. DEGREE DISTRIBUTION (POWER-LAW) ANALYSIS
   Compute in/out-degree for all models in the lineage graph,
   fit power-law and log-normal, identify hub models.

   NOTE: SEModel nodes are leaf-level descendants. They count toward
   their parent's out-degree but are NOT included as independent nodes
   in the degree distribution (they have no derived lineage of their own).

Usage:
    python lineage_blast.py cascade --model "Qwen/Qwen2.5-7B"
    python lineage_blast.py cascade --family "Qwen"
    python lineage_blast.py degree --export-figures
    python lineage_blast.py both --model "Qwen/Qwen2.5-7B" --export-figures
"""

import argparse
import sys
import csv
import os
from collections import defaultdict, Counter

try:
    from neo4j import GraphDatabase
    from neo4j.exceptions import AuthError
except ImportError:
    print("pip install neo4j")
    sys.exit(1)

DEFAULT_URI  = os.getenv("NEO4J_URI", "bolt://localhost:7687")
DEFAULT_USER = os.getenv("NEO4J_USER", "neo4j")
DEFAULT_PASS = os.getenv("NEO4J_PASS", os.getenv("NEO4J_PASSWORD", "01234567"))

# Lineage relationship types used throughout
LINEAGE_RELS = "IS_FINETUNED_FROM|IS_QUANTIZED_FROM|IS_ADAPTER_OF|IS_MERGE_OF"


class LineageBlastAnalyzer:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    # ══════════════════════════════════════════════════════════
    #  PART 1 — LINEAGE CASCADE ANALYSIS
    # ══════════════════════════════════════════════════════════

    def cascade_analysis(self, model_id=None, family_name=None):
        """
        Trace the full lineage cascade from a model/family.
        Includes both Model and SEModel descendants at each generation.
        """
        target = model_id or f"Family: {family_name}"
        print(f"\n{'='*70}")
        print(f"  LINEAGE CASCADE ANALYSIS — {target}")
        print(f"{'='*70}\n")

        # Resolve roots
        if family_name:
            roots = self._get_family_roots(family_name)
            print(f"  Found {len(roots)} root models for family '{family_name}'")
        else:
            roots = [model_id]

        # For each root, do a BFS level-by-level traversal
        all_generations = defaultdict(list)   # depth → [model_info]
        all_se_tasks_hit = defaultdict(set)   # task → set of model_ids
        all_reuse_chains = []                 # list of (parent, child, type, depth)
        visited = set()

        for root_id in roots:
            self._bfs_cascade(root_id, all_generations, all_se_tasks_hit,
                              all_reuse_chains, visited)

        # ── Print generation-by-generation breakdown ──
        print(f"\n  GENERATION-BY-GENERATION CASCADE")
        print(f"  {'─'*65}")
        print(f"  {'Depth':<10} {'Total':>7} {'SE Models':>10} {'Non-SE':>8} "
              f"{'FT':>5} {'QT':>5} {'AD':>5} {'MG':>5}")
        print(f"  {'─'*10} {'─'*7} {'─'*10} {'─'*8} {'─'*5} {'─'*5} {'─'*5} {'─'*5}")

        total_models = 0
        total_se = 0
        max_depth = max(all_generations.keys()) if all_generations else 0

        for depth in range(max_depth + 1):
            models = all_generations[depth]
            n_total = len(models)
            n_se = sum(1 for m in models if m["is_se"])
            n_non_se = n_total - n_se
            total_models += n_total
            total_se += n_se

            # Count reuse types at this depth
            reuse_at_depth = [r[2] for r in all_reuse_chains if r[3] == depth]
            ft = sum(1 for r in reuse_at_depth if "FINETUNE" in r)
            qt = sum(1 for r in reuse_at_depth if "QUANTIZE" in r)
            ad = sum(1 for r in reuse_at_depth if "ADAPTER" in r)
            mg = sum(1 for r in reuse_at_depth if "MERGE" in r)

            depth_label = f"  {depth} (root)" if depth == 0 else f"  {depth}"
            print(f"  {depth_label:<10} {n_total:>7} {n_se:>10} {n_non_se:>8} "
                  f"{ft:>5} {qt:>5} {ad:>5} {mg:>5}")

        print(f"  {'─'*10} {'─'*7} {'─'*10} {'─'*8}")
        print(f"  {'TOTAL':<10} {total_models:>7} {total_se:>10} {total_models-total_se:>8}")

        # ── Reuse type flow analysis ──
        print(f"\n  REUSE TYPE FLOW (how does adaptation cascade?)")
        print(f"  {'─'*55}")
        reuse_counts = Counter(r[2] for r in all_reuse_chains)
        for rtype, count in reuse_counts.most_common():
            short = rtype.replace("IS_", "").replace("_FROM", "").replace("_OF", "")
            pct = count / len(all_reuse_chains) * 100 if all_reuse_chains else 0
            bar = "█" * int(pct / 2)
            print(f"  {short:<20} {count:>6} ({pct:>5.1f}%)  {bar}")

        # ── Cascade chains: what sequences of reuse types appear? ──
        print(f"\n  MOST COMMON CASCADE PATTERNS (reuse type sequences)")
        print(f"  {'─'*55}")
        chain_patterns = self._extract_chain_patterns(all_reuse_chains, max_depth)
        for pattern, count in chain_patterns.most_common(10):
            print(f"  {pattern:<45} × {count}")

        # ── SE Task impact with cascade depth info ──
        print(f"\n  SE TASKS AFFECTED (with cascade depth)")
        print(f"  {'─'*55}")

        # Get baseline counts
        baseline = self._get_task_baselines()

        task_rows = []
        for tid, model_ids in all_se_tasks_hit.items():
            total_in_task = baseline.get(tid, {}).get("total", 0)
            affected = len(model_ids)
            loss_pct = affected / total_in_task * 100 if total_in_task > 0 else 0
            remaining = total_in_task - affected

            # Find the depth range of affected models for this task
            depths = []
            for gen_depth, gen_models in all_generations.items():
                for m in gen_models:
                    if m["id"] in model_ids:
                        depths.append(gen_depth)
            min_d = min(depths) if depths else 0
            max_d = max(depths) if depths else 0

            task_rows.append({
                "task": baseline.get(tid, {}).get("name", tid),
                "total": total_in_task,
                "affected": affected,
                "remaining": remaining,
                "loss_pct": loss_pct,
                "min_depth": min_d,
                "max_depth": max_d,
                "would_disappear": remaining == 0
            })

        task_rows.sort(key=lambda x: x["loss_pct"], reverse=True)

        disappear_count = sum(1 for t in task_rows if t["would_disappear"])
        over50_count = sum(1 for t in task_rows if t["loss_pct"] > 50)

        print(f"  {'Task':<30} {'Lost':>5}/{'Tot':>5} {'%':>6} {'Remain':>7} "
              f"{'Depth':>8} {'Status'}")
        print(f"  {'─'*30} {'─'*11} {'─'*6} {'─'*7} {'─'*8} {'─'*10}")
        for t in task_rows:
            depth_str = f"{t['min_depth']}-{t['max_depth']}" if t['min_depth'] != t['max_depth'] \
                        else str(t['min_depth'])
            status = "EXTINCT" if t["would_disappear"] else \
                     "SEVERE"  if t["loss_pct"] > 50 else \
                     "MODERATE" if t["loss_pct"] > 20 else "LOW"
            marker = "***" if status == "EXTINCT" else \
                     "** " if status == "SEVERE" else "   "
            print(f"  {t['task']:<30} {t['affected']:>5}/{t['total']:>5} "
                  f"{t['loss_pct']:>5.1f}% {t['remaining']:>7} "
                  f"{depth_str:>8} {marker}{status}")

        # ── Summary ──
        print(f"\n{'='*70}")
        print(f"  CASCADE SUMMARY")
        print(f"{'='*70}")
        print(f"""
  Target:              {target}
  Max cascade depth:   {max_depth} generations
  Total models hit:    {total_models:,} ({total_se:,} SE + {total_models-total_se:,} non-SE)
  SE tasks affected:   {len(task_rows)}
  Tasks >50% loss:     {over50_count}
  Tasks extinct:       {disappear_count}
  Dominant reuse type: {reuse_counts.most_common(1)[0][0] if reuse_counts else 'N/A'}
""")

        return {
            "target": target,
            "max_depth": max_depth,
            "total_models": total_models,
            "total_se_models": total_se,
            "generations": dict(all_generations),
            "task_impacts": task_rows,
            "reuse_chains": all_reuse_chains,
            "reuse_counts": dict(reuse_counts),
        }

    def _bfs_cascade(self, root_id, generations, se_tasks_hit,
                     reuse_chains, visited):
        """
        BFS level-by-level from a root model through lineage edges.
        Traverses both Model→Model and SEModel→Model edges.
        """
        query_root = """
        MATCH (m:Model {id: $mid})
        OPTIONAL MATCH (m)-[:SUITABLE_FOR]->(t:SETask)
        RETURN m.id AS id, m.likes AS likes, m.downloads AS dl,
               collect(DISTINCT t.id) AS tasks,
               count(DISTINCT t) > 0 AS is_se
        """
        # Children that are Model nodes (can propagate further)
        query_model_children = f"""
        MATCH (child:Model)-[r:{LINEAGE_RELS}]->(parent:Model {{id: $mid}})
        OPTIONAL MATCH (child)-[:SUITABLE_FOR]->(t:SETask)
        RETURN child.id AS id, child.likes AS likes, child.downloads AS dl,
               type(r) AS reuse_type,
               collect(DISTINCT t.id) AS tasks,
               count(DISTINCT t) > 0 AS is_se,
               'Model' AS node_type
        """
        # Children that are SEModel nodes (leaf-level, do not propagate)
        query_semodel_children = f"""
        MATCH (child:SEModel)-[r:{LINEAGE_RELS}]->(parent:Model {{id: $mid}})
        WHERE NOT child:Model
        OPTIONAL MATCH (child)-[:SUITABLE_FOR]->(t:SETask)
        RETURN child.id AS id, child.likes AS likes, child.downloads AS dl,
               type(r) AS reuse_type,
               collect(DISTINCT t.id) AS tasks,
               true AS is_se,
               'SEModel' AS node_type
        """

        with self.driver.session() as session:
            # Add root at depth 0
            if root_id not in visited:
                res = session.run(query_root, mid=root_id)
                rec = res.single()
                if rec:
                    visited.add(root_id)
                    info = {
                        "id": root_id,
                        "likes": rec["likes"] or 0,
                        "downloads": rec["dl"] or 0,
                        "is_se": rec["is_se"],
                        "tasks": [t for t in rec["tasks"] if t],
                        "node_type": "Model",
                    }
                    generations[0].append(info)
                    for tid in info["tasks"]:
                        se_tasks_hit[tid].add(root_id)

            # BFS
            current_level = [root_id]
            depth = 1

            while current_level and depth <= 25:
                next_level = []
                for parent_id in current_level:
                    # --- Model children (propagate further) ---
                    result = session.run(query_model_children, mid=parent_id)
                    for rec in result:
                        cid = rec["id"]
                        if cid and cid not in visited:
                            visited.add(cid)
                            info = {
                                "id": cid,
                                "likes": rec["likes"] or 0,
                                "downloads": rec["dl"] or 0,
                                "is_se": rec["is_se"],
                                "tasks": [t for t in rec["tasks"] if t],
                                "node_type": "Model",
                            }
                            generations[depth].append(info)
                            reuse_chains.append((parent_id, cid, rec["reuse_type"], depth))
                            for tid in info["tasks"]:
                                se_tasks_hit[tid].add(cid)
                            next_level.append(cid)

                    # --- SEModel children (leaf-level, do NOT propagate) ---
                    result = session.run(query_semodel_children, mid=parent_id)
                    for rec in result:
                        cid = rec["id"]
                        if cid and cid not in visited:
                            visited.add(cid)
                            info = {
                                "id": cid,
                                "likes": rec["likes"] or 0,
                                "downloads": rec["dl"] or 0,
                                "is_se": True,
                                "tasks": [t for t in rec["tasks"] if t],
                                "node_type": "SEModel",
                            }
                            generations[depth].append(info)
                            reuse_chains.append((parent_id, cid, rec["reuse_type"], depth))
                            for tid in info["tasks"]:
                                se_tasks_hit[tid].add(cid)
                            # NOT added to next_level — SEModels are leaves

                current_level = next_level
                depth += 1

    def _extract_chain_patterns(self, reuse_chains, max_depth):
        """Find common sequences of reuse types in cascade chains."""
        child_to_info = {}
        for parent, child, rtype, depth in reuse_chains:
            short = rtype.replace("IS_", "").replace("_FROM", "").replace("_OF", "")
            child_to_info[child] = {"parent": parent, "type": short, "depth": depth}

        patterns = Counter()
        for child, info in child_to_info.items():
            chain = [info["type"]]
            current = info["parent"]
            while current in child_to_info:
                chain.append(child_to_info[current]["type"])
                current = child_to_info[current]["parent"]
            chain.reverse()
            pattern = " → ".join(chain)
            patterns[pattern] += 1

        return patterns

    def _get_family_roots(self, family_name):
        query = f"""
        MATCH (m:Model)
        WHERE m.id STARTS WITH $prefix
          AND NOT (m)-[:{LINEAGE_RELS}]->()
        RETURN m.id AS id
        """
        with self.driver.session() as session:
            result = session.run(query, prefix=family_name + "/")
            return [r["id"] for r in result]

    def _get_task_baselines(self):
        query = """
        MATCH (m:Model)-[:SUITABLE_FOR]->(t:SETask)
        RETURN t.id AS tid, t.label AS name, count(DISTINCT m) AS total
        """
        with self.driver.session() as session:
            result = session.run(query)
            return {r["tid"]: {"name": r["name"] or r["tid"], "total": r["total"]}
                    for r in result}

    # ══════════════════════════════════════════════════════════
    #  PART 2 — DEGREE DISTRIBUTION / POWER-LAW ANALYSIS
    # ══════════════════════════════════════════════════════════

    def degree_distribution_analysis(self, export_figures=False, output_dir="."):
        """
        Compute degree distribution of the lineage graph.

        KEY DESIGN DECISION:
        - SEModel nodes are leaf-level SE descendants of Model nodes.
        - An SEModel→Model edge DOES count toward the parent Model's
          out-degree (it represents real reuse).
        - But SEModel nodes are NOT added to the degree distribution
          as independent nodes, because they have no derived lineage
          of their own. Including them would artificially inflate the
          zero-degree count and skew the distribution.
        """
        print(f"\n{'='*70}")
        print(f"  LINEAGE GRAPH DEGREE DISTRIBUTION ANALYSIS")
        print(f"{'='*70}\n")

        # ── Step 1: Get Model→Model edges (the core lineage graph) ──
        print("  [1/6] Querying Model→Model lineage edges ...")
        query_model_edges = f"""
        MATCH (child:Model)-[r:{LINEAGE_RELS}]->(parent:Model)
        RETURN child.id AS child_id, parent.id AS parent_id, type(r) AS rtype
        """
        with self.driver.session() as session:
            result = session.run(query_model_edges)
            model_edges = [(r["child_id"], r["parent_id"], r["rtype"]) for r in result]

        print(f"         {len(model_edges):,} Model→Model edges found")

        # # ── Step 2: Get SEModel→Model edges (leaf descendants) ──
        # print("  [2/6] Querying SEModel→Model lineage edges ...")
        # query_se_edges = f"""
        # MATCH (child:SEModel)-[r:{LINEAGE_RELS}]->(parent:Model)
        # WHERE NOT child:Model
        # RETURN child.id AS child_id, parent.id AS parent_id, type(r) AS rtype
        # """
        # with self.driver.session() as session:
        #     result = session.run(query_se_edges)
        #     se_edges = [(r["child_id"], r["parent_id"], r["rtype"]) for r in result]

        # print(f"         {len(se_edges):,} SEModel→Model edges found")

        # ── Step 3: Compute degrees for Model nodes only ──
        # SEModel edges count toward parent out-degree but SEModel nodes
        # themselves are excluded from the distribution.
        print("  [3/6] Computing degree distributions (Model nodes only) ...")

        out_degree = Counter()   # parent Model → how many children (Model + SEModel)
        in_degree = Counter()    # child Model → how many parents
        model_nodes = set()      # only Model nodes, NOT SEModel

        # Model→Model edges: both sides are Model nodes
        for child, parent, rtype in model_edges:
            out_degree[parent] += 1
            in_degree[child] += 1
            model_nodes.add(child)
            model_nodes.add(parent)

        # SEModel→Model edges: only the parent (Model) side matters
        # The SEModel child counts toward parent's out-degree
        # but is NOT added to model_nodes
        se_model_ids = set()
        for child, parent, rtype in se_edges:
            out_degree[parent] += 1  # parent gains a descendant
            se_model_ids.add(child)
            model_nodes.add(parent)  # ensure parent is in the set

        # Include zero-degree Model nodes
        for node in model_nodes:
            if node not in out_degree:
                out_degree[node] = 0
            if node not in in_degree:
                in_degree[node] = 0

        out_values = [out_degree[n] for n in model_nodes]
        in_values = [in_degree[n] for n in model_nodes]

        print(f"         {len(model_nodes):,} Model nodes in lineage graph")
        print(f"         {len(se_model_ids):,} SEModel leaf nodes (excluded from distribution)")
        print(f"         {len(model_edges) + len(se_edges):,} total edges "
              f"({len(model_edges):,} Model→Model + {len(se_edges):,} SEModel→Model)")

        # ── Step 4: Basic statistics ──
        print("\n  [4/6] Computing statistics ...")
        out_nonzero = [v for v in out_values if v > 0]
        in_nonzero = [v for v in in_values if v > 0]

        stats = {
            "model_nodes": len(model_nodes),
            "se_model_leaves": len(se_model_ids),
            "total_edges": len(model_edges) + len(se_edges),
            "model_model_edges": len(model_edges),
            "semodel_model_edges": len(se_edges),
            "out_degree": {
                "mean": sum(out_values)/len(out_values) if out_values else 0,
                "median": sorted(out_values)[len(out_values)//2] if out_values else 0,
                "max": max(out_values) if out_values else 0,
                "zero_pct": sum(1 for v in out_values if v == 0)/len(out_values)*100,
                "gt10_pct": sum(1 for v in out_values if v > 10)/len(out_values)*100,
                "gt50_pct": sum(1 for v in out_values if v > 50)/len(out_values)*100,
            },
            "in_degree": {
                "mean": sum(in_values)/len(in_values) if in_values else 0,
                "median": sorted(in_values)[len(in_values)//2] if in_values else 0,
                "max": max(in_values) if in_values else 0,
                "zero_pct": sum(1 for v in in_values if v == 0)/len(in_values)*100,
                "multi_parent_pct": sum(1 for v in in_values if v > 1)/len(in_values)*100,
            }
        }

        print(f"\n  OUT-DEGREE (descendants — reuse popularity)")
        print(f"  Model nodes only; SEModel leaf edges counted toward parent")
        print(f"  {'─'*50}")
        print(f"  Model nodes:         {stats['model_nodes']:>10,}")
        print(f"  SEModel leaves:      {stats['se_model_leaves']:>10,}  (excluded)")
        print(f"  Mean out-degree:     {stats['out_degree']['mean']:>10.2f}")
        print(f"  Median out-degree:   {stats['out_degree']['median']:>10}")
        print(f"  Max out-degree:      {stats['out_degree']['max']:>10}")
        print(f"  Zero out-degree:     {stats['out_degree']['zero_pct']:>9.1f}%")
        print(f"  Out-degree > 10:     {stats['out_degree']['gt10_pct']:>9.1f}%")
        print(f"  Out-degree > 50:     {stats['out_degree']['gt50_pct']:>9.1f}%")

        print(f"\n  IN-DEGREE (parents — derivation sources)")
        print(f"  {'─'*50}")
        print(f"  Mean in-degree:      {stats['in_degree']['mean']:>10.2f}")
        print(f"  Median in-degree:    {stats['in_degree']['median']:>10}")
        print(f"  Max in-degree:       {stats['in_degree']['max']:>10}")
        print(f"  Zero in-degree:      {stats['in_degree']['zero_pct']:>9.1f}%  (root models)")
        print(f"  Multi-parent:        {stats['in_degree']['multi_parent_pct']:>9.1f}%  (merged models)")

        # ── Step 5: Top hub models ──
        print(f"\n  [5/6] Identifying hub models ...")
        top_hubs = sorted(out_degree.items(), key=lambda x: x[1], reverse=True)[:20]

        # Enrich with SE task info
        hub_ids = [h[0] for h in top_hubs]
        hub_tasks = self._get_model_tasks(hub_ids)

        # For each hub, break down how many children are Model vs SEModel
        hub_se_child_counts = {}
        for child, parent, rtype in se_edges:
            hub_se_child_counts[parent] = hub_se_child_counts.get(parent, 0) + 1

        print(f"\n  TOP 20 HUB MODELS (by out-degree / reuse count)")
        print(f"  {'─'*80}")
        print(f"  {'#':<4} {'Model ID':<40} {'Out':>5} {'→Mod':>5} {'→SE':>5} {'SE Tasks'}")
        print(f"  {'─'*4} {'─'*40} {'─'*5} {'─'*5} {'─'*5} {'─'*20}")
        for i, (mid, deg) in enumerate(top_hubs, 1):
            short = mid[:40] if len(mid) > 40 else mid
            se_children = hub_se_child_counts.get(mid, 0)
            model_children = deg - se_children
            tasks = hub_tasks.get(mid, [])
            task_str = ", ".join(tasks[:3])
            if len(tasks) > 3:
                task_str += f" (+{len(tasks)-3})"
            se_marker = "★" if tasks else " "
            print(f"  {i:<4} {short:<40} {deg:>5} {model_children:>5} "
                  f"{se_children:>5} {se_marker} {task_str}")

        # ── Step 6: Power-law fitting ──
        print(f"\n  [6/6] Fitting distributions ...")
        fit_results = self._fit_powerlaw(out_nonzero, "out-degree")

        # ── Export data for plotting ──
        if export_figures:
            self._export_degree_data(out_values, in_values, output_dir)
            self._export_fitting_script(output_dir)

        # ── Thesis summary ──
        print(f"\n{'='*70}")
        print(f"  THESIS-READY SUMMARY")
        print(f"{'='*70}")
        print(f"""
  The lineage graph contains {stats['model_nodes']:,} Model nodes connected by
  {stats['total_edges']:,} reuse edges ({stats['model_model_edges']:,} Model→Model +
  {stats['semodel_model_edges']:,} SEModel→Model). An additional {stats['se_model_leaves']:,}
  SEModel leaf nodes contribute to parent out-degrees but are excluded
  from the degree distribution as they have no derived lineage.

  The out-degree distribution (number of direct descendants per Model
  node) has mean {stats['out_degree']['mean']:.2f} and median
  {stats['out_degree']['median']}, with {stats['out_degree']['zero_pct']:.1f}% of models
  having no descendants and only {stats['out_degree']['gt10_pct']:.1f}% having more
  than 10. The maximum out-degree is {stats['out_degree']['max']}, held by
  {top_hubs[0][0] if top_hubs else 'N/A'}.

  {fit_results.get('summary', 'Power-law fitting requires the powerlaw package.')}

  {stats['in_degree']['multi_parent_pct']:.1f}% of models have multiple parents
  (merged models), while {stats['in_degree']['zero_pct']:.1f}% have no parent
  (root/original models).
""")

        return {"stats": stats, "top_hubs": top_hubs, "fit": fit_results}

    def _get_model_tasks(self, model_ids):
        """Get SE tasks for a list of models."""
        query = """
        UNWIND $ids AS mid
        MATCH (m:Model {id: mid})-[:SUITABLE_FOR]->(t:SETask)
        RETURN m.id AS model_id, collect(DISTINCT t.label) AS tasks
        """
        with self.driver.session() as session:
            result = session.run(query, ids=model_ids)
            return {r["model_id"]: r["tasks"] for r in result}

    def _fit_powerlaw(self, data, label):
        """Fit power-law and log-normal to degree data."""
        try:
            import powerlaw
        except ImportError:
            msg = ("  [!] Install 'powerlaw' package for distribution fitting:\n"
                   "      pip install powerlaw")
            print(msg)
            return {"summary": "Power-law fitting skipped (install: pip install powerlaw)"}

        if len(data) < 10:
            return {"summary": "Too few data points for distribution fitting."}

        fit = powerlaw.Fit(data, discrete=True)
        alpha = fit.power_law.alpha
        xmin = fit.power_law.xmin
        ks_d = fit.power_law.D

        # Compare power-law vs log-normal
        R, p = fit.distribution_compare('power_law', 'lognormal')

        if p < 0.05:
            if R > 0:
                verdict = "power-law preferred over log-normal"
            else:
                verdict = "log-normal preferred over power-law"
        else:
            verdict = "inconclusive (cannot distinguish power-law from log-normal)"

        summary = (f"Power-law fit for {label}: α = {alpha:.2f}, "
                   f"x_min = {xmin}, KS distance = {ks_d:.3f}. "
                   f"Comparison with log-normal: R = {R:.3f}, p = {p:.4f} → {verdict}.")

        print(f"\n  DISTRIBUTION FITTING ({label})")
        print(f"  {'─'*50}")
        print(f"  Power-law exponent (α):   {alpha:.3f}")
        print(f"  x_min:                    {xmin}")
        print(f"  KS distance:              {ks_d:.4f}")
        print(f"  vs Log-normal:  R={R:.3f}, p={p:.4f}")
        print(f"  Verdict:        {verdict}")

        return {
            "alpha": alpha, "xmin": xmin, "ks_d": ks_d,
            "R": R, "p": p, "verdict": verdict,
            "summary": summary
        }

    def _export_degree_data(self, out_values, in_values, output_dir):
        """Export raw degree data as CSV for external plotting."""
        out_path = os.path.join(output_dir, "lineage_out_degree.csv")
        in_path = os.path.join(output_dir, "lineage_in_degree.csv")

        with open(out_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["degree", "count"])
            for deg, count in sorted(Counter(out_values).items()):
                w.writerow([deg, count])

        with open(in_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["degree", "count"])
            for deg, count in sorted(Counter(in_values).items()):
                w.writerow([deg, count])

        print(f"\n  Exported: {out_path}")
        print(f"  Exported: {in_path}")

    def _export_fitting_script(self, output_dir):
        """Export a Python script to generate the CCDF plot."""
        script_path = os.path.join(output_dir, "plot_degree_distribution.py")
        script = '''"""
Plot lineage degree distribution — CCDF with power-law and log-normal fits.
Run: python plot_degree_distribution.py
"""
import numpy as np
import matplotlib.pyplot as plt
import powerlaw
import csv

# Load data
degrees = []
with open("lineage_out_degree.csv") as f:
    reader = csv.DictReader(f)
    for row in reader:
        deg = int(row["degree"])
        count = int(row["count"])
        degrees.extend([deg] * count)

# Filter to nonzero
data = [d for d in degrees if d > 0]

# Fit
fit = powerlaw.Fit(data, discrete=True)
alpha = fit.power_law.alpha
xmin = fit.power_law.xmin
R, p = fit.distribution_compare('power_law', 'lognormal')

if p < 0.05:
    verdict = "Power-law preferred" if R > 0 else "Log-normal preferred"
else:
    verdict = "Inconclusive"

# Plot CCDF
fig, ax = plt.subplots(1, 1, figsize=(6, 4))

fit.plot_ccdf(ax=ax, color='steelblue', linewidth=2, label='Empirical')
fit.power_law.plot_ccdf(ax=ax, color='red', linestyle='--', linewidth=1.5,
                         label=f'Power-law (α={alpha:.2f})')
fit.lognormal.plot_ccdf(ax=ax, color='green', linestyle=':', linewidth=1.5,
                         label='Log-normal')

ax.set_xlabel("Out-degree (descendants)", fontsize=11)
ax.set_ylabel("P(X ≥ x)", fontsize=11)
ax.set_title(f"Lineage Graph Out-Degree CCDF\\n"
             f"(α={alpha:.2f}, verdict: {verdict}, KS p={p:.3f})",
             fontsize=10)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("lineage_degree_ccdf.png", dpi=300, bbox_inches="tight")
plt.savefig("lineage_degree_ccdf.pdf", bbox_inches="tight")
print(f"Saved: lineage_degree_ccdf.png / .pdf")
print(f"Alpha={alpha:.3f}, xmin={xmin}, R={R:.3f}, p={p:.4f}, verdict={verdict}")
'''
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(script)
        print(f"  Exported: {script_path}")
        print(f"  Run it:   python {script_path}")


# ══════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="HFSEKG Lineage Blast Analysis")
    parser.add_argument("mode", nargs="?", default="degree",
                        choices=["cascade", "degree", "both"],
                        help="cascade = lineage cascade for a model/family; "
                             "degree = power-law degree distribution; "
                             "both = run both (default: degree)")
    grp = parser.add_mutually_exclusive_group()
    grp.add_argument("--model",  help="Model ID (e.g., Qwen/Qwen2.5-7B)")
    grp.add_argument("--family", help="Family name (e.g., Qwen)")

    parser.add_argument("--neo4j-uri",  default=DEFAULT_URI)
    parser.add_argument("--neo4j-user", default=DEFAULT_USER)
    parser.add_argument("--neo4j-pass", default=DEFAULT_PASS)
    parser.add_argument("--export-figures", action="store_true",
                        help="Export CSV data and plotting script")
    parser.add_argument("--output-dir", default=".", help="Output directory")
    args = parser.parse_args()

    try:
        analyzer = LineageBlastAnalyzer(args.neo4j_uri, args.neo4j_user, args.neo4j_pass)
    except AuthError:
        print("Neo4j authentication failed. Re-run with --neo4j-user/--neo4j-pass "
              "or set NEO4J_USER and NEO4J_PASS in the environment.")
        sys.exit(1)
    try:
        if args.mode in ("cascade", "both"):
            if not args.model and not args.family:
                print("Error: cascade mode requires --model or --family")
                sys.exit(1)
            analyzer.cascade_analysis(model_id=args.model, family_name=args.family)

        if args.mode in ("degree", "both"):
            analyzer.degree_distribution_analysis(
                export_figures=args.export_figures,
                output_dir=args.output_dir)
    finally:
        analyzer.close()


if __name__ == "__main__":
    main()
