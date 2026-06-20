"""
Power-Law Distribution Analysis for the PTM4SE Knowledge Graph
==============================================================

Two analyses:
  1. Model-Only Lineage Network (replication of Yang et al.)
     - Edges: IS_FINETUNED_FROM, IS_QUANTIZED_FROM, IS_ADAPTER_OF, IS_MERGE_OF
     - Degree = number of derivative models (out-degree of base model)

  2. Full Artifact Ecosystem Network (novel contribution)
     - All relationships connected to models (lineage + datasets + papers + 
       spaces + collections + benchmarks)
     - Degree = total ecosystem footprint of each model

Requirements:
  pip install neo4j powerlaw matplotlib numpy scipy
  
Usage:
  1. Update NEO4J_URI, NEO4J_USER, NEO4J_PASS below
  2. python power_law_analysis.py
  3. Outputs: plots (PDF) + console summary table
"""

import sys
import warnings
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from collections import defaultdict

try:
    import powerlaw
except ImportError:
    sys.exit("Install powerlaw: pip install powerlaw")

try:
    from neo4j import GraphDatabase
except ImportError:
    sys.exit("Install neo4j driver: pip install neo4j")

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────
# CONFIG – update these for your environment
# ──────────────────────────────────────────────
NEO4J_URI  = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASS = "01234567"


# ──────────────────────────────────────────────
# CYPHER QUERIES
# ──────────────────────────────────────────────

# ---------- ANALYSIS 1: Model-Only Lineage Network ----------
# Out-degree: how many models are derived FROM each base model
# This directly replicates Yang et al.'s M-network analysis
QUERY_MODEL_LINEAGE_OUT = """
MATCH (base:SEModel)<-[r:IS_FINETUNED_FROM|IS_QUANTIZED_FROM|IS_ADAPTER_OF|IS_MERGE_OF]-(derived:Model)
RETURN base.id AS node_id, base.name AS name, COUNT(DISTINCT derived) AS degree
ORDER BY degree DESC
"""

# In-degree: how many base models each model depends on
QUERY_MODEL_LINEAGE_IN = """
MATCH (m:SEModel)-[r:IS_FINETUNED_FROM|IS_QUANTIZED_FROM|IS_ADAPTER_OF|IS_MERGE_OF]->(base:Model)
RETURN m.id AS node_id, m.name AS name, COUNT(DISTINCT base) AS degree
ORDER BY degree DESC
"""

# ---------- ANALYSIS 2: Full Artifact Ecosystem (Model-Centric) ----------
# Total degree of each model across ALL relationship types
# This is the novel contribution: ecosystem footprint of a model
QUERY_FULL_ECOSYSTEM = """
MATCH (m:SEModel)
OPTIONAL MATCH (m)<-[r1:IS_FINETUNED_FROM|IS_QUANTIZED_FROM|IS_ADAPTER_OF|IS_MERGE_OF]-(derivative:Model)
OPTIONAL MATCH (m)-[:TRAINED_ON]->(d:Dataset)
OPTIONAL MATCH (m)-[:CITES]->(p:Paper)
OPTIONAL MATCH (m)<-[:USES_MODEL]-(s:Space)
OPTIONAL MATCH (m)<-[:CONTAINS]-(c:Collection)
OPTIONAL MATCH (m)-[:EVALUATED_ON]->(b:Benchmark)
OPTIONAL MATCH (m)-[:SUITABLE_FOR]->(t:SETask)
WITH m,
     COUNT(DISTINCT derivative) AS derivatives,
     COUNT(DISTINCT d) AS datasets,
     COUNT(DISTINCT p) AS papers,
     COUNT(DISTINCT s) AS spaces,
     COUNT(DISTINCT c) AS collections,
     COUNT(DISTINCT b) AS benchmarks,
     COUNT(DISTINCT t) AS se_tasks
WITH m,
     derivatives + datasets + papers + spaces + collections + benchmarks + se_tasks AS total_degree,
     derivatives, datasets, papers, spaces, collections, benchmarks, se_tasks
WHERE total_degree > 0
RETURN m.id AS node_id,
       m.name AS name,
       total_degree AS degree,
       derivatives, datasets, papers, spaces, collections, benchmarks, se_tasks
ORDER BY total_degree DESC
"""

# ---------- ANALYSIS 2b: Per-relationship-type degree distributions ----------
# Useful to see which relationship types individually follow power-law
QUERY_DERIVATIVES_PER_MODEL = """
MATCH (base:Model)<-[:IS_FINETUNED_FROM|IS_QUANTIZED_FROM|IS_ADAPTER_OF|IS_MERGE_OF]-(d:Model)
RETURN base.id AS node_id, COUNT(DISTINCT d) AS degree
"""

QUERY_SPACES_PER_MODEL = """
MATCH (m:Model)<-[:USES_MODEL]-(s:Space)
RETURN m.id AS node_id, COUNT(DISTINCT s) AS degree
"""

QUERY_COLLECTIONS_PER_MODEL = """
MATCH (m:Model)<-[:CONTAINS]-(c:Collection)
RETURN m.id AS node_id, COUNT(DISTINCT c) AS degree
"""

QUERY_DATASETS_PER_MODEL = """
MATCH (m:Model)-[:TRAINED_ON]->(d:Dataset)
RETURN m.id AS node_id, COUNT(DISTINCT d) AS degree
"""

QUERY_LIKES_PER_MODEL = """
MATCH (m:Model)<-[:LIKES]-(u:User)
RETURN m.id AS node_id, COUNT(DISTINCT u) AS degree
"""

QUERY_PAPERS_PER_MODEL = """
MATCH (m:Model)-[:CITES]->(p:Paper)
RETURN m.id AS node_id, COUNT(DISTINCT p) AS degree
"""


# ──────────────────────────────────────────────
# HELPER FUNCTIONS
# ──────────────────────────────────────────────

def fetch_degrees(driver, query):
    """Run a Cypher query and return the degree column as a list."""
    with driver.session() as session:
        result = session.run(query)
        records = list(result)
    degrees = [r["degree"] for r in records if r["degree"] is not None and r["degree"] > 0]
    return degrees


def fetch_full_records(driver, query):
    """Run a Cypher query and return full records as list of dicts."""
    with driver.session() as session:
        result = session.run(query)
        return [dict(r) for r in result]


def fit_power_law(degrees, label=""):
    """
    Fit power-law distribution and compare against alternatives.
    
    Returns a dict with fit statistics.
    Following Clauset, Shalizi & Newman (2009) methodology:
      - Estimate alpha and xmin via MLE + KS-minimization
      - Compare power-law vs lognormal and exponential via likelihood ratio
    """
    if len(degrees) < 30:
        print(f"  [{label}] Too few data points ({len(degrees)}) for reliable power-law fit. Skipping.")
        return None
    
    data = np.array(degrees, dtype=float)
    
    # Fit power-law (discrete=True since degrees are integers)
    fit = powerlaw.Fit(data, discrete=True, verbose=False)
    
    # Compare against alternative distributions
    # Positive R => power-law is better; p < 0.05 => significant
    comparisons = {}
    for alt in ['lognormal', 'exponential', 'truncated_power_law']:
        try:
            R, p = fit.distribution_compare('power_law', alt, normalized_ratio=True)
            comparisons[alt] = {'R': R, 'p': p}
        except Exception:
            comparisons[alt] = {'R': float('nan'), 'p': float('nan')}
    
    stats = {
        'label': label,
        'n': len(data),
        'alpha': fit.alpha,
        'xmin': fit.xmin,
        'sigma': fit.sigma,  # standard error of alpha
        'max_degree': int(data.max()),
        'mean_degree': float(data.mean()),
        'median_degree': float(np.median(data)),
        'comparisons': comparisons,
        'fit_object': fit,
    }
    
    return stats


def print_results(stats):
    """Pretty-print the power-law fit results."""
    if stats is None:
        return
    
    print(f"\n{'='*70}")
    print(f"  {stats['label']}")
    print(f"{'='*70}")
    print(f"  N (nodes with degree > 0) : {stats['n']}")
    print(f"  Max degree                : {stats['max_degree']}")
    print(f"  Mean degree               : {stats['mean_degree']:.2f}")
    print(f"  Median degree             : {stats['median_degree']:.1f}")
    print(f"  ──────────────────────────────────────────")
    print(f"  Power-law exponent (α)    : {stats['alpha']:.4f}")
    print(f"  xmin                      : {stats['xmin']}")
    print(f"  Standard error (σ)        : {stats['sigma']:.4f}")
    print(f"  ──────────────────────────────────────────")
    print(f"  Distribution Comparisons (power-law vs alternative):")
    print(f"  {'Alternative':<25} {'R':>8} {'p-value':>10}  {'Verdict'}")
    print(f"  {'─'*65}")
    for alt, vals in stats['comparisons'].items():
        if np.isnan(vals['R']):
            verdict = "N/A"
        elif vals['p'] > 0.05:
            verdict = "Inconclusive (p > 0.05)"
        elif vals['R'] > 0:
            verdict = "✓ Power-law preferred"
        else:
            verdict = f"✗ {alt} preferred"
        print(f"  {alt:<25} {vals['R']:>8.4f} {vals['p']:>10.4f}  {verdict}")


def plot_ccdf(all_stats, filename="power_law_ccdf.pdf"):
    """
    Plot CCDF (complementary cumulative distribution function) for all networks.
    Log-log plot: if power-law holds, CCDF appears as a straight line.
    """
    # Filter out None entries
    valid = [s for s in all_stats if s is not None]
    
    if not valid:
        print("No valid fits to plot.")
        return
    
    n_plots = len(valid)
    cols = min(3, n_plots)
    rows = (n_plots + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    if n_plots == 1:
        axes = [axes]
    else:
        axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]
    
    colors = plt.cm.Set2(np.linspace(0, 1, 8))
    
    for idx, stats in enumerate(valid):
        ax = axes[idx]
        fit = stats['fit_object']
        
        # Plot empirical CCDF
        fit.plot_ccdf(ax=ax, color=colors[idx % len(colors)], linewidth=2, label='Empirical')
        
        # Plot fitted power-law CCDF
        fit.power_law.plot_ccdf(
            ax=ax, color='red', linestyle='--', linewidth=1.5,
            label=f'Power-law (α={stats["alpha"]:.2f})'
        )
        
        ax.set_title(stats['label'], fontsize=11, fontweight='bold')
        ax.set_xlabel('Degree (k)', fontsize=10)
        ax.set_ylabel('P(X ≥ k)', fontsize=10)
        ax.legend(fontsize=8, loc='lower left')
        ax.grid(True, alpha=0.3, which='both')
    
    # Hide unused subplots
    for idx in range(n_plots, len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"\n  Plot saved to: {filename}")


def plot_degree_histogram(all_stats, filename="degree_distributions.pdf"):
    """
    Plot degree distributions as log-binned histograms (PDF).
    Useful complementary view alongside the CCDF plot.
    """
    valid = [s for s in all_stats if s is not None]
    if not valid:
        return
    
    n_plots = len(valid)
    cols = min(3, n_plots)
    rows = (n_plots + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    if n_plots == 1:
        axes = [axes]
    else:
        axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]
    
    colors = plt.cm.Set2(np.linspace(0, 1, 8))
    
    for idx, stats in enumerate(valid):
        ax = axes[idx]
        fit = stats['fit_object']
        
        # Plot empirical PDF
        fit.plot_pdf(ax=ax, color=colors[idx % len(colors)], linewidth=2, label='Empirical')
        
        # Plot fitted power-law PDF
        fit.power_law.plot_pdf(
            ax=ax, color='red', linestyle='--', linewidth=1.5,
            label=f'Power-law (α={stats["alpha"]:.2f})'
        )
        
        ax.set_title(stats['label'], fontsize=11, fontweight='bold')
        ax.set_xlabel('Degree (k)', fontsize=10)
        ax.set_ylabel('P(k)', fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, which='both')
    
    for idx in range(n_plots, len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"  Plot saved to: {filename}")


def generate_summary_table(all_stats, filename="power_law_summary.csv"):
    """Export a summary table suitable for a thesis/paper."""
    import csv
    
    valid = [s for s in all_stats if s is not None]
    if not valid:
        return
    
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        # Header
        writer.writerow([
            'Network', 'N', 'Max Degree', 'Mean Degree', 'Median Degree',
            'Alpha', 'xmin', 'Sigma',
            'vs Lognormal R', 'vs Lognormal p',
            'vs Exponential R', 'vs Exponential p',
            'vs Trunc PL R', 'vs Trunc PL p',
            'Power-Law Supported?'
        ])
        
        for s in valid:
            # Determine if power-law is supported:
            # Conservative: power-law preferred over exponential AND 
            # not significantly worse than lognormal
            c = s['comparisons']
            exp_ok = c.get('exponential', {}).get('R', 0) > 0 and c.get('exponential', {}).get('p', 1) < 0.05
            ln_ok = c.get('lognormal', {}).get('R', 0) >= 0 or c.get('lognormal', {}).get('p', 1) > 0.05
            supported = "Yes" if exp_ok else ("Partial" if ln_ok else "No")
            
            writer.writerow([
                s['label'], s['n'], s['max_degree'],
                f"{s['mean_degree']:.2f}", f"{s['median_degree']:.1f}",
                f"{s['alpha']:.4f}", s['xmin'], f"{s['sigma']:.4f}",
                f"{c.get('lognormal', {}).get('R', 'N/A'):.4f}" if isinstance(c.get('lognormal', {}).get('R'), float) else 'N/A',
                f"{c.get('lognormal', {}).get('p', 'N/A'):.4f}" if isinstance(c.get('lognormal', {}).get('p'), float) else 'N/A',
                f"{c.get('exponential', {}).get('R', 'N/A'):.4f}" if isinstance(c.get('exponential', {}).get('R'), float) else 'N/A',
                f"{c.get('exponential', {}).get('p', 'N/A'):.4f}" if isinstance(c.get('exponential', {}).get('p'), float) else 'N/A',
                f"{c.get('truncated_power_law', {}).get('R', 'N/A'):.4f}" if isinstance(c.get('truncated_power_law', {}).get('R'), float) else 'N/A',
                f"{c.get('truncated_power_law', {}).get('p', 'N/A'):.4f}" if isinstance(c.get('truncated_power_law', {}).get('p'), float) else 'N/A',
                supported,
            ])
    
    print(f"  Summary table saved to: {filename}")


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────

def main():
    print("="*70)
    print("  Power-Law Distribution Analysis for PTM4SE Knowledge Graph")
    print("="*70)
    
    # Connect to Neo4j
    try:
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))
        # Verify connection
        with driver.session() as session:
            session.run("RETURN 1")
        print(f"\n  Connected to Neo4j at {NEO4J_URI}")
    except Exception as e:
        sys.exit(f"Failed to connect to Neo4j: {e}")
    
    all_stats = []
    
    # ─── ANALYSIS 1: Model-Only Lineage (Yang et al. replication) ───
    print("\n\n" + "─"*70)
    print("  ANALYSIS 1: Model-Only Lineage Network (Yang et al. replication)")
    print("─"*70)
    
    # 1a. Out-degree (number of derivatives per base model)
    print("\n  Fetching model lineage out-degrees...")
    degrees_out = fetch_degrees(driver, QUERY_MODEL_LINEAGE_OUT)
    print(f"  Retrieved {len(degrees_out)} models with at least 1 derivative")
    stats_out = fit_power_law(degrees_out, "Model Lineage: Out-Degree (Derivatives)")
    print_results(stats_out)
    all_stats.append(stats_out)
    
    # 1b. In-degree (number of base models per derived model)
    print("\n  Fetching model lineage in-degrees...")
    degrees_in = fetch_degrees(driver, QUERY_MODEL_LINEAGE_IN)
    print(f"  Retrieved {len(degrees_in)} models with at least 1 base model")
    stats_in = fit_power_law(degrees_in, "Model Lineage: In-Degree (Base Models)")
    print_results(stats_in)
    all_stats.append(stats_in)
    
    # ─── ANALYSIS 2: Full Artifact Ecosystem ───
    print("\n\n" + "─"*70)
    print("  ANALYSIS 2: Full Artifact Ecosystem Network (Novel Contribution)")
    print("─"*70)
    
    # 2a. Total ecosystem degree
    print("\n  Fetching full ecosystem degrees...")
    degrees_eco = fetch_degrees(driver, QUERY_FULL_ECOSYSTEM)
    print(f"  Retrieved {len(degrees_eco)} models with at least 1 ecosystem connection")
    stats_eco = fit_power_law(degrees_eco, "Full Ecosystem: Total Degree")
    print_results(stats_eco)
    all_stats.append(stats_eco)
    
    # Print top-10 models by ecosystem degree
    print("\n  Top-10 Models by Ecosystem Footprint:")
    print(f"  {'Rank':<5} {'Model ID':<45} {'Total':>6} {'Deriv':>6} {'Data':>5} {'Paper':>6} {'Space':>6} {'Coll':>5} {'Bench':>6} {'Task':>5}")
    print(f"  {'─'*100}")
    records = fetch_full_records(driver, QUERY_FULL_ECOSYSTEM)
    for i, r in enumerate(records[:10]):
        print(f"  {i+1:<5} {str(r['node_id'])[:44]:<45} {r['degree']:>6} {r['derivatives']:>6} {r['datasets']:>5} {r['papers']:>6} {r['spaces']:>6} {r['collections']:>5} {r['benchmarks']:>6} {r['se_tasks']:>5}")
    
    # ─── ANALYSIS 2b: Per-Relationship-Type Degree Distributions ───
    print("\n\n" + "─"*70)
    print("  ANALYSIS 2b: Per-Relationship-Type Degree Distributions")
    print("─"*70)
    
    per_rel_queries = {
        "Derivatives (lineage in-degree)": QUERY_DERIVATIVES_PER_MODEL,
        "Spaces (usage in-degree)": QUERY_SPACES_PER_MODEL,
        "Collections (membership)": QUERY_COLLECTIONS_PER_MODEL,
        "Likes (user engagement)": QUERY_LIKES_PER_MODEL,
        "Datasets (training)": QUERY_DATASETS_PER_MODEL,
        "Papers (citations)": QUERY_PAPERS_PER_MODEL,
    }
    
    per_rel_stats = []
    for label, query in per_rel_queries.items():
        print(f"\n  Fetching degrees for: {label}...")
        degrees = fetch_degrees(driver, query)
        print(f"  Retrieved {len(degrees)} nodes")
        s = fit_power_law(degrees, f"Per-Relationship: {label}")
        print_results(s)
        all_stats.append(s)
        per_rel_stats.append(s)
    
    # ─── PLOTS ───
    print("\n\n" + "─"*70)
    print("  GENERATING PLOTS")
    print("─"*70)
    
    # Main comparison plot: model-only vs full ecosystem
    main_stats = [s for s in [stats_out, stats_eco] if s is not None]
    if main_stats:
        plot_ccdf(main_stats, "power_law_main_comparison.pdf")
        plot_degree_histogram(main_stats, "degree_dist_main_comparison.pdf")
    
    # All networks CCDF
    plot_ccdf(all_stats, "power_law_all_networks.pdf")
    
    # Per-relationship breakdown
    valid_per_rel = [s for s in per_rel_stats if s is not None]
    if valid_per_rel:
        plot_ccdf(valid_per_rel, "power_law_per_relationship.pdf")
    
    # ─── SUMMARY TABLE ───
    print("\n\n" + "─"*70)
    print("  SUMMARY TABLE (for thesis)")
    print("─"*70)
    generate_summary_table(all_stats, "power_law_summary.csv")
    
    # ─── FINAL CONSOLE SUMMARY ───
    print("\n\n" + "="*70)
    print("  FINAL SUMMARY")
    print("="*70)
    valid_all = [s for s in all_stats if s is not None]
    print(f"\n  {'Network':<45} {'N':>6} {'α':>7} {'xmin':>6} {'vs Exp':>8} {'vs LN':>8}")
    print(f"  {'─'*80}")
    for s in valid_all:
        exp_r = s['comparisons'].get('exponential', {}).get('R', float('nan'))
        ln_r = s['comparisons'].get('lognormal', {}).get('R', float('nan'))
        exp_str = f"{exp_r:>8.3f}" if not np.isnan(exp_r) else "     N/A"
        ln_str = f"{ln_r:>8.3f}" if not np.isnan(ln_r) else "     N/A"
        print(f"  {s['label']:<45} {s['n']:>6} {s['alpha']:>7.3f} {s['xmin']:>6} {exp_str} {ln_str}")
    
    print(f"\n  Interpretation guide:")
    print(f"    α (alpha) : Power-law exponent. Typical range 2-3 for scale-free networks.")
    print(f"    xmin      : Minimum degree above which power-law holds.")
    print(f"    vs Exp R  : Positive => power-law preferred over exponential.")
    print(f"    vs LN R   : Positive => power-law preferred over lognormal.")
    print(f"                (lognormal is the hardest alternative to rule out)")
    
    driver.close()
    print(f"\n  Done. All outputs saved to current directory.\n")


if __name__ == "__main__":
    main()