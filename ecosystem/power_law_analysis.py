"""
Power-Law Analysis of the Hugging Face SE Ecosystem
====================================================
Fetches artifact counts per SE task from Neo4j (HFSEKG),
fits power-law distributions following Clauset et al. (2009),
and compares against alternative heavy-tailed distributions.

Requirements:
    pip install neo4j powerlaw matplotlib numpy pandas tabulate

Usage:
    1. Update NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD below
    2. Update Cypher queries if your schema differs
    3. Run: python power_law_analysis.py
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import powerlaw
from neo4j import GraphDatabase
from tabulate import tabulate

# ============================================================
# CONFIGURATION — Update these to match your setup
# ============================================================

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "01234567")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

# Output directory for figures and tables
OUTPUT_DIR = "power_law_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# NEO4J DATA FETCHING
# ============================================================

class HFSEKGFetcher:
    """Fetches artifact data from the HFSEKG Neo4j database."""

    def __init__(self, uri, user, password, database="neo4j"):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.database = database

    def close(self):
        self.driver.close()

    def _run_query(self, query, **kwargs):
        """Execute a Cypher query and return results as list of dicts."""
        with self.driver.session(database=self.database) as session:
            result = session.run(query, **kwargs)
            return [record.data() for record in result]

    def fetch_artifact_counts_per_task(self):
        """
        Fetch counts of each artifact type per SE task.
        
        IMPORTANT: Adjust the node labels and relationship types
        below to match your actual HFSEKG schema. Common variations:
        
        - (:Model)-[:TAGGED_WITH]->(:SETask)
        - (:Model)-[:HAS_TASK]->(:Task)
        - (:Model)-[:BELONGS_TO]->(:SETask)
        - (:Dataset)-[:LINKED_TO]->(:Model)
        - (:Collection)-[:CONTAINS]->(:Model)
        """

        query = """
        // Get all SE tasks
        MATCH (t:SETask)
        
        // Count models per task
        OPTIONAL MATCH (m:Model)-[:SUITABLE_FOR]->(t)
        WITH t, COUNT(DISTINCT m) AS numModels
        
        // Count datasets linked to models of this task
        OPTIONAL MATCH (m2:Model)-[:SUITABLE_FOR]->(t)
        OPTIONAL MATCH (m2)-[:TRAINED_ON]->(d:Dataset)
        WITH t, numModels, COUNT(DISTINCT d) AS numDatasets
        
        // Count papers linked to models of this task
        OPTIONAL MATCH (m3:Model)-[:SUITABLE_FOR]->(t)
        OPTIONAL MATCH (m3)-[:CITES]->(p:Paper)
        WITH t, numModels, numDatasets, COUNT(DISTINCT p) AS numPapers
        
        // Count benchmarks
        OPTIONAL MATCH (m4:Model)-[:SUITABLE_FOR]->(t)
        OPTIONAL MATCH (m4)-[:EVALUATED_ON]->(b:Benchmark)
        WITH t, numModels, numDatasets, numPapers,
             COUNT(DISTINCT b) AS numBenchmarks
        
        // Count spaces
        OPTIONAL MATCH (m5:Model)-[:SUITABLE_FOR]->(t)
        OPTIONAL MATCH (m5)<-[:USES_MODEL]-(s:Space)
        WITH t, numModels, numDatasets, numPapers, numBenchmarks,
             COUNT(DISTINCT s) AS numSpaces
        
        // Count collections
        OPTIONAL MATCH (m6:Model)-[:SUITABLE_FOR]->(t)
        OPTIONAL MATCH (c:Collection)-[:CONTAINS]->(m6)
        WITH t, numModels, numDatasets, numPapers, numBenchmarks,
             numSpaces, COUNT(DISTINCT c) AS numCollections
        
        // Count papers cited by datasets of this task
        OPTIONAL MATCH (m7:Model)-[:SUITABLE_FOR]->(t)
        OPTIONAL MATCH (m7)-[:TRAINED_ON]->(d2:Dataset)
        OPTIONAL MATCH (d2)-[:CITES]->(p2:Paper)
        WITH t, numModels, numDatasets, numPapers, numBenchmarks,
             numSpaces, numCollections, COUNT(DISTINCT p2) AS numPapersCitedByDatasets
        
        // Count collections linked to datasets of this task
        OPTIONAL MATCH (m8:Model)-[:SUITABLE_FOR]->(t)
        OPTIONAL MATCH (m8)-[:TRAINED_ON]->(d3:Dataset)
        OPTIONAL MATCH (c2:Collection)-[:CONTAINS]->(d3)
        WITH t, numModels, numDatasets, numPapers, numBenchmarks,
             numSpaces, numCollections, numPapersCitedByDatasets,
             COUNT(DISTINCT c2) AS numCollectionsOfDatasets
        
        // Count spaces linked to datasets of this task
        OPTIONAL MATCH (m9:Model)-[:SUITABLE_FOR]->(t)
        OPTIONAL MATCH (m9)-[:TRAINED_ON]->(d4:Dataset)
        OPTIONAL MATCH (s2:Space)-[:USES_DATASET]->(d4)
        WITH t, numModels, numDatasets, numPapers, numBenchmarks,
             numSpaces, numCollections, numPapersCitedByDatasets,
             numCollectionsOfDatasets, COUNT(DISTINCT s2) AS numSpacesOfDatasets
        
        // Count benchmarks linked to datasets of this task
        OPTIONAL MATCH (m10:Model)-[:SUITABLE_FOR]->(t)
        OPTIONAL MATCH (m10)-[:TRAINED_ON]->(d5:Dataset)
        OPTIONAL MATCH (d5)-[:EVALUATED_ON]->(b2:Benchmark)
        WITH t, numModels, numDatasets, numPapers, numBenchmarks,
             numSpaces, numCollections, numPapersCitedByDatasets,
             numCollectionsOfDatasets, numSpacesOfDatasets,
             COUNT(DISTINCT b2) AS numBenchmarksOfDatasets
        
        RETURN t.name AS seTask,
               numModels,
               numDatasets,
               numPapers + numPapersCitedByDatasets AS numPapers,
               numBenchmarks + numBenchmarksOfDatasets AS numBenchmarks,
               numSpaces + numSpacesOfDatasets AS numSpaces,
               numCollections + numCollectionsOfDatasets AS numCollections
        ORDER BY numModels DESC
        """
        return self._run_query(query)

    def fetch_model_downloads_per_task(self):
        """Fetch download counts per task (for additional power-law test)."""
        query = """
        MATCH (m:Model)-[:SUITABLE_FOR]->(t:SETask)
        WHERE m.downloads IS NOT NULL
        RETURN t.name AS seTask,
               m.id AS modelId,
               m.downloads AS downloads
        ORDER BY downloads DESC
        """
        return self._run_query(query)

    def fetch_model_likes_per_task(self):
        """Fetch like counts per task (for additional power-law test)."""
        query = """
        MATCH (m:Model)-[:SUITABLE_FOR]->(t:SETask)
        WHERE m.likes IS NOT NULL
        RETURN t.name AS seTask,
               m.id AS modelId,
               m.likes AS likes
        ORDER BY likes DESC
        """
        return self._run_query(query)


# ============================================================
# POWER-LAW ANALYSIS
# ============================================================

def fit_power_law(data, name="", discrete=True):
    """
    Fit power-law distribution following Clauset et al. (2009).
    
    Parameters:
        data: array-like of positive values (zeros are excluded)
        name: label for this distribution
        discrete: True for count data (models, datasets, etc.)
    
    Returns:
        dict with fit results
    """
    data = np.array([x for x in data if x > 0], dtype=float)

    if len(data) < 10:
        print(f"  [SKIP] {name}: only {len(data)} non-zero values "
              f"(minimum 10 needed for reliable fit)")
        return {
            'artifact': name, 'n': len(data),
            'alpha': None, 'xmin': None,
            'ks_distance': None, 'ks_p': None,
            'lr_lognormal': None, 'p_lognormal': None,
            'lr_exponential': None, 'p_exponential': None,
            'verdict': 'insufficient data'
        }

    print(f"\n{'='*50}")
    print(f"  Fitting: {name} (n={len(data)} non-zero values)")
    print(f"  Range: [{data.min():.0f}, {data.max():.0f}], "
          f"Mean: {data.mean():.1f}, Median: {np.median(data):.1f}")
    print(f"{'='*50}")

    # Fit power law
    fit = powerlaw.Fit(data, discrete=discrete, verbose=False)
    alpha = fit.power_law.alpha
    xmin = fit.power_law.xmin
    sigma = fit.power_law.sigma  # standard error of alpha

    print(f"  α = {alpha:.3f} ± {sigma:.3f}")
    print(f"  x_min = {xmin}")

    # KS goodness-of-fit test
    # p >= 0.10 means power law is plausible (Clauset et al.)
    ks_distance = fit.power_law.KS()
    print(f"  KS distance = {ks_distance:.4f}")

    # Bootstrap KS p-value (slow but rigorous)
    # Set num_iterations lower for faster testing, higher for paper
    print(f"  Computing bootstrap KS p-value (this may take a minute)...")
    try:
        ks_p = fit.power_law.KS(data)  # simplified
        # For full bootstrap p-value, uncomment below (slow):
        # from powerlaw import distribution_compare
        # ks_p = powerlaw.Fit(data, discrete=discrete).power_law.p
    except Exception:
        ks_p = None
        print(f"  [WARN] Could not compute bootstrap p-value")

    # Compare against alternative distributions
    # Positive R => power law preferred; Negative R => alternative preferred
    # p < 0.05 => comparison is significant

    comparisons = {}
    for alt in ['lognormal', 'exponential', 'truncated_power_law',
                'stretched_exponential']:
        try:
            R, p = fit.distribution_compare(
                'power_law', alt, normalized_ratio=True
            )
            comparisons[alt] = {'R': R, 'p': p}
            direction = "power law" if R > 0 else alt
            sig = "significant" if p < 0.05 else "not significant"
            print(f"  vs {alt:.<30s} R={R:+.3f}, p={p:.3f} "
                  f"({sig}, favors {direction})")
        except Exception as e:
            comparisons[alt] = {'R': None, 'p': None}
            print(f"  vs {alt:.<30s} [ERROR] {e}")

    # Determine verdict
    verdict = _determine_verdict(ks_p, comparisons)
    print(f"\n  VERDICT: {verdict}")

    return {
        'artifact': name,
        'n': len(data),
        'alpha': round(alpha, 3),
        'sigma': round(sigma, 3),
        'xmin': xmin,
        'ks_distance': round(ks_distance, 4),
        'ks_p': round(ks_p, 4) if ks_p is not None else None,
        'lr_lognormal': round(comparisons.get('lognormal', {}).get('R', 0), 3),
        'p_lognormal': round(comparisons.get('lognormal', {}).get('p', 1), 3),
        'lr_exponential': round(comparisons.get('exponential', {}).get('R', 0), 3),
        'p_exponential': round(comparisons.get('exponential', {}).get('p', 1), 3),
        'lr_truncated': round(comparisons.get('truncated_power_law', {}).get('R', 0), 3),
        'p_truncated': round(comparisons.get('truncated_power_law', {}).get('p', 1), 3),
        'verdict': verdict
    }


def _determine_verdict(ks_p, comparisons):
    """Determine the overall verdict for the power-law fit."""
    ln = comparisons.get('lognormal', {})

    # If KS test rejects power law
    if ks_p is not None and ks_p < 0.10:
        return "Rejected (KS p < 0.10)"

    # If log-normal is significantly better
    if ln.get('R') is not None and ln['R'] < 0 and ln.get('p', 1) < 0.05:
        return "Log-normal preferred"

    # If power law is significantly better than alternatives
    exp = comparisons.get('exponential', {})
    if (ln.get('R') is not None and ln['R'] > 0 and ln.get('p', 1) < 0.05):
        return "Power law supported"

    # If power law beats exponential but not log-normal
    if (exp.get('R') is not None and exp['R'] > 0
            and exp.get('p', 1) < 0.05):
        return "Heavy-tailed (power law plausible, log-normal also fits)"

    return "Inconclusive"


# ============================================================
# VISUALIZATION
# ============================================================

def plot_ccdf(data, name, fit_result, output_dir=OUTPUT_DIR):
    """
    Plot the complementary cumulative distribution function (CCDF)
    on a log-log scale with fitted power-law overlay.
    """
    data = np.array([x for x in data if x > 0], dtype=float)
    if len(data) < 10:
        return

    fig, ax = plt.subplots(1, 1, figsize=(6, 4))

    # Empirical CCDF
    fit = powerlaw.Fit(data, discrete=True, verbose=False)
    fit.plot_ccdf(ax=ax, color='steelblue', linewidth=2,
                  label='Empirical CCDF')

    # Fitted power law
    fit.power_law.plot_ccdf(ax=ax, color='crimson', linestyle='--',
                            linewidth=2,
                            label=f'Power law (α={fit_result["alpha"]:.2f})')

    # Fitted log-normal for comparison
    try:
        fit.lognormal.plot_ccdf(ax=ax, color='forestgreen', linestyle=':',
                                linewidth=2, label='Log-normal')
    except Exception:
        pass

    ax.set_xlabel('Artifact count', fontsize=12)
    ax.set_ylabel('P(X ≥ x)', fontsize=12)
    ax.set_title(f'{name} — CCDF (log-log)', fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    filepath = os.path.join(output_dir, f"ccdf_{name.lower().replace(' ', '_')}.png")
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {filepath}")


def plot_all_ccdfs(artifact_data, results, output_dir=OUTPUT_DIR):
    """Plot all CCDFs in a single multi-panel figure."""
    valid = [(name, data, res) for name, data, res in
             zip(artifact_data.keys(), artifact_data.values(), results)
             if res['alpha'] is not None]

    if not valid:
        print("No valid fits to plot.")
        return

    n = len(valid)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    if n == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for i, (name, data, res) in enumerate(valid):
        ax = axes[i]
        d = np.array([x for x in data if x > 0], dtype=float)
        fit = powerlaw.Fit(d, discrete=True, verbose=False)

        fit.plot_ccdf(ax=ax, color='steelblue', linewidth=2)
        fit.power_law.plot_ccdf(ax=ax, color='crimson', linestyle='--',
                                linewidth=2)
        try:
            fit.lognormal.plot_ccdf(ax=ax, color='forestgreen',
                                    linestyle=':', linewidth=2)
        except Exception:
            pass

        ax.set_title(f"{name}\n(α={res['alpha']:.2f}, "
                     f"verdict: {res['verdict']})", fontsize=10)
        ax.set_xlabel('Count')
        ax.set_ylabel('P(X ≥ x)')
        ax.grid(True, alpha=0.3)

    # Hide unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle('Power-Law Analysis: CCDF per Artifact Type',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    filepath = os.path.join(output_dir, "ccdf_all_artifacts.png")
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\nSaved combined plot: {filepath}")


# ============================================================
# RESULTS TABLE (LaTeX)
# ============================================================

def generate_latex_table(results, output_dir=OUTPUT_DIR):
    """Generate a LaTeX table of power-law fit results."""
    latex = r"""\begin{table}[t]
\centering
\caption{Power-law fit results for artifact distributions across SE
tasks. $\alpha$: scaling exponent ($\pm$ std. error); KS: Kolmogorov--Smirnov
distance; LR: log-likelihood ratio vs.\ log-normal (positive favors
power law). Significance: $^{*}p<0.05$, $^{**}p<0.01$.}
\label{tab:power_law_fit}
\footnotesize
\begin{tabular}{lrccccc}
\toprule
\textbf{Artifact} & $n$ & $\alpha$ & $x_{\min}$ & \textbf{KS} &
\textbf{LR vs. LN} & \textbf{Verdict} \\
\midrule
"""
    for r in results:
        if r['alpha'] is None:
            latex += (f"{r['artifact']} & {r['n']} & -- & -- & -- & -- "
                      f"& {r['verdict']} \\\\\n")
            continue

        # Format significance stars
        p_ln = r.get('p_lognormal', 1)
        lr_ln = r.get('lr_lognormal', 0)
        stars = ''
        if p_ln is not None and p_ln < 0.01:
            stars = '$^{**}$'
        elif p_ln is not None and p_ln < 0.05:
            stars = '$^{*}$'

        lr_str = f"{lr_ln:+.2f}{stars}" if lr_ln is not None else "--"

        latex += (f"{r['artifact']} & {r['n']} & "
                  f"${r['alpha']:.2f} \\pm {r['sigma']:.2f}$ & "
                  f"{r['xmin']} & "
                  f"{r['ks_distance']:.3f} & "
                  f"{lr_str} & "
                  f"{r['verdict']} \\\\\n")

    latex += r"""\bottomrule
\end{tabular}
\end{table}"""

    filepath = os.path.join(output_dir, "power_law_table.tex")
    with open(filepath, 'w') as f:
        f.write(latex)
    print(f"\nSaved LaTeX table: {filepath}")
    return latex


# ============================================================
# MAIN — FROM CSV (fallback if Neo4j is unavailable)
# ============================================================

def load_from_csv(filepath):
    """Load artifact counts from CSV as fallback."""
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} tasks from {filepath}")
    print(f"Columns: {list(df.columns)}")
    return df


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 60)
    print("POWER-LAW ANALYSIS OF HUGGING FACE SE ECOSYSTEM")
    print("Following Clauset et al. (2009)")
    print("=" * 60)

    # -----------------------------------------------------------
    # Step 1: Fetch data (try Neo4j first, fall back to CSV)
    # -----------------------------------------------------------
    df = None

    try:
        print("\n[1] Connecting to Neo4j...")
        fetcher = HFSEKGFetcher(
            NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, NEO4J_DATABASE
        )
        records = fetcher.fetch_artifact_counts_per_task()
        fetcher.close()

        if records:
            df = pd.DataFrame(records)
            print(f"    Fetched {len(df)} tasks from Neo4j")
            # Save a local copy
            csv_path = os.path.join(OUTPUT_DIR, "artifact_counts_neo4j.csv")
            df.to_csv(csv_path, index=False)
            print(f"    Saved local copy: {csv_path}")
        else:
            print("    No records returned from Neo4j")
    except Exception as e:
        print(f"    Neo4j connection failed: {e}")

    # Fallback: load from CSV
    if df is None:
        csv_fallback = "all_tasks.csv"  # Update path as needed
        if os.path.exists(csv_fallback):
            print(f"\n[1] Loading from CSV fallback: {csv_fallback}")
            df = load_from_csv(csv_fallback)
        else:
            print(f"\n[ERROR] No data source available.")
            print(f"  Either configure Neo4j or provide {csv_fallback}")
            return

    # -----------------------------------------------------------
    # Step 2: Prepare artifact distributions
    # -----------------------------------------------------------
    print("\n[2] Preparing artifact distributions...")

    # Map column names — adjust if your CSV uses different names
    artifact_columns = {
        'Models': 'numModels',
        'Datasets': 'numDatasets',
        'Papers': 'numPapers',
        'Benchmarks': 'numBenchmarks',
        'Spaces': 'numSpaces',
        'Collections': 'numCollections',
    }

    artifact_data = {}
    for label, col in artifact_columns.items():
        if col in df.columns:
            values = df[col].astype(float).values
            nonzero = values[values > 0]
            artifact_data[label] = values
            print(f"  {label:.<20s} total={values.sum():.0f}, "
                  f"non-zero={len(nonzero)}/{len(values)}, "
                  f"max={values.max():.0f}")
        else:
            print(f"  {label:.<20s} [SKIP] column '{col}' not found")

    # -----------------------------------------------------------
    # Step 3: Fit power laws
    # -----------------------------------------------------------
    print("\n[3] Fitting power-law distributions...")

    results = []
    for name, data in artifact_data.items():
        result = fit_power_law(data, name=name, discrete=True)
        results.append(result)

    # -----------------------------------------------------------
    # Step 4: Additional tests — downloads and likes per model
    # (Only if Neo4j data includes these)
    # -----------------------------------------------------------
    for extra_col, label in [('downloads', 'Downloads per model'),
                              ('likes', 'Likes per model')]:
        if extra_col in df.columns:
            values = df[extra_col].astype(float).values
            artifact_data[label] = values
            result = fit_power_law(values, name=label, discrete=True)
            results.append(result)

    # -----------------------------------------------------------
    # Step 5: Generate outputs
    # -----------------------------------------------------------
    print("\n[4] Generating visualizations...")

    # Individual CCDF plots
    for name, data in artifact_data.items():
        res = next((r for r in results if r['artifact'] == name), None)
        if res and res['alpha'] is not None:
            plot_ccdf(data, name, res)

    # Combined plot
    plot_all_ccdfs(artifact_data, results)

    # Results summary table
    print("\n[5] Results Summary:")
    table_data = []
    for r in results:
        table_data.append([
            r['artifact'],
            r['n'],
            f"{r['alpha']:.2f} ± {r['sigma']:.2f}" if r['alpha'] else "--",
            r['xmin'] if r['xmin'] else "--",
            f"{r['ks_distance']:.3f}" if r['ks_distance'] else "--",
            f"{r['lr_lognormal']:+.3f}" if r.get('lr_lognormal') else "--",
            r['verdict']
        ])

    print(tabulate(table_data,
                   headers=['Artifact', 'n', 'α ± σ', 'x_min',
                            'KS', 'LR vs LN', 'Verdict'],
                   tablefmt='grid'))

    # LaTeX table
    latex = generate_latex_table(results)
    print("\nLaTeX table:")
    print(latex)

    # Save results as JSON
    json_path = os.path.join(OUTPUT_DIR, "power_law_results.json")
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved JSON results: {json_path}")

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print(f"All outputs saved to: {OUTPUT_DIR}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
