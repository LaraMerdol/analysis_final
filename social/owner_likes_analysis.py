"""
Statistical Analysis: Model Likes by Owner Type
Replicates Yang et al.'s methodology with extended 4-group comparison.

Required input: CSV exported from Neo4j with columns:
  - owner_type: 'Individual', 'Industry', 'Academic', 'Non-Profit'
  - likes: integer

Export query:
MATCH (m:SEModel)<-[:PUBLISHED]-(owner)
RETURN 
  CASE
    WHEN owner:User THEN 'Individual'
    WHEN owner:Organization AND owner.org_type = 'company' THEN 'Industry'
    WHEN owner:Organization AND owner.org_type IN ['university','classroom'] THEN 'Academic'
    WHEN owner:Organization AND owner.org_type IN ['community','organization','','non-profit','government'] THEN 'Non-Profit'
    ELSE 'Other'
  END AS owner_type,
  m.likes AS likes
"""

import pandas as pd
import numpy as np
from scipy.stats import kruskal, mannwhitneyu
from itertools import combinations

# ============================================================
# 1. HELPER FUNCTIONS
# ============================================================

def cliffs_delta(x, y):
    """Compute Cliff's Delta effect size between two groups."""
    x, y = np.array(x), np.array(y)
    n_x, n_y = len(x), len(y)
    # Vectorized computation
    more = np.sum(x[:, None] > y[None, :])
    less = np.sum(x[:, None] < y[None, :])
    delta = (more - less) / (n_x * n_y)
    return delta

def interpret_delta(d):
    """Interpret Cliff's Delta magnitude."""
    d = abs(d)
    if d < 0.147:
        return "Negligible"
    elif d < 0.33:
        return "Small"
    elif d < 0.474:
        return "Medium"
    else:
        return "Large"

def descriptive_stats(group, name):
    """Print descriptive statistics for a group."""
    return {
        'Group': name,
        'N': len(group),
        'Mean': round(group.mean(), 2),
        'Median': round(group.median(), 2),
        'Std': round(group.std(), 2),
        'Min': int(group.min()),
        'Max': int(group.max()),
        'Q1': round(group.quantile(0.25), 2),
        'Q3': round(group.quantile(0.75), 2),
    }


# ============================================================
# 2. LOAD DATA
# ============================================================

# Update this path to your exported CSV
INPUT_FILE = "owner_likes_export.csv"

try:
    df = pd.read_csv(INPUT_FILE)
except FileNotFoundError:
    print(f"File '{INPUT_FILE}' not found.")
    print("Using sample data for demonstration...\n")
    # Sample data structure for testing
    np.random.seed(42)
    df = pd.DataFrame({
        'owner_type': (['Individual'] * 4000 + ['Industry'] * 210 + 
                       ['Academic'] * 72 + ['Non-Profit'] * 197),
        'likes': (list(np.random.exponential(2, 4000).astype(int)) +
                  list(np.random.exponential(13, 210).astype(int)) +
                  list(np.random.exponential(1, 72).astype(int)) +
                  list(np.random.exponential(36, 197).astype(int)))
    })

# Filter out 'Other' if present
df = df[df['owner_type'] != 'Other']

groups = {name: group['likes'].values for name, group in df.groupby('owner_type')}

print("=" * 70)
print("STATISTICAL ANALYSIS: MODEL LIKES BY OWNER TYPE")
print("=" * 70)

# ============================================================
# 3. DESCRIPTIVE STATISTICS
# ============================================================

print("\n--- Descriptive Statistics ---\n")
stats_list = []
for name in ['Individual', 'Industry', 'Academic', 'Non-Profit']:
    if name in groups:
        stats_list.append(descriptive_stats(pd.Series(groups[name]), name))

stats_df = pd.DataFrame(stats_list)
print(stats_df.to_string(index=False))

# Ratio comparison
if 'Industry' in groups and 'Individual' in groups:
    industry_mean = pd.Series(groups['Industry']).mean()
    individual_mean = pd.Series(groups['Individual']).mean()
    if individual_mean > 0:
        print(f"\nIndustry/Individual mean ratio: {industry_mean/individual_mean:.1f}x")

# ============================================================
# 4. KRUSKAL-WALLIS TEST (4-group comparison)
# ============================================================

print("\n" + "=" * 70)
print("TEST 1: Kruskal-Wallis H-test (4-group comparison)")
print("H0: All groups have the same distribution of likes")
print("=" * 70)

available_groups = [groups[k] for k in ['Individual', 'Industry', 'Academic', 'Non-Profit'] if k in groups]
group_names = [k for k in ['Individual', 'Industry', 'Academic', 'Non-Profit'] if k in groups]

h_stat, p_value = kruskal(*available_groups)
print(f"\nKruskal-Wallis H = {h_stat:.4f}")
print(f"p-value = {p_value:.6f}")
print(f"Result: {'Significant' if p_value < 0.01 else 'Not significant'} at alpha=0.01")

# ============================================================
# 5. PAIRWISE MANN-WHITNEY U + CLIFF'S DELTA (post-hoc)
# ============================================================

print("\n" + "=" * 70)
print("TEST 2: Pairwise Mann-Whitney U with Bonferroni correction")
print("=" * 70)

pairs = list(combinations(group_names, 2))
n_comparisons = len(pairs)
bonferroni_alpha = 0.01 / n_comparisons

print(f"\nNumber of comparisons: {n_comparisons}")
print(f"Bonferroni-corrected alpha: {bonferroni_alpha:.6f}\n")

pairwise_results = []
for g1, g2 in pairs:
    stat, p = mannwhitneyu(groups[g1], groups[g2], alternative='two-sided')
    delta = cliffs_delta(groups[g1], groups[g2])
    sig = "***" if p < bonferroni_alpha else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
    
    result = {
        'Group 1': g1,
        'Group 2': g2,
        'U-statistic': round(stat, 2),
        'p-value': f"{p:.6f}" if p > 0.000001 else f"{p:.2e}",
        'Cliff\'s δ': round(delta, 4),
        'Effect': interpret_delta(delta),
        'Sig': sig,
    }
    pairwise_results.append(result)
    
    print(f"{g1:15s} vs {g2:15s} | U={stat:12.1f} | p={p:.2e} | δ={delta:+.4f} ({interpret_delta(delta):10s}) | {sig}")

# ============================================================
# 6. BINARY: COMPANY vs ALL OTHERS (Yang et al. replication)
# ============================================================

print("\n" + "=" * 70)
print("TEST 3: Industry (Company) vs All Others (replicating Yang et al.)")
print("H0: Industry-owned and non-industry-owned models have same likes")
print("=" * 70)

if 'Industry' in groups:
    company = groups['Industry']
    non_company = np.concatenate([groups[k] for k in groups if k != 'Industry'])
    
    print(f"\nIndustry:     N={len(company):5d}, Mean={np.mean(company):7.2f}, Median={np.median(company):.0f}")
    print(f"Non-Industry: N={len(non_company):5d}, Mean={np.mean(non_company):7.2f}, Median={np.median(non_company):.0f}")
    
    if np.mean(non_company) > 0:
        print(f"Mean ratio:   {np.mean(company)/np.mean(non_company):.1f}x")
    
    stat, p = mannwhitneyu(company, non_company, alternative='two-sided')
    delta = cliffs_delta(company, non_company)
    
    print(f"\nMann-Whitney U = {stat:.2f}")
    print(f"p-value = {p:.2e}")
    print(f"Cliff's Delta = {delta:+.4f} ({interpret_delta(delta)})")
    print(f"Result: {'Significant' if p < 0.01 else 'Not significant'} at alpha=0.01")

# ============================================================
# 7. LATEX TABLE OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("LATEX OUTPUT: Pairwise Comparison Table")
print("=" * 70)

print(r"""
\begin{table}[h]
\centering
\caption{Pairwise Mann-Whitney U tests comparing model likes across owner types, 
with Bonferroni-corrected significance level ($\alpha=""" + f"{bonferroni_alpha:.4f}" + r"""$).}
\label{tab:pairwise-likes}
\begin{tabular}{llrrl}
\toprule
\textbf{Group 1} & \textbf{Group 2} & \textbf{p-value} & \textbf{Cliff's $\delta$} & \textbf{Effect} \\
\midrule""")

for r in pairwise_results:
    cd = r["Cliff's δ"]
    print(f"{r['Group 1']:15s} & {r['Group 2']:15s} & {r['p-value']:>12s} & {cd:>+7.4f} & {r['Effect']} \\\\")

print(r"""\bottomrule
\end{tabular}
\end{table}
""")

# ============================================================
# 8. LATEX TABLE: Descriptive Statistics
# ============================================================

print(r"""
\begin{table}[h]
\centering
\caption{Descriptive statistics of model likes by owner type.}
\label{tab:desc-likes}
\begin{tabular}{lrrrrrrr}
\toprule
\textbf{Owner Type} & \textbf{N} & \textbf{Mean} & \textbf{Median} & \textbf{Std} & \textbf{Q1} & \textbf{Q3} & \textbf{Max} \\
\midrule""")

for s in stats_list:
    print(f"{s['Group']:15s} & {s['N']:>5d} & {s['Mean']:>7.2f} & {s['Median']:>6.1f} & {s['Std']:>7.2f} & {s['Q1']:>5.1f} & {s['Q3']:>6.1f} & {s['Max']:>5d} \\\\")

print(r"""\bottomrule
\end{tabular}
\end{table}
""")

print("\n" + "=" * 70)
print("DONE. Export your Neo4j data and update INPUT_FILE path to run on real data.")
print("=" * 70)
