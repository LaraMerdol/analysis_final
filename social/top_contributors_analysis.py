"""
Top Contributors Publishing Practices Analysis

Analyzes the top contributors by number of published models and tests whether
publishing practice dependency-type metrics differ significantly across contributor categories.

Input query returns:
- contributor
- category
- node_type
- model_count
- quantized
- finetuned
- adapted
- merged
- no_dependency

Outputs:
- analysis_results.json
- top_contributors_report.md
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from itertools import combinations
from typing import Dict, List

import numpy as np
import pandas as pd
from neo4j import GraphDatabase
from scipy import stats


class TopContributorsAnalysis:
    """Analyze publishing practices for top contributors."""

    TOP_CONTRIBUTORS_QUERY = """
MATCH (owner)-[:PUBLISHED]->(m:SEModel)
WHERE owner:User OR owner:Organization

OPTIONAL MATCH (m)-[r]->(base)
WITH owner, m, collect(type(r)) AS rel_types

WITH owner,
     count(DISTINCT m) AS model_count,

     count(DISTINCT CASE WHEN 'IS_QUANTIZED_FROM' IN rel_types THEN m END) AS quantized,
     count(DISTINCT CASE WHEN 'IS_FINETUNED_FROM' IN rel_types THEN m END) AS finetuned,
     count(DISTINCT CASE WHEN 'IS_ADAPTED_OF' IN rel_types THEN m END) AS adapted,
     count(DISTINCT CASE WHEN 'IS_MERGED_OF' IN rel_types THEN m END) AS merged,
     count(DISTINCT CASE WHEN size(rel_types) = 0 THEN m END) AS no_dep
    RETURN
      coalesce(owner.id, owner.name, owner.username, toString(id(owner))) AS contributor,
      CASE
        WHEN owner:User THEN 'Individual'
        WHEN owner:Organization AND owner.org_type = 'company' THEN 'Industry'
        WHEN owner:Organization AND owner.org_type IN ['university','classroom'] THEN 'Academic'
        WHEN owner:Organization AND owner.org_type IN ['community','organization','','non-profit','government'] THEN 'Non-Profit'
        ELSE 'Other'
      END AS category,
      CASE
        WHEN owner:User THEN 'User'
        WHEN owner:Organization THEN 'Organization'
      END AS node_type,
      model_count,
      quantized,
      finetuned,
      adapted,
      merged,
      no_dep AS no_dependency
    ORDER BY model_count DESC
    LIMIT $limit
    """

    def __init__(self, uri: str, user: str, password: str):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self) -> None:
        self.driver.close()

    def fetch_data(self, limit: int = 100000) -> pd.DataFrame:
        """Fetch top contributors from Neo4j."""
        with self.driver.session() as session:
            result = session.run(self.TOP_CONTRIBUTORS_QUERY, limit=limit)
            rows = [record.values() for record in result]

        df = pd.DataFrame(
            rows,
            columns=[
                'contributor',
                'category',
                'node_type',
                'model_count',
                'quantized',
                'finetuned',
                'adapted',
                'merged',
                'no_dependency',
            ],
        )

        numeric_cols = [
            'model_count',
            'quantized',
            'finetuned',
            'adapted',
            'merged',
            'no_dependency',
        ]
        for column in numeric_cols:
            df[column] = pd.to_numeric(df[column], errors='coerce').fillna(0)

        return self.prepare_data(df)

    @staticmethod
    def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
        """Compute Cliff's Delta effect size."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if len(x) == 0 or len(y) == 0:
            return 0.0
        if len(x) * len(y) <= 50_000_000:
            more = np.sum(x[:, None] > y[None, :])
            less = np.sum(x[:, None] < y[None, :])
        else:
            more = 0
            less = 0
            for xi in x:
                more += int(np.sum(xi > y))
                less += int(np.sum(xi < y))
        return float((more - less) / (len(x) * len(y)))

    @staticmethod
    def interpret_cliffs_delta(delta: float) -> str:
        abs_delta = abs(delta)
        if abs_delta < 0.147:
            return 'negligible'
        if abs_delta < 0.330:
            return 'small'
        if abs_delta < 0.474:
            return 'medium'
        return 'large'

    @staticmethod
    def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
        """Add normalized dependency-type metrics."""
        df = df.copy()
        safe_models = df['model_count'].replace(0, np.nan)
        df['quantized_rate'] = (df['quantized'] / safe_models).fillna(0.0)
        df['finetuned_rate'] = (df['finetuned'] / safe_models).fillna(0.0)
        df['adapted_rate'] = (df['adapted'] / safe_models).fillna(0.0)
        df['merged_rate'] = (df['merged'] / safe_models).fillna(0.0)
        df['no_dependency_rate'] = (df['no_dependency'] / safe_models).fillna(0.0)
        return df

    def debug_check_quantization(self, df: pd.DataFrame) -> None:
        """Quick diagnostics to validate quantization counts and rates."""
        total_models = int(df['model_count'].sum()) if 'model_count' in df.columns else 0
        total_quantized = int(df['quantized'].sum()) if 'quantized' in df.columns else 0
        overall_rate = float(total_quantized / total_models) if total_models > 0 else 0.0
        mean_rate = float(df['quantized_rate'].mean()) if 'quantized_rate' in df.columns else 0.0

        print("\nQUANTIZATION DIAGNOSTICS")
        print(f"  Total models (sum of model_count): {total_models}")
        print(f"  Total quantized models (sum of quantized): {total_quantized}")
        print(f"  Overall quantized fraction (total_quantized/total_models): {overall_rate:.4f}")
        print(f"  Mean per-contributor quantized_rate: {mean_rate:.4f}")

        # Show top contributors by quantized_rate and by absolute quantized count
        if 'quantized_rate' in df.columns:
            top_by_rate = df.sort_values('quantized_rate', ascending=False).head(10)
            print('\n  Top contributors by quantized_rate (top 10):')
            for _, r in top_by_rate.iterrows():
                print(f"    {r['contributor'][:30]:30s} | models={int(r['model_count']):4d} | quantized={int(r['quantized']):4d} | rate={r['quantized_rate']:.3f}")

        if 'quantized' in df.columns:
            top_by_count = df.sort_values('quantized', ascending=False).head(10)
            print('\n  Top contributors by quantized count (top 10):')
            for _, r in top_by_count.iterrows():
                print(f"    {r['contributor'][:30]:30s} | models={int(r['model_count']):4d} | quantized={int(r['quantized']):4d} | rate={r.get('quantized_rate',0):.3f}")

        zeros = df[(df['quantized'] == 0) & (df['model_count'] > 0)]
        print(f"\n  Contributors with 0 quantized models but >0 models: {len(zeros)} (showing up to 5)")
        for _, r in zeros.head(5).iterrows():
            print(f"    {r['contributor'][:30]:30s} | models={int(r['model_count']):4d} | quantized=0")

    @staticmethod
    def group_stats(values: pd.Series) -> Dict:
        vals = pd.to_numeric(values, errors='coerce').dropna().values
        if len(vals) == 0:
            return {
                'count': 0,
                'mean': 0.0,
                'median': 0.0,
                'std': 0.0,
                'min': 0.0,
                'max': 0.0,
                'q1': 0.0,
                'q3': 0.0,
            }
        return {
            'count': int(len(vals)),
            'mean': float(np.mean(vals)),
            'median': float(np.median(vals)),
            'std': float(np.std(vals)),
            'min': float(np.min(vals)),
            'max': float(np.max(vals)),
            'q1': float(np.percentile(vals, 25)),
            'q3': float(np.percentile(vals, 75)),
        }

    def analyze_all_categories_dependency_rates(self, df: pd.DataFrame) -> Dict:
        """Compare all dependency-type metrics across all contributor categories.

        Compares Industry, Individual, Academic, Non-Profit across quantized_rate,
        finetuned_rate, adapted_rate, merged_rate, and no_dependency_rate.
        Includes Kruskal-Wallis and pairwise Mann-Whitney U tests.
        """
        metrics = [
            'quantized_rate', 'finetuned_rate', 'adapted_rate', 'merged_rate', 'no_dependency_rate'
        ]
        categories = [c for c in ['Industry', 'Individual', 'Academic', 'Non-Profit', 'Other']
                      if c in df['category'].unique()]

        results = {}
        for metric in metrics:
            # Collect data by category
            category_data = {
                cat: df.loc[df['category'] == cat, metric].dropna().values
                for cat in categories
            }

            # Descriptive stats per category
            stats_summary = {
                cat: self.group_stats(pd.Series(vals))
                for cat, vals in category_data.items()
            }

            # Kruskal-Wallis test across all categories
            samples = [vals for vals in category_data.values() if len(vals) > 0]
            unique_vals = np.unique(np.concatenate(samples)) if len(samples) >= 2 else np.array([])
            if len(samples) >= 2 and len(unique_vals) > 1:
                h_stat, p_val = stats.kruskal(*samples)
                kw = {'H': float(h_stat), 'p_value': float(p_val), 'significant': bool(p_val < 0.05)}
            elif len(samples) >= 2:
                kw = {'H': 0.0, 'p_value': 1.0, 'significant': False, 'note': 'All values identical'}
            else:
                kw = {'H': None, 'p_value': None, 'significant': None}

            # Pairwise Mann-Whitney U and Cliff's Delta
            pairwise = {}
            for left, right in combinations(categories, 2):
                x, y = category_data[left], category_data[right]
                if len(x) == 0 or len(y) == 0:
                    pairwise[f'{left} vs {right}'] = {
                        'mann_whitney_u': {'statistic': None, 'p_value': None, 'significant': None},
                        'cliffs_delta': None,
                    }
                    continue
                u_stat, p_value = stats.mannwhitneyu(x, y, alternative='two-sided')
                delta_val = self.cliffs_delta(x, y)
                pairwise[f'{left} vs {right}'] = {
                    'mann_whitney_u': {
                        'statistic': float(u_stat),
                        'p_value': float(p_value),
                        'significant': bool(p_value < 0.05),
                    },
                    'cliffs_delta': {
                        'value': float(delta_val),
                        'interpretation': self.interpret_cliffs_delta(delta_val),
                        'magnitude': abs(float(delta_val)),
                        'direction': f'{left} > {right}' if delta_val > 0 else f'{right} > {left}',
                    },
                }

            results[metric] = {
                'descriptive': stats_summary,
                'kruskal_wallis': kw,
                'pairwise': pairwise,
            }

        return results

    def analyze_correlations(self, df: pd.DataFrame) -> Dict:
        """Analyze correlations between quantized_rate, finetuned_rate, and model_count."""
        # Remove rows with missing values in these columns
        df_clean = df[['quantized_rate', 'finetuned_rate', 'model_count']].dropna()
        
        if len(df_clean) < 3:
            return {'error': 'Insufficient data for correlation analysis (need ≥3 samples)'}
        
        result = {}
        
        # Pearson correlations
        pearson_results = {}
        pairs = [('quantized_rate', 'finetuned_rate'), 
                 ('quantized_rate', 'model_count'), 
                 ('finetuned_rate', 'model_count')]
        for var1, var2 in pairs:
            r, p_val = stats.pearsonr(df_clean[var1], df_clean[var2])
            pearson_results[f'{var1} vs {var2}'] = {
                'correlation': float(r),
                'p_value': float(p_val),
                'significant': bool(p_val < 0.05),
                'n': int(len(df_clean))
            }
        
        # Spearman correlations (rank-based, more robust)
        spearman_results = {}
        for var1, var2 in pairs:
            rho, p_val = stats.spearmanr(df_clean[var1], df_clean[var2])
            spearman_results[f'{var1} vs {var2}'] = {
                'correlation': float(rho),
                'p_value': float(p_val),
                'significant': bool(p_val < 0.05),
                'n': int(len(df_clean))
            }
        
        result['pearson'] = pearson_results
        result['spearman'] = spearman_results
        result['n_samples'] = int(len(df_clean))
        
        return result

    def analyze_metric(self, df: pd.DataFrame, metric: str) -> Dict:
        """Analyze a single metric across contributor categories."""
        categories = [c for c in ['Industry', 'Individual', 'Academic', 'Non-Profit', 'Other'] if c in df['category'].unique()]
        category_data = {
            category: df.loc[df['category'] == category, metric].dropna().values
            for category in categories
        }
        stats_by_category = {
            category: self.group_stats(df.loc[df['category'] == category, metric])
            for category in categories
        }

        samples = [values for values in category_data.values() if len(values) > 0]
        unique_values = np.unique(np.concatenate(samples)) if len(samples) >= 2 else np.array([])
        if len(samples) >= 2 and len(unique_values) > 1:
            h_stat, p_value = stats.kruskal(*samples)
            kw_result = {
                'H': float(h_stat),
                'p_value': float(p_value),
                'significant': bool(p_value < 0.05),
            }
        elif len(samples) >= 2:
            kw_result = {'H': 0.0, 'p_value': 1.0, 'significant': False, 'note': 'All values identical across groups'}
        else:
            kw_result = {'H': None, 'p_value': None, 'significant': None}

        pairwise = {}
        for left, right in combinations(categories, 2):
            x = category_data[left]
            y = category_data[right]
            if len(x) == 0 or len(y) == 0:
                pairwise[f'{left} vs {right}'] = {
                    'mann_whitney_u': {'statistic': None, 'p_value': None, 'significant': None},
                    'cliffs_delta': None,
                }
                continue
            u_stat, p_value = stats.mannwhitneyu(x, y, alternative='two-sided')
            delta_value = self.cliffs_delta(x, y)
            pairwise[f'{left} vs {right}'] = {
                'mann_whitney_u': {
                    'statistic': float(u_stat),
                    'p_value': float(p_value),
                    'significant': bool(p_value < 0.05),
                },
                'cliffs_delta': {
                    'value': float(delta_value),
                    'magnitude': self.interpret_cliffs_delta(delta_value),
                    'effect_size': abs(float(delta_value)),
                    'direction': f'{left} > {right}' if delta_value > 0 else f'{right} > {left}',
                },
            }

        return {
            'metric': metric,
            'descriptive_stats': stats_by_category,
            'kruskal_wallis': kw_result,
            'pairwise': pairwise,
            'group_values': {category: values.tolist() for category, values in category_data.items()},
        }

    def analyze(self, df: pd.DataFrame) -> Dict:
        """Run full top-contributors analysis."""
        df = df.copy().sort_values('model_count', ascending=False).reset_index(drop=True)

        metrics = [
            'quantized_rate',
            'finetuned_rate',
            'adapted_rate',
            'merged_rate',
            'no_dependency_rate',
        ]

        metric_results = {metric: self.analyze_metric(df, metric) for metric in metrics}

        # All-categories comparison: dependency-type rates
        all_categories_results = self.analyze_all_categories_dependency_rates(df)

        # Correlation analysis
        correlation_results = self.analyze_correlations(df)

        return {
            'generated_at': datetime.now().isoformat(),
            'top_contributors': df.head(100000).to_dict(orient='records'),
            'category_counts': df['category'].value_counts().to_dict(),
            'metric_results': metric_results,
            'all_categories_dependency_rates': all_categories_results,
            'correlations': correlation_results,
            'top_10_contributors': df.head(10).to_dict(orient='records'),
        }

    def print_report(self, results: Dict) -> None:
        """Print a compact human-readable report."""
        print("\n" + "=" * 90)
        print("TOP 100 CONTRIBUTOR PUBLISHING PRACTICES")
        print("=" * 90)

        print("\nCategory counts among top contributors:")
        for category, count in results['category_counts'].items():
            print(f"  {category}: {count}")

        print("\nKruskal-Wallis summary by metric:")
        for metric, metric_result in results['metric_results'].items():
            kw = metric_result['kruskal_wallis']
            if kw['H'] is None:
                print(f"  {metric}: not enough data")
                continue
            status = 'significant' if kw['significant'] else 'not significant'
            print(f"  {metric}: H={kw['H']:.3f}, p={kw['p_value']:.6f} -> {status}")

        # All categories comparison: dependency-type rates
        ac = results.get('all_categories_dependency_rates', {})
        if ac:
            print("\nAll Categories: dependency-type rates (Kruskal-Wallis + Pairwise Mann-Whitney U)")
            print("-" * 90)
            for metric, res in ac.items():
                print(f"\n  {metric}:")
                kw = res['kruskal_wallis']
                print(f"    Kruskal-Wallis H={kw.get('H', 'N/A')}, p={kw.get('p_value', 'N/A')}, significant={kw.get('significant', 'N/A')}")
                print(f"    Category means:")
                for cat, stats_dict in res['descriptive'].items():
                    print(f"      {cat:15s}: mean={stats_dict['mean']:.4f}, median={stats_dict['median']:.4f}, n={stats_dict['count']}")
                if kw.get('significant'):
                    print(f"    Pairwise tests:")
                    for pair, pair_res in res['pairwise'].items():
                        mw = pair_res['mann_whitney_u']
                        cd = pair_res['cliffs_delta']
                        if mw['statistic'] is not None:
                            sig = '***' if mw['significant'] else 'ns'
                            print(f"      {pair:30s}: U={mw['statistic']:.2f}, p={mw['p_value']:.6f} {sig}, δ={cd['value']:+.4f} ({cd['interpretation']})")

        print("\nTop 10 contributors by model count:")
        top_10 = pd.DataFrame(results['top_10_contributors'])
        display_cols = ['contributor', 'category', 'node_type', 'model_count', 'quantized', 'finetuned', 'adapted', 'merged', 'no_dependency']
        print(top_10[display_cols].to_string(index=False))

        print("\nPairwise comparisons for significant metrics:")
        for metric, metric_result in results['metric_results'].items():
            kw = metric_result['kruskal_wallis']
            if not kw['significant']:
                continue
            print(f"\nMetric: {metric}")
            for comparison, pair_result in metric_result['pairwise'].items():
                mw = pair_result['mann_whitney_u']
                cd = pair_result['cliffs_delta']
                if mw['statistic'] is None:
                    continue
                print(
                    f"  {comparison}: U={mw['statistic']:.2f}, p={mw['p_value']:.6f}, "
                    f"δ={cd['value']:+.4f} ({cd['magnitude']})"
                )

        # Correlation analysis
        corr_results = results.get('correlations', {})
        if corr_results and 'error' not in corr_results:
            print("\nCORRELATION ANALYSIS: quantized_rate, finetuned_rate, model_count")
            print(f"  Sample size: {corr_results.get('n_samples', 'N/A')}")
            
            print("\n  Pearson Correlation (linear relationship):")
            for pair, stats_dict in corr_results.get('pearson', {}).items():
                r = stats_dict['correlation']
                p = stats_dict['p_value']
                sig = 'significant ***' if stats_dict['significant'] else 'not significant'
                print(f"    {pair:45s}: r={r:+.4f}, p={p:.6f} ({sig})")
            
            print("\n  Spearman Correlation (rank-based, more robust):")
            for pair, stats_dict in corr_results.get('spearman', {}).items():
                rho = stats_dict['correlation']
                p = stats_dict['p_value']
                sig = 'significant ***' if stats_dict['significant'] else 'not significant'
                print(f"    {pair:45s}: ρ={rho:+.4f}, p={p:.6f} ({sig})")

        print("\n" + "=" * 90 + "\n")

    def save_results(self, results: Dict, filename: str = 'analysis_results.json') -> None:
        """Save results to JSON with native Python values."""
        def make_serializable(obj):
            if isinstance(obj, dict):
                return {str(k): make_serializable(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [make_serializable(item) for item in obj]
            if isinstance(obj, np.ndarray):
                return make_serializable(obj.tolist())
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, (np.bool_,)):
                return bool(obj)
            return obj

        serializable = make_serializable(results)
        with open(filename, 'w', encoding='utf-8') as handle:
            json.dump(serializable, handle, indent=2)
        print(f"✓ Results saved to {filename}")

    def write_markdown_report(self, results: Dict, filename: str = 'top_contributors_report.md') -> None:
        """Write a markdown report page for quick sharing."""
        lines: List[str] = []
        lines.append('# Top Contributors Publishing Practices Analysis')
        lines.append('')
        lines.append(f"Generated at: {results['generated_at']}")
        lines.append('')
        lines.append('## Category Counts')
        for category, count in results['category_counts'].items():
            lines.append(f'- {category}: {count}')
        lines.append('')
        lines.append('## Statistical Summary')
        for metric, metric_result in results['metric_results'].items():
            kw = metric_result['kruskal_wallis']
            if kw['H'] is None:
                continue
            lines.append(f"- {metric}: H={kw['H']:.3f}, p={kw['p_value']:.6f}, significant={kw['significant']}")
        lines.append('')
        lines.append('## All Categories: Dependency-Type Rates')
        lines.append('')
        ac_results = results.get('all_categories_dependency_rates', {})
        for metric, res in ac_results.items():
            kw = res['kruskal_wallis']
            lines.append(f"### {metric}")
            lines.append(f"Kruskal-Wallis: H={kw.get('H', 'N/A'):.3f}, p={kw.get('p_value', 'N/A'):.6f}, significant={kw.get('significant', 'N/A')}")
            lines.append('')
            lines.append('**Category Means:**')
            for cat, stats_dict in res['descriptive'].items():
                lines.append(f"- {cat}: mean={stats_dict['mean']:.4f}, median={stats_dict['median']:.4f}, n={stats_dict['count']}")
            if kw.get('significant'):
                lines.append('')
                lines.append('**Significant Pairwise Comparisons:**')
                for pair, pair_res in res['pairwise'].items():
                    mw = pair_res['mann_whitney_u']
                    cd = pair_res['cliffs_delta']
                    if mw['statistic'] is not None and mw['significant']:
                        lines.append(f"- {pair}: p={mw['p_value']:.6f}, δ={cd['value']:+.4f} ({cd['interpretation']})")
            lines.append('')
        lines.append('## Top 10 Contributors')
        lines.append('')
        lines.append('| Contributor | Category | Node Type | Model Count | Quantized | Finetuned | Adapted | Merged | No Dependency |')
        lines.append('|---|---|---:|---:|---:|---:|---:|---:|---:|')
        for row in results['top_10_contributors']:
            lines.append(
                f"| {row['contributor']} | {row['category']} | {row['node_type']} | "
                f"{int(row['model_count'])} | {int(row['quantized'])} | {int(row['finetuned'])} | {int(row['adapted'])} | {int(row['merged'])} | {int(row['no_dependency'])} |"
            )
        lines.append('')
        lines.append('## Correlation Analysis')
        corr_results = results.get('correlations', {})
        if corr_results and 'error' not in corr_results:
            lines.append(f"Sample size: {corr_results.get('n_samples', 'N/A')}")
            lines.append('')
            lines.append('### Pearson Correlation (linear relationship)')
            for pair, stats_dict in corr_results.get('pearson', {}).items():
                r = stats_dict['correlation']
                p = stats_dict['p_value']
                sig = '***' if stats_dict['significant'] else 'ns'
                lines.append(f"- {pair}: r={r:+.4f}, p={p:.6f} {sig}")
            lines.append('')
            lines.append('### Spearman Correlation (rank-based)')
            for pair, stats_dict in corr_results.get('spearman', {}).items():
                rho = stats_dict['correlation']
                p = stats_dict['p_value']
                sig = '***' if stats_dict['significant'] else 'ns'
                lines.append(f"- {pair}: ρ={rho:+.4f}, p={p:.6f} {sig}")
        else:
            lines.append('No correlation data available.')
        lines.append('')
        lines.append('## Notes')
        lines.append('- "All Categories" section shows dependency-type rates (quantized, finetuned, adapted, merged, no_dependency) compared across all contributor categories (Industry, Individual, Academic, Non-Profit).')
        lines.append('- Kruskal-Wallis tests compare all categories for each metric.')
        lines.append('- Pairwise Mann-Whitney U tests show individual category comparisons when Kruskal-Wallis is significant.')
        lines.append('- Cliff\'s Delta provides effect-size direction and magnitude.')
        lines.append('- Pearson correlation measures linear relationships; Spearman measures rank-based associations (more robust).')

        with open(filename, 'w', encoding='utf-8') as handle:
            handle.write('\n'.join(lines))
        print(f"✓ Markdown report saved to {filename}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description='Analyze top 100 contributor publishing practices.')
    parser.add_argument('--limit', type=int, default=100000, help='Number of top contributors to include')
    parser.add_argument('--debug-check', action='store_true', help='Run quick quantization diagnostics and exit')
    parser.add_argument('--output-json', default='analysis_results.json', help='Output JSON filename')
    parser.add_argument('--output-md', default='top_contributors_report.md', help='Output markdown filename')
    args = parser.parse_args()

    uri = os.getenv('NEO4J_URI', 'bolt://localhost:7687')
    user = os.getenv('NEO4J_USER', 'neo4j')
    password = os.getenv('NEO4J_PASSWORD', '01234567')

    analyzer = None
    try:
        print('Connecting to Neo4j database...')
        analyzer = TopContributorsAnalysis(uri, user, password)

        print(f'Fetching top {args.limit} contributors...')
        df = analyzer.fetch_data(limit=args.limit)
        print(f'✓ Fetched {len(df)} contributors')
        if args.debug_check:
            analyzer.debug_check_quantization(df)
        else:
            print('Running statistical analysis...')
            results = analyzer.analyze(df)

            analyzer.print_report(results)
            analyzer.save_results(results, args.output_json)
            analyzer.write_markdown_report(results, args.output_md)

    except Exception as exc:
        print(f'❌ Error: {exc}')
        raise
    finally:
        if analyzer is not None:
            analyzer.close()


if __name__ == '__main__':
    main()
