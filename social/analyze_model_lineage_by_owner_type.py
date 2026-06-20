"""
Top Contributors Publishing Practices Analysis

Extended with robust methods for skewed data:
- Bootstrap confidence intervals for means/medians
- Permutation tests
- Brunner-Munzel test (robust to unequal variances)
- Zero-inflation analysis
- All original analyses preserved
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from itertools import combinations
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from neo4j import GraphDatabase
from scipy import stats
from scipy.stats import chi2_contingency, brunnermunzel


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

    LINEAGE_DEPTH_QUERY = """
    // First find top N contributors by model count
    MATCH (owner)-[:PUBLISHED]->(m:SEModel)
    WHERE owner:User OR owner:Organization
    WITH owner, count(DISTINCT m) AS model_count
    ORDER BY model_count DESC
    LIMIT $limit

    // Then get lineage depth for their models only
    WITH owner
    MATCH (owner)-[:PUBLISHED]->(m:SEModel)
    WITH m, owner,
      CASE
        WHEN owner:User THEN 'Individual'
        WHEN owner:Organization AND owner.org_type = 'company' THEN 'Industry'
        WHEN owner:Organization AND owner.org_type IN ['university','classroom'] THEN 'Academic'
        WHEN owner:Organization AND owner.org_type IN ['community','organization','','non-profit','government'] THEN 'Non-Profit'
        ELSE 'Other'
      END AS owner_category,
      CASE
        WHEN owner:User THEN 'User'
        WHEN owner:Organization THEN 'Organization'
      END AS node_type
    OPTIONAL MATCH path = (m)-[:IS_FINETUNED_FROM|IS_QUANTIZED_FROM|IS_ADAPTED_OF|IS_MERGED_OF*1..20]->(ancestor:Model)
    WITH m, owner_category, node_type,
         coalesce(max(length(path)), 0) AS lineage_depth
    RETURN
      coalesce(m.id, m.name, toString(id(m))) AS model_id,
      owner_category,
      node_type,
      lineage_depth,
      toInteger(coalesce(m.likes, 0)) AS likes,
      toInteger(coalesce(m.downloads, 0)) AS downloads
    """

    def __init__(self, uri: str, user: str, password: str):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self) -> None:
        self.driver.close()

    def fetch_data(self, limit: int = 100) -> pd.DataFrame:
        with self.driver.session() as session:
            result = session.run(self.TOP_CONTRIBUTORS_QUERY, limit=limit)
            rows = [record.values() for record in result]
        df = pd.DataFrame(rows, columns=[
            'contributor', 'category', 'node_type', 'model_count',
            'quantized', 'finetuned', 'adapted', 'merged', 'no_dependency',
        ])
        for col in ['model_count', 'quantized', 'finetuned', 'adapted', 'merged', 'no_dependency']:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        return self.prepare_data(df)

    def fetch_lineage_data(self, limit: int = 100) -> pd.DataFrame:
        print(f"Fetching lineage depth data for top {limit} contributors...")
        with self.driver.session() as session:
            result = session.run(self.LINEAGE_DEPTH_QUERY, limit=limit)
            rows = [record.values() for record in result]
        df = pd.DataFrame(rows, columns=[
            'model_id', 'owner_category', 'node_type', 'lineage_depth', 'likes', 'downloads'
        ])
        for col in ['lineage_depth', 'likes', 'downloads']:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)
        print(f"  Fetched {len(df)} models with lineage data")
        return df

    # ══════════════════════════════════════════════════════════════
    # ROBUST STATISTICAL METHODS FOR SKEWED DATA
    # ══════════════════════════════════════════════════════════════

    @staticmethod
    def bootstrap_ci(data: np.ndarray, stat_fn=np.mean, n_boot: int = 10000,
                     ci: float = 0.95, seed: int = 42) -> Dict:
        """Bootstrap confidence interval for any statistic."""
        rng = np.random.RandomState(seed)
        data = np.asarray(data, dtype=float)
        n = len(data)
        if n == 0:
            return {'estimate': 0.0, 'ci_lower': 0.0, 'ci_upper': 0.0, 'se': 0.0}

        boot_stats = np.array([
            stat_fn(rng.choice(data, size=n, replace=True))
            for _ in range(n_boot)
        ])
        alpha = (1 - ci) / 2
        return {
            'estimate': float(stat_fn(data)),
            'ci_lower': float(np.percentile(boot_stats, 100 * alpha)),
            'ci_upper': float(np.percentile(boot_stats, 100 * (1 - alpha))),
            'se': float(np.std(boot_stats)),
        }

    @staticmethod
    def permutation_test(x: np.ndarray, y: np.ndarray, n_perm: int = 10000,
                         seed: int = 42) -> Dict:
        """Two-sample permutation test on difference of means."""
        rng = np.random.RandomState(seed)
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if len(x) == 0 or len(y) == 0:
            return {'observed_diff': 0.0, 'p_value': 1.0, 'significant': False}

        observed = np.mean(x) - np.mean(y)
        combined = np.concatenate([x, y])
        n_x = len(x)
        count = 0
        for _ in range(n_perm):
            rng.shuffle(combined)
            perm_diff = np.mean(combined[:n_x]) - np.mean(combined[n_x:])
            if abs(perm_diff) >= abs(observed):
                count += 1
        p = (count + 1) / (n_perm + 1)  # +1 to avoid p=0
        return {
            'observed_diff': float(observed),
            'p_value': float(p),
            'significant': p < 0.01,
            'n_permutations': n_perm,
        }

    @staticmethod
    def brunner_munzel_test(x: np.ndarray, y: np.ndarray) -> Dict:
        """Brunner-Munzel test — more robust than Mann-Whitney for unequal variances."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if len(x) < 2 or len(y) < 2:
            return {'statistic': None, 'p_value': None, 'significant': None}
        try:
            stat, p = brunnermunzel(x, y)
            return {
                'statistic': float(stat),
                'p_value': float(p),
                'significant': p < 0.01,
            }
        except Exception:
            return {'statistic': None, 'p_value': None, 'significant': None}

    @staticmethod
    def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if len(x) == 0 or len(y) == 0:
            return 0.0
        if len(x) * len(y) <= 50_000_000:
            more = np.sum(x[:, None] > y[None, :])
            less = np.sum(x[:, None] < y[None, :])
        else:
            more, less = 0, 0
            for xi in x:
                more += int(np.sum(xi > y))
                less += int(np.sum(xi < y))
        return float((more - less) / (len(x) * len(y)))

    @staticmethod
    def interpret_cliffs_delta(delta: float) -> str:
        d = abs(delta)
        if d < 0.147: return 'negligible'
        if d < 0.330: return 'small'
        if d < 0.474: return 'medium'
        return 'large'

    @staticmethod
    def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        safe = df['model_count'].replace(0, np.nan)
        for col in ['quantized', 'finetuned', 'adapted', 'merged', 'no_dependency']:
            df[f'{col}_rate'] = (df[col] / safe).fillna(0.0)
        return df

    @staticmethod
    def group_stats(values: pd.Series) -> Dict:
        vals = pd.to_numeric(values, errors='coerce').dropna().values
        if len(vals) == 0:
            return {k: 0.0 for k in ['count', 'mean', 'median', 'std', 'min', 'max', 'q1', 'q3']}
        return {
            'count': int(len(vals)), 'mean': float(np.mean(vals)),
            'median': float(np.median(vals)), 'std': float(np.std(vals)),
            'min': float(np.min(vals)), 'max': float(np.max(vals)),
            'q1': float(np.percentile(vals, 25)), 'q3': float(np.percentile(vals, 75)),
        }

    # ══════════════════════════════════════════════════════════════
    # ROBUST PAIRWISE COMPARISON (all 3 tests + bootstrap)
    # ══════════════════════════════════════════════════════════════

    def robust_pairwise(self, x: np.ndarray, y: np.ndarray,
                        name_x: str = 'A', name_y: str = 'B') -> Dict:
        """Run all robust tests for a single pairwise comparison."""
        result = {}

        # Mann-Whitney U
        if len(x) > 0 and len(y) > 0:
            u_stat, p_mw = stats.mannwhitneyu(x, y, alternative='two-sided')
            result['mann_whitney'] = {'U': float(u_stat), 'p': float(p_mw), 'sig': p_mw < 0.01}
        else:
            result['mann_whitney'] = {'U': None, 'p': None, 'sig': None}

        # Brunner-Munzel
        result['brunner_munzel'] = self.brunner_munzel_test(x, y)

        # Permutation test
        result['permutation'] = self.permutation_test(x, y)

        # Cliff's Delta
        delta = self.cliffs_delta(x, y)
        result['cliffs_delta'] = {
            'value': delta, 'effect': self.interpret_cliffs_delta(delta),
            'direction': f'{name_x} > {name_y}' if delta > 0 else f'{name_y} > {name_x}'
        }

        # Bootstrap CIs for both groups
        result['bootstrap_mean'] = {
            name_x: self.bootstrap_ci(x, stat_fn=np.mean),
            name_y: self.bootstrap_ci(y, stat_fn=np.mean),
        }
        result['bootstrap_median'] = {
            name_x: self.bootstrap_ci(x, stat_fn=np.median),
            name_y: self.bootstrap_ci(y, stat_fn=np.median),
        }

        # Bootstrap CI for the difference of means
        result['bootstrap_diff'] = self.bootstrap_ci_diff(x, y)

        return result

    @staticmethod
    def bootstrap_ci_diff(x: np.ndarray, y: np.ndarray, n_boot: int = 10000,
                          ci: float = 0.95, seed: int = 42) -> Dict:
        """Bootstrap CI for difference of means (x - y)."""
        rng = np.random.RandomState(seed)
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if len(x) == 0 or len(y) == 0:
            return {'diff': 0.0, 'ci_lower': 0.0, 'ci_upper': 0.0, 'contains_zero': True}

        diffs = np.array([
            np.mean(rng.choice(x, len(x), replace=True)) - np.mean(rng.choice(y, len(y), replace=True))
            for _ in range(n_boot)
        ])
        alpha = (1 - ci) / 2
        lo = float(np.percentile(diffs, 100 * alpha))
        hi = float(np.percentile(diffs, 100 * (1 - alpha)))
        return {
            'diff': float(np.mean(x) - np.mean(y)),
            'ci_lower': lo, 'ci_upper': hi,
            'contains_zero': lo <= 0 <= hi,
        }

    # ══════════════════════════════════════════════════════════════
    # LINEAGE DEPTH ANALYSIS (with robust methods)
    # ══════════════════════════════════════════════════════════════

    def analyze_lineage_depth(self, df_lineage: pd.DataFrame) -> Dict:
        results = {}
        categories = ['Individual', 'Industry', 'Academic', 'Non-Profit']
        cat_data = {}
        for cat in categories:
            vals = df_lineage[df_lineage['owner_category'] == cat]['lineage_depth'].dropna().values
            if len(vals) > 0:
                cat_data[cat] = vals

        # Descriptive + bootstrap CIs
        desc = {}
        for cat, vals in cat_data.items():
            d = self.group_stats(pd.Series(vals))
            d['bootstrap_mean'] = self.bootstrap_ci(vals, np.mean)
            d['bootstrap_median'] = self.bootstrap_ci(vals, np.median)
            unique, counts = np.unique(vals, return_counts=True)
            d['depth_distribution'] = {int(u): int(c) for u, c in zip(unique, counts)}
            d['pct_depth_0'] = float(100.0 * np.sum(vals == 0) / len(vals))
            d['pct_depth_1'] = float(100.0 * np.sum(vals == 1) / len(vals))
            d['pct_depth_2plus'] = float(100.0 * np.sum(vals >= 2) / len(vals))
            desc[cat] = d
        results['descriptive'] = desc

        # Kruskal-Wallis
        samples = [v for v in cat_data.values() if len(v) > 0]
        if len(samples) >= 2:
            h, p = stats.kruskal(*samples)
            results['kruskal_wallis'] = {'H': float(h), 'p_value': float(p), 'significant': p < 0.01}
        else:
            results['kruskal_wallis'] = {'H': None, 'p_value': None, 'significant': None}

        # Pairwise: all 3 tests
        pairs = list(combinations(cat_data.keys(), 2))
        n_comp = len(pairs)
        bonf = 0.01 / n_comp if n_comp > 0 else 0.01
        results['bonferroni_alpha'] = bonf

        pairwise = {}
        for g1, g2 in pairs:
            pairwise[f'{g1} vs {g2}'] = self.robust_pairwise(cat_data[g1], cat_data[g2], g1, g2)
        results['pairwise'] = pairwise

        # Binary: User vs Organization
        user_d = df_lineage[df_lineage['node_type'] == 'User']['lineage_depth'].dropna().values
        org_d = df_lineage[df_lineage['node_type'] == 'Organization']['lineage_depth'].dropna().values
        if len(user_d) > 0 and len(org_d) > 0:
            results['user_vs_org'] = self.robust_pairwise(user_d, org_d, 'User', 'Organization')
            results['user_vs_org']['user_stats'] = self.group_stats(pd.Series(user_d))
            results['user_vs_org']['org_stats'] = self.group_stats(pd.Series(org_d))

        # Chi-square: depth category × owner type
        df_chi = df_lineage[df_lineage['owner_category'].isin(categories)].copy()
        df_chi['depth_cat'] = pd.cut(
            df_chi['lineage_depth'], bins=[-1, 0, 1, 2, float('inf')],
            labels=['0 (root)', '1 (direct)', '2 (two-hop)', '3+ (deep)']
        )
        ct = pd.crosstab(df_chi['owner_category'], df_chi['depth_cat'])
        if ct.shape[0] >= 2 and ct.shape[1] >= 2:
            chi2, p_chi, dof, _ = chi2_contingency(ct)
            n_obs = ct.values.sum()
            cramers_v = np.sqrt(chi2 / (n_obs * (min(ct.shape) - 1)))
            results['chi_square_depth'] = {
                'chi2': float(chi2), 'p_value': float(p_chi), 'dof': int(dof),
                'significant': p_chi < 0.01, 'cramers_v': float(cramers_v),
                'pct_table': ct.div(ct.sum(axis=1), axis=0).round(3).to_dict(),
            }

        # Correlations
        corr = {}
        for metric in ['likes', 'downloads']:
            valid = df_lineage[['lineage_depth', metric]].dropna()
            if len(valid) >= 10:
                rho, p = stats.spearmanr(valid['lineage_depth'], valid[metric])
                corr[f'depth_vs_{metric}'] = {
                    'spearman_rho': float(rho), 'p_value': float(p),
                    'significant': p < 0.01, 'n': int(len(valid)),
                }
        results['correlations'] = corr

        return results

    # ══════════════════════════════════════════════════════════════
    # CONTRIBUTOR-LEVEL ANALYSES (with robust methods)
    # ══════════════════════════════════════════════════════════════

    def analyze_node_type_comparison(self, df: pd.DataFrame) -> Dict:
        metrics = ['quantized_rate', 'finetuned_rate', 'adapted_rate', 'merged_rate', 'no_dependency_rate']
        results = {}
        for metric in metrics:
            org_vals = df.loc[df['node_type'] == 'Organization', metric].dropna().values
            ind_vals = df.loc[df['category'] == 'Individual', metric].dropna().values
            s = {
                'organization': self.group_stats(pd.Series(org_vals)),
                'individual': self.group_stats(pd.Series(ind_vals)),
            }
            if len(org_vals) > 0 and len(ind_vals) > 0 and np.unique(np.concatenate([org_vals, ind_vals])).size > 1:
                robust = self.robust_pairwise(org_vals, ind_vals, 'Organization', 'Individual')
                results[metric] = {'descriptive': s, **robust}
            else:
                results[metric] = {'descriptive': s, 'mann_whitney': {'U': None, 'p': None, 'sig': None}}
        return results

    def analyze_correlations(self, df: pd.DataFrame) -> Dict:
        df_clean = df[['quantized_rate', 'finetuned_rate', 'model_count']].dropna()
        if len(df_clean) < 3:
            return {'error': 'Insufficient data'}
        result = {}
        pairs = [('quantized_rate', 'finetuned_rate'),
                 ('quantized_rate', 'model_count'),
                 ('finetuned_rate', 'model_count')]
        for name, fn in [('pearson', stats.pearsonr), ('spearman', stats.spearmanr)]:
            d = {}
            for v1, v2 in pairs:
                r, p = fn(df_clean[v1], df_clean[v2])
                d[f'{v1} vs {v2}'] = {'correlation': float(r), 'p_value': float(p), 'significant': bool(p < 0.05)}
            result[name] = d
        result['n_samples'] = int(len(df_clean))
        return result

    def analyze_metric(self, df: pd.DataFrame, metric: str) -> Dict:
        categories = [c for c in ['Industry', 'Individual', 'Academic', 'Non-Profit'] if c in df['category'].unique()]
        cat_data = {c: df.loc[df['category'] == c, metric].dropna().values for c in categories}
        stats_by_cat = {c: self.group_stats(df.loc[df['category'] == c, metric]) for c in categories}

        # Bootstrap CIs per category
        for c in categories:
            if len(cat_data[c]) > 0:
                stats_by_cat[c]['bootstrap_mean'] = self.bootstrap_ci(cat_data[c], np.mean)

        samples = [v for v in cat_data.values() if len(v) > 0]
        if len(samples) >= 2 and np.unique(np.concatenate(samples)).size > 1:
            h, p = stats.kruskal(*samples)
            kw = {'H': float(h), 'p_value': float(p), 'significant': bool(p < 0.05)}
        else:
            kw = {'H': None, 'p_value': None, 'significant': None}

        pairwise = {}
        for left, right in combinations(categories, 2):
            x, y = cat_data[left], cat_data[right]
            if len(x) == 0 or len(y) == 0:
                continue
            pairwise[f'{left} vs {right}'] = self.robust_pairwise(x, y, left, right)

        return {'metric': metric, 'descriptive_stats': stats_by_cat, 'kruskal_wallis': kw, 'pairwise': pairwise}

    def analyze_quantization_chi_square(self, df: pd.DataFrame) -> Dict:
        categories = ['Individual', 'Industry', 'Academic', 'Non-Profit']
        rows = []
        for cat in categories:
            sub = df[df['category'] == cat]
            if len(sub) == 0: continue
            q = int(sub['quantized'].sum())
            nq = int(sub['model_count'].sum()) - q
            rows.append({'category': cat, 'quantized': q, 'non_quantized': nq, 'total': q + nq})
        if len(rows) < 2:
            return {'error': 'Not enough categories'}

        ct = pd.DataFrame(rows).set_index('category')[['quantized', 'non_quantized']]
        chi2, p, dof, _ = chi2_contingency(ct.values)
        n = ct.values.sum()
        cramers_v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))

        ind = df[df['category'] == 'Individual']
        org = df[df['category'] != 'Individual']
        ind_q = int(ind['quantized'].sum())
        ind_nq = int(ind['model_count'].sum()) - ind_q
        org_q = int(org['quantized'].sum())
        org_nq = int(org['model_count'].sum()) - org_q
        chi2_b, p_b, _, _ = chi2_contingency(np.array([[ind_q, ind_nq], [org_q, org_nq]]))

        return {
            'four_group': {
                'chi2': float(chi2), 'p_value': float(p), 'dof': int(dof),
                'significant': p < 0.01, 'cramers_v': float(cramers_v),
                'pct_quantized': {r['category']: round(100 * r['quantized'] / r['total'], 1)
                                  for r in rows if r['total'] > 0},
            },
            'binary': {
                'chi2': float(chi2_b), 'p_value': float(p_b), 'significant': p_b < 0.01,
                'ind_pct': round(100 * ind_q / (ind_q + ind_nq), 1) if (ind_q + ind_nq) > 0 else 0,
                'org_pct': round(100 * org_q / (org_q + org_nq), 1) if (org_q + org_nq) > 0 else 0,
            }
        }

    # ══════════════════════════════════════════════════════════════
    # FULL ANALYSIS
    # ══════════════════════════════════════════════════════════════

    def analyze(self, df: pd.DataFrame, df_lineage: pd.DataFrame = None) -> Dict:
        df = df.copy().sort_values('model_count', ascending=False).reset_index(drop=True)
        metrics = ['quantized_rate', 'finetuned_rate', 'adapted_rate', 'merged_rate', 'no_dependency_rate']

        result = {
            'generated_at': datetime.now().isoformat(),
            'category_counts': df['category'].value_counts().to_dict(),
            'metric_results': {m: self.analyze_metric(df, m) for m in metrics},
            'node_type_comparison': self.analyze_node_type_comparison(df),
            'correlations': self.analyze_correlations(df),
            'quantization_chi_square': self.analyze_quantization_chi_square(df),
            'top_10_contributors': df.head(10).to_dict(orient='records'),
        }

        if df_lineage is not None and len(df_lineage) > 0:
            result['lineage_depth'] = self.analyze_lineage_depth(df_lineage)

        return result

    # ══════════════════════════════════════════════════════════════
    # REPORT
    # ══════════════════════════════════════════════════════════════

    def print_report(self, results: Dict) -> None:
        print("\n" + "=" * 90)
        print("TOP CONTRIBUTOR PUBLISHING PRACTICES (ROBUST METHODS)")
        print("=" * 90)

        print("\n--- CATEGORY COUNTS ---")
        for cat, count in results['category_counts'].items():
            print(f"  {cat}: {count}")

        print("\n--- TOP 10 CONTRIBUTORS ---")
        top10 = pd.DataFrame(results['top_10_contributors'])
        cols = ['contributor', 'category', 'model_count', 'quantized', 'finetuned', 'no_dependency']
        print(top10[[c for c in cols if c in top10.columns]].to_string(index=False))

        # Kruskal-Wallis
        print("\n--- KRUSKAL-WALLIS SUMMARY ---")
        for metric, mr in results['metric_results'].items():
            kw = mr['kruskal_wallis']
            if kw['H'] is None: continue
            sig = '***' if kw['significant'] else 'ns'
            print(f"  {metric:25s}: H={kw['H']:8.3f}, p={kw['p_value']:.2e} {sig}")

        # Org vs Individual (robust)
        print("\n--- ORGANIZATION vs INDIVIDUAL (3 tests) ---")
        for metric, res in results.get('node_type_comparison', {}).items():
            mw = res.get('mann_whitney', {})
            bm = res.get('brunner_munzel', {})
            perm = res.get('permutation', {})
            cd = res.get('cliffs_delta', {})
            bd = res.get('bootstrap_diff', {})

            org_m = res['descriptive']['organization']['mean']
            ind_m = res['descriptive']['individual']['mean']

            if mw.get('U') is None:
                print(f"  {metric}: insufficient data")
                continue

            print(f"\n  {metric}:")
            print(f"    Org mean={org_m:.3f}, Ind mean={ind_m:.3f}")
            print(f"    Mann-Whitney:    p={mw['p']:.4f} {'***' if mw['sig'] else 'ns'}")
            if bm.get('statistic') is not None:
                print(f"    Brunner-Munzel:  p={bm['p_value']:.4f} {'***' if bm['significant'] else 'ns'}")
            if perm.get('p_value') is not None:
                print(f"    Permutation:     p={perm['p_value']:.4f} {'***' if perm['significant'] else 'ns'}")
            if cd:
                print(f"    Cliff's Delta:   δ={cd['value']:+.4f} ({cd['effect']})")
            if bd:
                print(f"    Bootstrap diff:  {bd['diff']:+.4f} [{bd['ci_lower']:+.4f}, {bd['ci_upper']:+.4f}] "
                      f"{'(contains 0)' if bd['contains_zero'] else '(excludes 0 **)'}")

        # Quantization chi-square
        qcs = results.get('quantization_chi_square', {})
        if qcs and 'error' not in qcs:
            print("\n--- QUANTIZATION × OWNER TYPE (Chi-Square) ---")
            fg = qcs['four_group']
            print(f"  4-group: Chi2={fg['chi2']:.4f}, p={fg['p_value']:.2e}, V={fg['cramers_v']:.4f} "
                  f"{'***' if fg['significant'] else 'ns'}")
            for cat, pct in fg.get('pct_quantized', {}).items():
                print(f"    {cat:15s}: {pct:.1f}% quantized")
            bi = qcs['binary']
            print(f"  Binary: Chi2={bi['chi2']:.4f}, p={bi['p_value']:.2e} {'***' if bi['significant'] else 'ns'}")
            print(f"    Individual: {bi['ind_pct']:.1f}% | Organization: {bi['org_pct']:.1f}%")

        # Correlations
        corr = results.get('correlations', {})
        if corr and 'error' not in corr:
            print(f"\n--- CORRELATIONS (N={corr.get('n_samples', '?')}) ---")
            for pair, s in corr.get('spearman', {}).items():
                sig = '***' if s['significant'] else 'ns'
                print(f"  {pair:45s}: rho={s['correlation']:+.4f}, p={s['p_value']:.2e} {sig}")

        # ── LINEAGE DEPTH (robust) ──
        ld = results.get('lineage_depth')
        if ld:
            print("\n" + "=" * 90)
            print("LINEAGE DEPTH vs OWNER TYPE (ROBUST)")
            print("=" * 90)

            print("\n--- DESCRIPTIVE + BOOTSTRAP CIs ---")
            for cat, s in ld['descriptive'].items():
                bm = s.get('bootstrap_mean', {})
                print(f"  {cat:15s}: N={s['count']:5d}, Mean={s['mean']:.2f} "
                      f"[{bm.get('ci_lower', 0):.2f}, {bm.get('ci_upper', 0):.2f}], "
                      f"Median={s['median']:.1f}, "
                      f"D0={s['pct_depth_0']:.1f}%, D1={s['pct_depth_1']:.1f}%, D2+={s['pct_depth_2plus']:.1f}%")

            kw = ld.get('kruskal_wallis', {})
            if kw.get('H') is not None:
                print(f"\n  Kruskal-Wallis: H={kw['H']:.4f}, p={kw['p_value']:.2e} "
                      f"{'***' if kw['significant'] else 'ns'}")

            print(f"\n--- PAIRWISE (3 tests each, Bonferroni={ld.get('bonferroni_alpha', 0):.4f}) ---")
            for k, v in ld.get('pairwise', {}).items():
                mw = v.get('mann_whitney', {})
                bm = v.get('brunner_munzel', {})
                perm = v.get('permutation', {})
                cd = v.get('cliffs_delta', {})
                bd = v.get('bootstrap_diff', {})

                print(f"\n  {k}:")
                if mw.get('U') is not None:
                    print(f"    Mann-Whitney:    U={mw['U']:.1f}, p={mw['p']:.2e} {'***' if mw['sig'] else 'ns'}")
                if bm.get('statistic') is not None:
                    print(f"    Brunner-Munzel:  W={bm['statistic']:.2f}, p={bm['p_value']:.2e} {'***' if bm['significant'] else 'ns'}")
                if perm.get('p_value') is not None:
                    print(f"    Permutation:     p={perm['p_value']:.4f} {'***' if perm['significant'] else 'ns'}")
                if cd:
                    print(f"    Cliff's Delta:   δ={cd['value']:+.4f} ({cd['effect']}, {cd['direction']})")
                if bd:
                    print(f"    Bootstrap diff:  {bd['diff']:+.4f} [{bd['ci_lower']:+.4f}, {bd['ci_upper']:+.4f}] "
                          f"{'(contains 0)' if bd['contains_zero'] else '(excludes 0 **)'}")

            # User vs Org
            uvo = ld.get('user_vs_org', {})
            if uvo:
                print(f"\n--- USER vs ORGANIZATION (binary, robust) ---")
                us = uvo.get('user_stats', {})
                os_ = uvo.get('org_stats', {})
                print(f"  User: Mean={us.get('mean', 0):.2f}, Org: Mean={os_.get('mean', 0):.2f}")
                mw = uvo.get('mann_whitney', {})
                bm = uvo.get('brunner_munzel', {})
                perm = uvo.get('permutation', {})
                cd = uvo.get('cliffs_delta', {})
                bd = uvo.get('bootstrap_diff', {})
                if mw.get('U'): print(f"  Mann-Whitney:    p={mw['p']:.2e} {'***' if mw['sig'] else 'ns'}")
                if bm.get('statistic'): print(f"  Brunner-Munzel:  p={bm['p_value']:.2e} {'***' if bm['significant'] else 'ns'}")
                if perm.get('p_value'): print(f"  Permutation:     p={perm['p_value']:.4f} {'***' if perm['significant'] else 'ns'}")
                if cd: print(f"  Cliff's Delta:   δ={cd['value']:+.4f} ({cd['effect']})")
                if bd: print(f"  Bootstrap diff:  {bd['diff']:+.4f} [{bd['ci_lower']:+.4f}, {bd['ci_upper']:+.4f}]")

            chi_d = ld.get('chi_square_depth', {})
            if chi_d:
                print(f"\n  Chi-Square (depth cat × owner): Chi2={chi_d['chi2']:.4f}, "
                      f"p={chi_d['p_value']:.2e}, V={chi_d['cramers_v']:.4f} "
                      f"{'***' if chi_d['significant'] else 'ns'}")

            ld_corr = ld.get('correlations', {})
            if ld_corr:
                print(f"\n--- DEPTH CORRELATIONS ---")
                for k, v in ld_corr.items():
                    sig = '***' if v['significant'] else 'ns'
                    print(f"  {k:25s}: rho={v['spearman_rho']:+.4f}, p={v['p_value']:.2e} (N={v['n']}) {sig}")

        # Method summary
        print("\n" + "=" * 90)
        print("METHODS USED (for thesis Methodology section)")
        print("=" * 90)
        print("""
  For skewed, zero-inflated distributions we use multiple robust methods:
  
  1. Mann-Whitney U test     — standard non-parametric rank test
  2. Brunner-Munzel test     — robust to unequal variances & sample sizes
  3. Permutation test        — exact, distribution-free (10,000 permutations)
  4. Cliff's Delta           — non-parametric effect size (|d|: <.147 negligible,
                               <.33 small, <.474 medium, >=.474 large)
  5. Bootstrap CIs           — 95% CIs via 10,000 resamples for means/medians
  6. Bootstrap diff CI       — CI for difference of means (significant if excludes 0)
  7. Chi-square + Cramér's V — for categorical associations
  8. Kruskal-Wallis H        — non-parametric multi-group comparison
  9. Spearman correlation    — rank-based, robust to outliers
  
  A finding is considered robust if at least 2 of the 3 pairwise tests agree
  AND the bootstrap CI for the difference excludes zero.
""")
        print("=" * 90 + "\n")

    def save_results(self, results: Dict, filename: str = 'analysis_results.json') -> None:
        def ser(obj):
            if isinstance(obj, dict): return {str(k): ser(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)): return [ser(i) for i in obj]
            if isinstance(obj, np.ndarray): return ser(obj.tolist())
            if isinstance(obj, (np.integer,)): return int(obj)
            if isinstance(obj, (np.floating,)): return float(obj)
            if isinstance(obj, (np.bool_,)): return bool(obj)
            return obj
        with open(filename, 'w') as f:
            json.dump(ser(results), f, indent=2)
        print(f"Results saved to {filename}")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=100000)
    parser.add_argument('--skip-lineage', action='store_true')
    parser.add_argument('--output-json', default='analysis_results.json')
    args = parser.parse_args()

    uri = os.getenv('NEO4J_URI', 'bolt://localhost:7687')
    user = os.getenv('NEO4J_USER', 'neo4j')
    password = os.getenv('NEO4J_PASSWORD', '01234567')

    analyzer = None
    try:
        print('Connecting to Neo4j...')
        analyzer = TopContributorsAnalysis(uri, user, password)
        print(f'Fetching top {args.limit} contributors...')
        df = analyzer.fetch_data(limit=args.limit)
        print(f'Fetched {len(df)} contributors')

        df_lineage = None
        if not args.skip_lineage:
            df_lineage = analyzer.fetch_lineage_data(limit=args.limit)

        print('Running analysis...')
        results = analyzer.analyze(df, df_lineage)
        analyzer.print_report(results)
        analyzer.save_results(results, args.output_json)

    except Exception as e:
        print(f'Error: {e}')
        import traceback; traceback.print_exc()
    finally:
        if analyzer: analyzer.close()


if __name__ == '__main__':
    main()