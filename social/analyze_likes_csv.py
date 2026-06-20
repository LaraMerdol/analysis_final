"""
Statistical Analysis: Social Community Model Likes by Organization Type
Alternative version that works with CSV data (no Neo4j required)

This script compares likes between Company (Industry) and Non-Company organizations
using Mann-Whitney U Test and Cliff's Delta for effect size.
"""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict
import json
from datetime import datetime


class LikesAnalysisCSV:
    """Analyze likes by organization type from CSV file"""
    
    def __init__(self, csv_file: str):
        """Initialize with CSV file"""
        self.csv_file = csv_file
    
    def load_data(self) -> pd.DataFrame:
        """Load data from CSV"""
        df = pd.read_csv(self.csv_file)
        df['likes'] = pd.to_numeric(df['likes'], errors='coerce')
        return df
    
    @staticmethod
    def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
        """
        Calculate Cliff's Delta - non-parametric effect size measure
        
        Args:
            x: First group data
            y: Second group data
        
        Returns:
            Cliff's Delta value (range: -1 to +1)
            
        Interpretation:
            |δ| < 0.147: negligible
            |δ| < 0.330: small
            |δ| < 0.474: medium
            |δ| ≥ 0.474: large
        """
        n1, n2 = len(x), len(y)
        
        # Count how many times x > y and x < y
        dominance = 0
        for xi in x:
            for yi in y:
                if xi > yi:
                    dominance += 1
                elif xi < yi:
                    dominance -= 1
        
        # Calculate delta
        delta = dominance / (n1 * n2)
        return delta
    
    @staticmethod
    def interpret_cliffs_delta(delta: float) -> str:
        """Interpret Cliff's Delta magnitude"""
        abs_delta = abs(delta)
        if abs_delta < 0.147:
            return "negligible"
        elif abs_delta < 0.330:
            return "small"
        elif abs_delta < 0.474:
            return "medium"
        else:
            return "large"
    
    def analyze(self, df: pd.DataFrame) -> Dict:
        """
        Perform statistical analysis on likes by organization type
        
        Separates data into:
        - Company: Industry organizations
        - Non-Company: Academic, Non-Profit, Other organizations
        """
        
        # Compute per-group statistics
        # Expect column name to be either 'owner_category' or 'organization_type'
        col = 'owner_category' if 'owner_category' in df.columns else 'organization_type'
        groups = sorted(df[col].dropna().unique().tolist())
        group_stats = {}
        group_data = {}
        for g in groups:
            vals = df[df[col] == g]['likes'].dropna().values
            vals = vals[~np.isnan(vals)]
            group_data[g] = vals
            if len(vals) == 0:
                stats_dict = {'count': 0, 'mean': 0.0, 'median': 0.0, 'std': 0.0, 'min': 0.0, 'max': 0.0, 'q1': 0.0, 'q3': 0.0}
            else:
                stats_dict = {
                    'count': int(len(vals)),
                    'mean': float(np.mean(vals)),
                    'median': float(np.median(vals)),
                    'std': float(np.std(vals)),
                    'min': float(np.min(vals)),
                    'max': float(np.max(vals)),
                    'q1': float(np.percentile(vals, 25)),
                    'q3': float(np.percentile(vals, 75)),
                }
            group_stats[g] = stats_dict

        # Pairwise comparisons
        pairwise = {}
        for i in range(len(groups)):
            for j in range(i+1, len(groups)):
                g1 = groups[i]
                g2 = groups[j]
                x = group_data[g1]
                y = group_data[g2]
                if len(x) == 0 or len(y) == 0:
                    mw = {'statistic': None, 'p_value': None, 'significant': None}
                    delta = None
                else:
                    stat, p = stats.mannwhitneyu(x, y, alternative='two-sided')
                    delta_val = self.cliffs_delta(x, y)
                    mw = {'statistic': float(stat), 'p_value': float(p), 'significant': p < 0.05}
                    delta = {'value': float(delta_val), 'interpretation': self.interpret_cliffs_delta(delta_val), 'magnitude': abs(delta_val)}
                pairwise[f"{g1} vs {g2}"] = {'mann_whitney_u': mw, 'cliffs_delta': delta}

        # Company vs others summary
        company = group_data.get('Industry', np.array([]))
        non_company = np.concatenate([group_data.get(g, np.array([])) for g in groups if g != 'Industry']) if len(groups) > 1 else np.array([])
        if len(company) > 0 and len(non_company) > 0:
            stat, p = stats.mannwhitneyu(company, non_company, alternative='two-sided')
            delta_val = self.cliffs_delta(company, non_company)
            summary_mw = {'statistic': float(stat), 'p_value': float(p), 'significant': p < 0.05}
            summary_delta = {'value': float(delta_val), 'interpretation': self.interpret_cliffs_delta(delta_val), 'magnitude': abs(delta_val), 'direction': 'Company > Non-Company' if delta_val > 0 else 'Non-Company > Company'}
            ratio = float(group_stats['Industry']['mean']) / float(np.mean(non_company)) if np.mean(non_company) > 0 else float('inf')
        else:
            summary_mw = {'statistic': None, 'p_value': None, 'significant': None}
            summary_delta = None
            ratio = float('inf')

        return {
            'group_stats': group_stats,
            'pairwise': pairwise,
            'company_vs_others': {
                'mann_whitney_u': summary_mw,
                'cliffs_delta': summary_delta,
                'ratio': ratio
            },
            'data_distribution': {g: group_data[g].tolist() for g in groups}
        }
    
    def print_report(self, results: Dict) -> None:
        """Print formatted analysis report"""
        print("\n" + "="*80)
        print("STATISTICAL ANALYSIS: LIKES BY OWNER CATEGORY")
        print("="*80)

        print("\n" + "-"*80)
        print("DESCRIPTIVE STATISTICS (per group)")
        print("-"*80)
        for g, s in results['group_stats'].items():
            print(f"\n📊 {g}:")
            print(f"  Count: {s['count']}")
            print(f"  Mean:  {s['mean']:.2f}")
            print(f"  Median:{s['median']:.2f}")
            print(f"  Std:   {s['std']:.2f}")
            print(f"  Range: [{s['min']:.2f}, {s['max']:.2f}]")
            print(f"  IQR:   [{s['q1']:.2f}, {s['q3']:.2f}]")

        print("\n" + "-"*80)
        print("PAIRWISE COMPARISONS (Mann-Whitney U & Cliff's Delta)")
        print("-"*80)
        for k, v in results['pairwise'].items():
            mw = v['mann_whitney_u']
            cd = v['cliffs_delta']
            print(f"\n{k}:")
            if mw['statistic'] is None:
                print("  Not enough data for comparison")
                continue
            print(f"  U statistic: {mw['statistic']:.2f}, p-value: {mw['p_value']:.6f}, significant: {mw['significant']}")
            if cd is not None:
                print(f"  Cliff's Delta: {cd['value']:.4f} ({cd['interpretation']}, |δ|={cd['magnitude']:.4f})")

        print("\n" + "-"*80)
        print("COMPANY (Industry) vs Others Summary")
        print("-"*80)
        summary = results['company_vs_others']
        mw = summary['mann_whitney_u']
        cd = summary['cliffs_delta']
        print(f"  Ratio (Industry mean / Others mean): {summary['ratio']:.2f}×")
        if mw['statistic'] is not None:
            print(f"  U statistic: {mw['statistic']:.2f}, p-value: {mw['p_value']:.6f}, significant: {mw['significant']}")
        if cd is not None:
            print(f"  Cliff's Delta: {cd['value']:.4f} ({cd['interpretation']}) Direction: {cd.get('direction','')}")

        print("\n" + "="*80 + "\n")
    
    def save_results(self, results: Dict, filename: str = "analysis_results.json") -> None:
        """Save results to JSON file"""
        # Recursive converter to make results JSON serializable (handles numpy types/arrays)
        def make_serializable(obj):
            if isinstance(obj, dict):
                return {str(k): make_serializable(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [make_serializable(x) for x in obj]
            if isinstance(obj, np.ndarray):
                return make_serializable(obj.tolist())
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, (np.bool_,)):
                return bool(obj)
            if isinstance(obj, (pd.Timestamp,)):
                return obj.isoformat()
            return obj

        results_serializable = {'timestamp': datetime.now().isoformat()}
        results_serializable.update(make_serializable(results))

        with open(filename, 'w') as f:
            json.dump(results_serializable, f, indent=2)
        print(f"✓ Results saved to {filename}")


def main():
    """Main execution"""
    import sys
    
    # CSV file path
    CSV_FILE = "likes_data.csv"  # Update with your CSV file path
    
    try:
        print(f"Loading data from {CSV_FILE}...")
        analyzer = LikesAnalysisCSV(CSV_FILE)
        df = analyzer.load_data()
        print(f"✓ Loaded {len(df)} records")
        
        print("\nPerforming statistical analysis...")
        results = analyzer.analyze(df)
        
        # Print report
        analyzer.print_report(results)
        
        # Save results
        analyzer.save_results(results)
        
        # Print category breakdown
        print("Data Breakdown by Organization Type:")
        print(df['organization_type'].value_counts())
        print()
        
    except FileNotFoundError:
        print(f"❌ Error: File '{CSV_FILE}' not found")
        print("\nExpected CSV format:")
        print("  model_id,organization_type,likes")
        print("  model_1,Industry,150.5")
        print("  model_2,Academic,3.2")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        print("\nMake sure CSV file has columns: model_id, organization_type, likes")
        print("Ensure required packages are installed: pip install -r requirements.txt")
        sys.exit(1)


if __name__ == "__main__":
    main()
