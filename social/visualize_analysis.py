"""
Visualization utilities for Social Community Model Likes Analysis

Creates charts and plots for presenting statistical analysis results.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Tuple
import json


class LikesAnalysisVisualizer:
    """Create visualizations for likes analysis"""
    
    def __init__(self, style: str = "seaborn-v0_8-darkgrid"):
        """Initialize visualization settings"""
        try:
            sns.set_style(style)
        except:
            sns.set_style("darkgrid")
        plt.rcParams['figure.figsize'] = (14, 10)
        plt.rcParams['font.size'] = 11
    
    def create_comparison_plots(self, results: Dict, company_likes: np.ndarray, 
                                non_company_likes: np.ndarray, save_path: str = "analysis_plots.png") -> None:
        """Create comprehensive comparison plots"""
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Likes Comparison: Company vs Non-Company Organizations', 
                     fontsize=16, fontweight='bold', y=1.00)
        
        # Plot 1: Box Plot Comparison
        ax1 = axes[0, 0]
        data_to_plot = [company_likes, non_company_likes]
        bp = ax1.boxplot(data_to_plot, labels=['Company\n(Industry)', 'Non-Company\n(Academic, Non-Profit, Other)'],
                         patch_artist=True, showmeans=True)
        
        # Color the boxes
        colors = ['#2ecc71', '#e74c3c']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax1.set_ylabel('Likes', fontweight='bold')
        ax1.set_title('Box Plot Comparison', fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Violin Plot
        ax2 = axes[0, 1]
        parts = ax2.violinplot([company_likes, non_company_likes], positions=[1, 2], 
                              showmeans=True, showmedians=True)
        ax2.set_xticks([1, 2])
        ax2.set_xticklabels(['Company\n(Industry)', 'Non-Company\n(Academic, Non-Profit, Other)'])
        ax2.set_ylabel('Likes', fontweight='bold')
        ax2.set_title('Distribution Comparison (Violin Plot)', fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Plot 3: Histogram Overlay
        ax3 = axes[1, 0]
        bins = 30
        ax3.hist(company_likes, bins=bins, alpha=0.6, label='Company', color='#2ecc71', edgecolor='black')
        ax3.hist(non_company_likes, bins=bins, alpha=0.6, label='Non-Company', color='#e74c3c', edgecolor='black')
        ax3.set_xlabel('Likes', fontweight='bold')
        ax3.set_ylabel('Frequency', fontweight='bold')
        ax3.set_title('Distribution Histogram', fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3, axis='y')
        
        # Plot 4: Statistical Summary
        ax4 = axes[1, 1]
        ax4.axis('off')
        
        # Create summary text
                # Prepare summary using new result structure
                gs = results.get('group_stats', {})
                comp = gs.get('Industry', {})
                others_mean = None
                if 'company_vs_others' in results:
                        others_mean = None
                        ratio = results['company_vs_others'].get('ratio')
                summary_text = f"""
STATISTICAL SUMMARY

COMPANY (INDUSTRY)
    • Count: {comp.get('count', 0)}
    • Mean: {comp.get('mean', 0.0):.2f}
    • Median: {comp.get('median', 0.0):.2f}
    • Std Dev: {comp.get('std', 0.0):.2f}
    • Min - Max: {comp.get('min', 0.0):.2f} - {comp.get('max', 0.0):.2f}

NON-COMPANY (combined)
    • Mean ratio vs Industry: {results.get('company_vs_others', {}).get('ratio', float('nan')):.2f}×

MANN-WHITNEY U TEST
    • See detailed pairwise comparisons in report

CLIFF'S DELTA
    • See detailed pairwise comparisons in report
                """
        
        ax4.text(0.1, 0.95, summary_text, transform=ax4.transAxes, 
                fontfamily='monospace', fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Plots saved to {save_path}")
        plt.close()
    
    def create_detailed_comparison(self, company_likes: np.ndarray, 
                                   non_company_likes: np.ndarray, 
                                   save_path: str = "detailed_comparison.png") -> None:
        """Create detailed comparison with more statistical visualizations"""
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle('Detailed Statistical Comparison', fontsize=16, fontweight='bold')
        
        # Plot 1: Mean comparison with error bars
        ax1 = axes[0, 0]
        groups = ['Company', 'Non-Company']
        means = [np.mean(company_likes), np.mean(non_company_likes)]
        stds = [np.std(company_likes), np.std(non_company_likes)]
        colors = ['#2ecc71', '#e74c3c']
        
        bars = ax1.bar(groups, means, yerr=stds, capsize=10, color=colors, alpha=0.7, edgecolor='black')
        ax1.set_ylabel('Mean Likes', fontweight='bold')
        ax1.set_title('Mean Likes Comparison', fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, mean in zip(bars, means):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{mean:.2f}',
                    ha='center', va='bottom', fontweight='bold')
        
        # Plot 2: Median comparison
        ax2 = axes[0, 1]
        medians = [np.median(company_likes), np.median(non_company_likes)]
        bars = ax2.bar(groups, medians, color=colors, alpha=0.7, edgecolor='black')
        ax2.set_ylabel('Median Likes', fontweight='bold')
        ax2.set_title('Median Likes Comparison', fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        
        for bar, median in zip(bars, medians):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{median:.2f}',
                    ha='center', va='bottom', fontweight='bold')
        
        # Plot 3: Ratio visualization
        ax3 = axes[0, 2]
        ratio = np.mean(company_likes) / np.mean(non_company_likes) if np.mean(non_company_likes) > 0 else float('inf')
        ax3.barh(['Ratio'], [ratio], color='#3498db', alpha=0.7, edgecolor='black')
        ax3.set_xlabel('Ratio (Company / Non-Company)', fontweight='bold')
        ax3.set_title('Likes Ratio', fontweight='bold')
        ax3.text(ratio/2, 0, f'{ratio:.2f}×', ha='center', va='center', 
                fontweight='bold', fontsize=14, color='white')
        
        # Plot 4: Cumulative distribution
        ax4 = axes[1, 0]
        sorted_company = np.sort(company_likes)
        sorted_non_company = np.sort(non_company_likes)
        ax4.plot(sorted_company, np.arange(1, len(sorted_company)+1), 
                label='Company', linewidth=2, color='#2ecc71')
        ax4.plot(sorted_non_company, np.arange(1, len(sorted_non_company)+1), 
                label='Non-Company', linewidth=2, color='#e74c3c')
        ax4.set_xlabel('Likes', fontweight='bold')
        ax4.set_ylabel('Cumulative Count', fontweight='bold')
        ax4.set_title('Cumulative Distribution', fontweight='bold')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # Plot 5: Percentiles comparison
        ax5 = axes[1, 1]
        percentiles = [25, 50, 75]
        company_perc = [np.percentile(company_likes, p) for p in percentiles]
        non_company_perc = [np.percentile(non_company_likes, p) for p in percentiles]
        
        x = np.arange(len(percentiles))
        width = 0.35
        ax5.bar(x - width/2, company_perc, width, label='Company', color='#2ecc71', alpha=0.7, edgecolor='black')
        ax5.bar(x + width/2, non_company_perc, width, label='Non-Company', color='#e74c3c', alpha=0.7, edgecolor='black')
        ax5.set_ylabel('Likes', fontweight='bold')
        ax5.set_title('Percentiles Comparison', fontweight='bold')
        ax5.set_xticks(x)
        ax5.set_xticklabels([f'{p}th' for p in percentiles])
        ax5.legend()
        ax5.grid(True, alpha=0.3, axis='y')
        
        # Plot 6: Data size comparison
        ax6 = axes[1, 2]
        sizes = [len(company_likes), len(non_company_likes)]
        ax6.pie(sizes, labels=groups, autopct='%1.1f%%', colors=colors, 
               startangle=90, explode=(0.05, 0.05))
        ax6.set_title('Sample Size Distribution', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Detailed plots saved to {save_path}")
        plt.close()
    
    def create_effect_size_visualization(self, delta: float, save_path: str = "effect_size.png") -> None:
        """Create visualization of effect size (Cliff's Delta)"""
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle("Effect Size Visualization (Cliff's Delta)", fontsize=14, fontweight='bold')
        
        # Plot 1: Delta value on scale
        ax1.set_xlim(-1, 1)
        ax1.set_ylim(-0.5, 1.5)
        
        # Draw scale
        scale_y = 0.5
        ax1.plot([-1, 1], [scale_y, scale_y], 'k-', linewidth=2)
        
        # Mark regions
        regions = [
            (-1, -0.474, '#d32f2f', 'Negligible\n(Large opposite)'),
            (-0.474, -0.33, '#f57c00', 'Small\n(opposite)'),
            (-0.33, -0.147, '#fbc02d', 'Medium\n(opposite)'),
            (-0.147, 0.147, '#4caf50', 'Negligible'),
            (0.147, 0.33, '#fbc02d', 'Small'),
            (0.33, 0.474, '#f57c00', 'Medium'),
            (0.474, 1, '#d32f2f', 'Large'),
        ]
        
        for start, end, color, label in regions:
            ax1.barh(scale_y-0.1, end-start, left=start, height=0.2, color=color, alpha=0.6, edgecolor='black', linewidth=0.5)
        
        # Mark current delta
        ax1.plot([delta, delta], [scale_y-0.15, scale_y+0.15], 'b-', linewidth=3, label=f'δ = {delta:.4f}')
        ax1.scatter([delta], [scale_y], s=200, c='blue', marker='o', zorder=5, edgecolor='black', linewidth=2)
        
        ax1.set_xlabel('Cliff\'s Delta', fontweight='bold')
        ax1.set_yticks([])
        ax1.set_title('Delta Value on Effect Size Scale', fontweight='bold')
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3, axis='x')
        
        # Plot 2: Interpretation
        ax2.axis('off')
        
        abs_delta = abs(delta)
        if abs_delta < 0.147:
            interpretation = "NEGLIGIBLE"
            color = "#4caf50"
            meaning = "Minimal practical difference between groups"
        elif abs_delta < 0.33:
            interpretation = "SMALL"
            color = "#fbc02d"
            meaning = "Small practical difference between groups"
        elif abs_delta < 0.474:
            interpretation = "MEDIUM"
            color = "#f57c00"
            meaning = "Medium practical difference between groups"
        else:
            interpretation = "LARGE"
            color = "#d32f2f"
            meaning = "Large practical difference between groups"
        
        direction = "Company > Non-Company" if delta > 0 else "Non-Company > Company"
        
        summary = f"""
CLIFF'S DELTA INTERPRETATION

Value: {delta:.4f}
Magnitude: {interpretation}
Direction: {direction}

Meaning: {meaning}

Scale Reference:
  |δ| < 0.147 → Negligible
  |δ| < 0.330 → Small
  |δ| < 0.474 → Medium
  |δ| ≥ 0.474 → Large

Practical Significance:
  With δ = {abs_delta:.4f}, the effect size is {interpretation.lower()}.
  {'✓ Strong evidence of practical difference' if abs_delta >= 0.474 else '! Moderate to weak practical evidence'}
        """
        
        ax2.text(0.1, 0.95, summary, transform=ax2.transAxes, 
                fontfamily='monospace', fontsize=11, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor=color, alpha=0.3, edgecolor='black', linewidth=2))
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Effect size visualization saved to {save_path}")
        plt.close()


def visualize_results_from_json(json_file: str, output_dir: str = ".") -> None:
    """Load results from JSON and create visualizations"""
    
    with open(json_file, 'r') as f:
        results = json.load(f)
    
    # New JSON format stores distributions per group
    dist = results.get('data_distribution', {})
    company_likes = np.array(dist.get('Industry', []))
    # concatenate all non-Industry groups
    non_company_keys = [k for k in dist.keys() if k != 'Industry']
    non_company_likes = np.concatenate([np.array(dist.get(k, [])) for k in non_company_keys]) if non_company_keys else np.array([])
    
    visualizer = LikesAnalysisVisualizer()
    
    # Create all visualizations
    visualizer.create_comparison_plots(results, company_likes, non_company_likes, 
                                       f"{output_dir}/analysis_plots.png")
    visualizer.create_detailed_comparison(company_likes, non_company_likes, 
                                          f"{output_dir}/detailed_comparison.png")
    # effect size from company_vs_others if present
    cd_val = None
    if 'company_vs_others' in results and results['company_vs_others'].get('cliffs_delta'):
        cd = results['company_vs_others']['cliffs_delta']
        cd_val = cd.get('value')
    if cd_val is not None:
        visualizer.create_effect_size_visualization(cd_val, f"{output_dir}/effect_size.png")
    
    print(f"\n✓ All visualizations created in {output_dir}/")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        json_file = sys.argv[1]
        output_dir = sys.argv[2] if len(sys.argv) > 2 else "."
        visualize_results_from_json(json_file, output_dir)
    else:
        print("Usage: python visualize_analysis.py <results.json> [output_directory]")
        print("Example: python visualize_analysis.py analysis_results.json ./plots")
