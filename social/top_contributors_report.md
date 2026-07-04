# Top Contributors Publishing Practices Analysis

Generated at: 2026-07-04T21:54:04.892513

## Category Counts
- Individual: 1302
- Industry: 179
- Non-Profit: 140
- Academic: 42

## Statistical Summary
- quantized_rate: H=11.588, p=0.008937, significant=True
- finetuned_rate: H=1.477, p=0.687629, significant=False
- adapted_rate: H=0.000, p=1.000000, significant=False
- merged_rate: H=0.000, p=1.000000, significant=False
- no_dependency_rate: H=0.000, p=1.000000, significant=False

## All Categories: Dependency-Type Rates

### quantized_rate
Kruskal-Wallis: H=11.588, p=0.008937, significant=True

**Category Means:**
- Industry: mean=0.1825, median=0.0000, n=179
- Individual: mean=0.1610, median=0.0000, n=1302
- Academic: mean=0.0238, median=0.0000, n=42
- Non-Profit: mean=0.1970, median=0.0000, n=140

**Significant Pairwise Comparisons:**
- Industry vs Academic: p=0.001989, δ=+0.2138 (small)
- Individual vs Academic: p=0.008288, δ=+0.1594 (small)
- Academic vs Non-Profit: p=0.001945, δ=-0.2168 (small)

### finetuned_rate
Kruskal-Wallis: H=1.477, p=0.687629, significant=False

**Category Means:**
- Industry: mean=0.4625, median=0.4211, n=179
- Individual: mean=0.4499, median=0.0000, n=1302
- Academic: mean=0.5394, median=0.7072, n=42
- Non-Profit: mean=0.4541, median=0.3333, n=140

### adapted_rate
Kruskal-Wallis: H=0.000, p=1.000000, significant=False

**Category Means:**
- Industry: mean=0.0000, median=0.0000, n=179
- Individual: mean=0.0000, median=0.0000, n=1302
- Academic: mean=0.0000, median=0.0000, n=42
- Non-Profit: mean=0.0000, median=0.0000, n=140

### merged_rate
Kruskal-Wallis: H=0.000, p=1.000000, significant=False

**Category Means:**
- Industry: mean=0.0000, median=0.0000, n=179
- Individual: mean=0.0000, median=0.0000, n=1302
- Academic: mean=0.0000, median=0.0000, n=42
- Non-Profit: mean=0.0000, median=0.0000, n=140

### no_dependency_rate
Kruskal-Wallis: H=0.000, p=1.000000, significant=False

**Category Means:**
- Industry: mean=0.0000, median=0.0000, n=179
- Individual: mean=0.0000, median=0.0000, n=1302
- Academic: mean=0.0000, median=0.0000, n=42
- Non-Profit: mean=0.0000, median=0.0000, n=140

## Top 10 Contributors

| Contributor | Category | Node Type | Model Count | Quantized | Finetuned | Adapted | Merged | No Dependency |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RichardErkhov | Individual | User | 262 | 209 | 1 | 0 | 0 | 0 |
| mradermacher | Individual | User | 226 | 47 | 114 | 0 | 0 | 0 |
| TheBloke | Individual | User | 162 | 126 | 28 | 0 | 0 | 0 |
| unsloth | Industry | Organization | 64 | 39 | 25 | 0 | 0 | 0 |
| prithivMLmods | Individual | User | 63 | 19 | 42 | 0 | 0 | 0 |
| RedHatAI | Industry | Organization | 62 | 53 | 9 | 0 | 0 | 0 |
| QuantFactory | Non-Profit | Organization | 40 | 35 | 4 | 0 | 0 | 0 |
| cyankiwi | Industry | Organization | 38 | 37 | 1 | 0 | 0 | 0 |
| Qwen | Industry | Organization | 37 | 20 | 15 | 0 | 0 | 0 |
| Salesforce | Industry | Organization | 36 | 0 | 23 | 0 | 0 | 0 |

## Correlation Analysis
Sample size: 1663

### Pearson Correlation (linear relationship)
- quantized_rate vs finetuned_rate: r=-0.3972, p=0.000000 ***
- quantized_rate vs model_count: r=+0.0925, p=0.000158 ***
- finetuned_rate vs model_count: r=-0.0272, p=0.268010 ns

### Spearman Correlation (rank-based)
- quantized_rate vs finetuned_rate: ρ=-0.3679, p=0.000000 ***
- quantized_rate vs model_count: ρ=+0.2100, p=0.000000 ***
- finetuned_rate vs model_count: ρ=+0.0055, p=0.824165 ns

## Notes
- "All Categories" section shows dependency-type rates (quantized, finetuned, adapted, merged, no_dependency) compared across all contributor categories (Industry, Individual, Academic, Non-Profit).
- Kruskal-Wallis tests compare all categories for each metric.
- Pairwise Mann-Whitney U tests show individual category comparisons when Kruskal-Wallis is significant.
- Cliff's Delta provides effect-size direction and magnitude.
- Pearson correlation measures linear relationships; Spearman measures rank-based associations (more robust).