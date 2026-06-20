"""
Plot lineage degree distribution — CCDF with power-law and log-normal fits.
Matches the style of Figure 5.3 in the thesis.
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
ax.set_title(f"Lineage Graph Out-Degree CCDF\n"
             f"(α={alpha:.2f}, verdict: {verdict}, KS p={p:.3f})",
             fontsize=10)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("lineage_degree_ccdf.png", dpi=300, bbox_inches="tight")
plt.savefig("lineage_degree_ccdf.pdf", bbox_inches="tight")
print(f"Saved: lineage_degree_ccdf.png / .pdf")
print(f"Alpha={alpha:.3f}, xmin={xmin}, R={R:.3f}, p={p:.4f}, verdict={verdict}")
