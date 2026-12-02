"""Figure: gain in log-likelihood per trip of the path integral (stable F) over shortest-path rivals, with 95 % CI."""
import json, os
import matplotlib, matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = [("PI vs SP", "PI (stable F) - SP", "PI (stable F) + road type - SP + road type"),
        ("PI vs SP + log-degree penalty", "PI (stable F) - SP + log-degree penalty",
         "PI (stable F) + road type - SP + log-degree penalty + road type"),
        ("PI vs SP + per-intersection cost", "PI (stable F) - SP + per-intersection cost",
         "PI (stable F) + road type - SP + per-intersection cost + road type"),
        ("Chains merged: PI vs SP", "PI (stable F), chains merged - SP, chains merged",
         "PI (stable F), chains merged + road type - SP, chains merged + road type"),
        ("Chains merged: PI vs SP + log-degree", "PI (stable F), chains merged - SP + log-degree penalty",
         "PI (stable F), chains merged + road type - SP + log-degree penalty + road type")]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, (f, title) in zip(axes, [("res_robust_2026.json", "July 2026 → August 2026"),
                                 ("res_robust_2024.json", "July 2024 → August 2026")]):
    b = json.load(open(os.path.join(HERE, f)))["bootstrap"]
    for i, (lab, k0, k1) in enumerate(ROWS):
        for off, k, c, name in ((-0.15, k0, "#1f77b4", "no road type"), (0.15, k1, "#d95f02", "with road type")):
            g = b[k]; y = len(ROWS) - 1 - i + off
            ax.errorbar(g["gain_LL_per_trip"], y, xerr=[[g["gain_LL_per_trip"] - g["CI95"][0]], [g["CI95"][1] - g["gain_LL_per_trip"]]],
                        fmt="o", color=c, capsize=3, label=name if i == 0 else None)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([r[0] for r in ROWS][::-1])
    ax.set_xlabel("Gain in log-likelihood per trip (test month)"); ax.set_title(title, fontsize=10)
    ax.grid(axis="x", alpha=0.3); ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
axes[0].legend(loc="lower right", fontsize=8)
fig.suptitle("Path integral (stable F) vs shortest-path rivals, 95 % CI over origin stations", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "robustness.png"), dpi=160)
