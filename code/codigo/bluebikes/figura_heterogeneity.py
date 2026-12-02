"""Figure: (a) gain of group-fitted over pooled parameters, by rider group; (b) PI vs SP gain by distance band."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
o = json.load(open(os.path.join(HERE, "res_heterogeneity.json")))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.3))
models = [("SP + road type", "#7f7f7f"), ("SP + log-degree penalty + road type", "#1f77b4"), ("PI + road type", "#d95f02")]
groups = list(o["groups"])
for j, (m, col) in enumerate(models):
    for i, g in enumerate(groups):
        r = o["groups"][g]["models"][m]["group_minus_pooled"]; y = i + (j - 1) * 0.22
        a1.errorbar(r["gain"], y, xerr=[[r["gain"] - r["CI95"][0]], [r["CI95"][1] - r["gain"]]], fmt="o", color=col,
                    capsize=3, label=m if i == 0 else None)
a1.axvline(0, color="k", lw=0.8)
a1.set_yticks(range(len(groups)))
a1.set_yticklabels([f"{g}\n(β group {o['groups'][g]['models']['PI + road type']['group_params']['beta']:.2f}"
                    f" vs pooled {o['groups'][g]['models']['PI + road type']['pooled_params']['beta']:.2f})" for g in groups], fontsize=8)
a1.set_xlabel("Gain in test log-likelihood per trip: group-fitted − pooled parameters")
a1.set_title("Do rider groups need their own preferences?", fontsize=10); a1.legend(fontsize=7, loc="lower right")
a1.grid(axis="x", alpha=0.3)
bands = ["0-1 km", "1-2 km", "2-3 km", "3-5 km", "5-100 km"]
x = np.arange(len(bands))
for k, (key, col) in enumerate([("PI + road type vs SP + road type", "#7f7f7f"),
                                ("PI + road type vs SP + log-degree penalty + road type", "#1f77b4")]):
    tab = o["where_gain_comes_from"][key]["by_band"]
    for c, (lab, mk) in enumerate([("same bank", "o"), ("crosses river", "s")]):
        y = [tab.get(f"{b}, {lab}", {}).get("gain_per_trip_in_cell", np.nan) for b in bands]
        a2.plot(x + (c - 0.5) * 0.1, y, mk + "-", color=col, alpha=0.9,
                label=f"{'vs SP + type' if k == 0 else 'vs SP + log-degree + type'}, {lab}")
a2.axhline(0, color="k", lw=0.8); a2.set_xticks(x); a2.set_xticklabels(["0–1", "1–2", "2–3", "3–5", ">5"])
a2.set_xlabel("Shortest-path distance (km)"); a2.set_ylabel("PI gain in log-likelihood per test trip")
a2.set_title("Where the path-integral gain comes from (July → August 2026)", fontsize=10)
a2.legend(fontsize=7); a2.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "heterogeneity.png"), dpi=160)
