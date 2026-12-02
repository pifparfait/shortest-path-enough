"""Paper figure: logsum accessibility vs distance-tier accessibility (Concepción walking). Reads res_eod_uaa_copy.json (copy of feynman/uaa-rival results)."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(H, "out")
r = json.load(open(os.path.join(H, "res_eod_uaa_copy.json"))); m = r["models"]
C1, C2, GR = "#1f6f8b", "#d1495b", "#8d99a6"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
rows = [("Strict tiers of the planning tool\n(≤400, 800, 1200 m; 3 parameters)", m["R1"]["ll_test"], GR),
        ("Tiers extended to 2, 3, 5 km\n(6 parameters)", m["R1x"]["ll_test"], C2),
        ("Continuous distance, shortest path\n(1 parameter)", m["SP"]["ll_test"], GR),
        ("Continuous distance, penalised shortest path\n(1 parameter)", m["SPpen"]["ll_test"], GR),
        ("Path integral logsum\n(1 dispersion parameter)", m["PI"]["ll_test"], C1)]
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.25, 1]})
y = list(range(len(rows)))[::-1]
for yi, (lab, v, col) in zip(y, rows):
    ax[0].plot([-4.8, v], [yi, yi], color=col, lw=1, alpha=.35)
    ax[0].plot(v, yi, "o", color=col, ms=9)
    ax[0].text(v + .015, yi, f"{v:.3f}", va="center", ha="left", fontsize=8.5)
ax[0].set_yticks(y); ax[0].set_yticklabels([r_[0] for r_ in rows], fontsize=8)
ax[0].set_xlim(-4.8, -3.8); ax[0].set_xlabel("Held-out log-likelihood per walking trip (higher is better)")
ax[0].set_title("Walking destination choice, Greater Concepción (4,097 test trips)", fontsize=9.5)
bands = ["0-1 km", "1-2 km", "2-3 km", "3-5 km", ">5 km"]; bb = r["by_band"]["PI - R1x"]
for j, b in enumerate(bands):
    c = bb[b]["contribution_to_total"]; lo, hi = c["CI95"]
    ax[1].bar(j, c["gain"], color=C1 if c["gain"] > 0 else C2, alpha=.85)
    ax[1].errorbar(j, c["gain"], yerr=[[c["gain"] - lo], [hi - c["gain"]]], color="k", capsize=3, lw=1)
ax[1].axhline(0, color="k", lw=.8); ax[1].set_xticks(range(5)); ax[1].set_xticklabels([f"{b}\n(n={bb[b]['n_test']:,})" for b in bands], fontsize=8)
ax[1].set_ylabel("Contribution to the difference\nper test trip (path integral − 6-parameter tiers)"); ax[1].set_title("By shortest-path distance band", fontsize=9.5)
fig.tight_layout(); fig.savefig(f"{OUT}/Fig10_accessibility_tiers.png", bbox_inches="tight", dpi=200); print("ok")
