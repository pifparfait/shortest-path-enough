"""fig_uaa.py — figure for UAA_RESULTS.md from res_eod_uaa.json."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__))
r = json.load(open(os.path.join(H, "res_eod_uaa.json")))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
rows = [("PI − R1x (extended UAA tiers)", "PI - R1x"), ("PI − R1 (strict UAA tiers)", "PI - R1"), ("SPpen − R1x", "SPpen - R1x"),
        ("R1x − SP_UAA", "R1x - SP_UAA"), ("SP_UAA − SP (network effect)", "SP_UAA - SP"), ("PI − SPpen", "PI - SPpen")]
for i, (lab, k) in enumerate(rows[::-1]):
    c = r["comparisons"][k]; lo, hi = c["CI95"]
    ax[0].errorbar(c["gain"], i, xerr=[[c["gain"] - lo], [hi - c["gain"]]], fmt="o", color="#1b6ca8", capsize=3)
ax[0].axvline(0, color="k", lw=0.8); ax[0].set_yticks(range(len(rows))); ax[0].set_yticklabels([x[0] for x in rows[::-1]], fontsize=8)
ax[0].set_xlabel("Δ test log-likelihood per trip (95% CI, bootstrap over origin cells)"); ax[0].set_title("Walking, destination choice")
bands = ["0-1 km", "1-2 km", "2-3 km", "3-5 km", ">5 km"]; bb = r["by_band"]["PI - R1x"]
x = range(len(bands))
for j, b in enumerate(bands):
    c = bb[b]["contribution_to_total"]; lo, hi = c["CI95"]
    ax[1].bar(j, c["gain"], color="#1b6ca8" if c["gain"] > 0 else "#c0504d", alpha=.8)
    ax[1].errorbar(j, c["gain"], yerr=[[c["gain"] - lo], [hi - c["gain"]]], color="k", capsize=3)
ax[1].axhline(0, color="k", lw=0.8); ax[1].set_xticks(list(x)); ax[1].set_xticklabels([f"{b}\n(n={bb[b]['n_test']})" for b in bands], fontsize=8)
ax[1].set_ylabel("Contribution to PI − R1x (per test trip)"); ax[1].set_title("By shortest-path distance band")
plt.tight_layout(); plt.savefig(os.path.join(H, "figuras", "uaa_rival.png"), dpi=170)
