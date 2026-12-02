import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__))
C = json.load(open(os.path.join(H, "res_e6c_conc_wc10_.json"))); B = json.load(open(os.path.join(H, "res_e6a_wc.json")))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
for i, g in enumerate(("leisure", "work")):
    ax[0].boxplot([p[g]["gain"] for p in C["placebo"]], positions=[i], widths=.5, showfliers=False)
    ax[0].plot([i], [C["real_theta05_2"][g]["gain"]], "D", color="#d1495b", ms=9, label="real canopy" if i == 0 else None)
ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(["Leisure", "Work and errands"]); ax[0].set_ylabel("cross-fitted gain over λ = 0 (log-lik. per trip)")
ax[0].set_title("a) Gran Concepción walking: WorldCover canopy vs 30 displaced layers"); ax[0].legend(frameon=False, loc="upper left")
import numpy as np
k = ["sp1-sp0", "pi1-pi0"]; lab = ["SP + detour", "Path integral"]
for i, kk in enumerate(k):
    g = B["gain"][kk]; ci = B["CI95"][kk]; ax[1].errorbar(g, i, xerr=[[g - ci[0]], [ci[1] - g]], fmt="o", color="#333", capsize=3)
    ax[1].plot([B["placebo"][kk]["p95"]], [i], "|", color="#1b6ca8", ms=18, label="placebo 95th pct" if i == 0 else None)
ax[1].set_yticks(range(2)); ax[1].set_yticklabels(lab); ax[1].axvline(0, color="grey", lw=.8); ax[1].invert_yaxis(); ax[1].legend(frameon=False)
ax[1].set_xlabel("gain in log-lik. per step (95% block bootstrap)"); ax[1].set_title("b) Boston–Cambridge routes: canopy layer, no gain")
plt.tight_layout(); plt.savefig(os.path.join(H, "e6c_worldcover.png"), dpi=160)
