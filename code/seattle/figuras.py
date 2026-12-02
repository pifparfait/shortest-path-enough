import os, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = [("Gran Concepción\n(H3 cells, 1,684 zones)", 9426/(3*1683), 0.027, 0.009, 0.045),
     ("Twin Cities\n(block groups, 1,516)", 21774/(3*1515), -0.045, -0.061, -0.029),
     ("Seattle\n(tracts, 495)", 51196/(3*494), -0.088, -0.102, -0.074)]
f, ax = plt.subplots(figsize=(6.4, 4))
for n, x, g, lo, hi in D:
    ax.errorbar(x, g, yerr=[[g-lo], [hi-g]], fmt="o", capsize=4, color="#1f4e79"); ax.annotate(n, (x, g), textcoords="offset points", xytext=(8, 6), fontsize=8)
ax.axhline(0, color="gray", lw=.8); ax.set_xscale("log"); ax.set_xlim(1, 120)
ax.set_xlabel("Fit-sample trips per extra parameter of b2 (3 × (zones − 1))"); ax.set_ylabel("K2″ (PI): common A_d − own A_d per mode\n(test log-lik. per trip, 95% CI)")
ax.set_title("K2″ across cities", fontsize=10); f.tight_layout(); f.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "figuras", "e2c_k2pp_cities.png"), dpi=200)
