"""Route-choice figure (figures/Fig5_route_choice.png) and green-detour figure (figures/Fig6_green_detours.png), values read from results/.
Run: python code/paper_figs/make_fig5_fig6.py"""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.join(ROOT, "figures")
J = lambda p: json.load(open(os.path.join(ROOT, "results", p)))
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
C1, C2 = "#1f6f8b", "#d1495b"

# Route choice: path integral minus shortest path with random detour
rc = []
for label, f in [("Concepción walk", "r2_concepcion_a_pie"), ("Concepción bike", "r2_concepcion_bici"), ("Concepción car", "r2_concepcion_auto"), ("Boston bike", "r2_boston_bici")]:
    d = J(f"rutas/{f}.json"); b = d["bootstrap"]["Integral de caminos − Camino más corto + desvío"]
    rc.append((f"{label} ({d['rutas']:,})", b["mejora_LL_por_paso"], *b["IC95"]))
fig, ax = plt.subplots(figsize=(6, 3))
for i, (nm, v, lo, hi) in enumerate(rc[::-1]):
    ax.plot(v, i, "o", c=C2); ax.plot([lo, hi], [i, i], c=C2, lw=2)
ax.axvline(0, c="k", lw=.7); ax.set_yticks(range(len(rc))); ax.set_yticklabels([r[0] for r in rc[::-1]], fontsize=8)
ax.set_xlabel("Path integral − shortest path with random detour\n(log-lik per step; negative = path integral worse)"); ax.set_title("Route choice: the path integral does not win", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "Fig5_route_choice.png")); plt.close(fig)

# Green detours: gamma of model M2, bootstrap by GPS file
A = {(o["city"], o["mode"], o["sample"]): o for o in J("rutas_verde/results/testA.json") if "fit" in o}
rows = []
for label, city, n in [("Boston bike, green", "boston", True), ("Concepción bike, green", "concepcion", False)]:
    o = A[(city, "bike", "commute")]; h = o["fit"]["any_50"]
    rows.append((f"{label} ({o['trips']:,} trips)" if n else label, h["M2"]["gamma"], *h["boot_file"]["gamma_M2_CI"]))
fig, ax = plt.subplots(figsize=(6, 2.6))
for i, (nm, v, lo, hi) in enumerate(rows[::-1]):
    ax.plot(v, i, "o", c=C1); ax.plot([lo, hi], [i, i], c=C1, lw=2)
ax.axvline(0, c="k", lw=.7); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=8)
ax.set_xlabel("Green-exposure coefficient γ (utility per km)"); ax.set_title("Detours towards green space (GPS traces)", fontsize=10)
ax.set_ylim(-0.5, len(rows) - 0.5)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "Fig6_green_detours.png"), bbox_inches="tight"); plt.close(fig)
for r in rc + rows: print(r[0], *[round(float(x), 4) for x in r[1:]])
