"""Results figure with the real OpenStreetMap network (reads res_osm_2026.json and res_osm_2024.json)."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
r26 = json.load(open("res_osm_2026.json"))["resultado"]; r24 = json.load(open("res_osm_2024.json"))["resultado"]
INK, INK2, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
C26, C24 = "#2a78d6", "#eb6834"
models = ["Camino más corto", "Integral de caminos", "Camino más corto + tipo de vía", "Integral de caminos + tipo de vía"]
labels = ["Shortest path\n(length only)", "Path integral\n(length only)", "Shortest path\n+ road type", "Path integral\n+ road type"]
gain = lambda r, m: (r["B_destinos"][m]["loglik_por_viaje_prueba"] - r["B_destinos"]["Euclídea"]["loglik_por_viaje_prueba"]) * 1000
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.6, 1]}, facecolor=BG)
y = np.arange(len(models))[::-1]; h = 0.36
for off, r, c, lab in [(h / 2 + 0.01, r26, C26, "Jul 2026 → Aug 2026"), (-h / 2 - 0.01, r24, C24, "Jul 2024 → Aug 2026")]:
    v = [gain(r, m) for m in models]
    a.barh(y + off, v, height=h, color=c, label=lab, zorder=2)
    for yy, vv in zip(y + off, v):
        a.text(vv + 0.3, yy, f"{vv:.1f}", va="center", color=INK2, fontsize=9)
a.set_yticks(y); a.set_yticklabels(labels, color=INK)
a.set_xlabel("Log-likelihood improvement per trip versus the straight line (thousandths of a nat)")
a.set_title("Destination choice, test month", loc="left", color=INK, fontsize=11)
a.grid(axis="x", color=GRID, zorder=0); a.set_facecolor(BG)
a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
for s in ("top", "right"): a.spines[s].set_visible(False)
p = r26["placebo_tipo_de_via"]
b.scatter(np.array(p["mejoras_placebo"]) * 1000, np.zeros(len(p["mejoras_placebo"])), s=60, color="#a3a29c", zorder=3, label="Shuffled road types (10)")
b.scatter([p["mejora_real"] * 1000], [0], s=110, color=C26, zorder=4, label="Real road types")
b.annotate(f"{p['mejora_real']*1000:.1f}", (p["mejora_real"] * 1000, 0), xytext=(0, 12), textcoords="offset points", ha="center", color=INK)
b.annotate(f"max. placebo {max(p['mejoras_placebo'])*1000:.1f}", (max(p["mejoras_placebo"]) * 1000, 0), xytext=(0, -20), textcoords="offset points", ha="center", color=INK2, fontsize=9)
b.set_yticks([]); b.set_ylim(-1, 1); b.set_xlim(0, 11); b.set_facecolor(BG)
b.set_xlabel("Path-integral improvement from adding\nroad type (thousandths of a nat per trip)")
b.set_title("Placebo test (Jul → Aug 2026)", loc="left", color=INK, fontsize=11)
b.grid(axis="x", color=GRID, zorder=0); b.legend(frameon=False, loc="upper left")
for s in ("top", "right", "left"): b.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("bluebikes_osm_resultados.png", dpi=160, facecolor=BG)
