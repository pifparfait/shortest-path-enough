"""figuras.py — Figuras de comunicación sobre el mapa real del Gran Concepción (E1, E2, flujos)."""
import json
import os

import h3
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyogrio
import scipy.sparse as sp
from matplotlib.collections import LineCollection, PolyCollection
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

import run_eod as E

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figuras"); os.makedirs(OUT, exist_ok=True)
SHP = os.path.expanduser(os.environ.get("EOD_ROOT", "~/eod_data") + "/data/osm/raw/chile-250101-free-shp/gis_osm_roads_free_1.shp")
BG, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#d9d8d4"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": BG, "axes.facecolor": BG})
VIEW = (-73.17, -72.98, -36.88, -36.76)   # lng0, lng1, lat0, lat1
PUENTE = {417042295, 566741892}


def segs(G, mask=None):
    m = np.ones(len(G.r), bool) if mask is None else mask
    return np.stack([np.c_[G.lng[G.r[m]], G.lat[G.r[m]]], np.c_[G.lng[G.c[m]], G.lat[G.c[m]]]], 1)


def base(ax, G, lw=0.25):
    ax.add_collection(LineCollection(segs(G), colors=GRID, linewidths=lw, zorder=1))
    ax.set_xlim(VIEW[0], VIEW[1]); ax.set_ylim(VIEW[2], VIEW[3])
    ax.set_aspect(1 / np.cos(np.radians(-36.82))); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def etiquetas(ax):
    for name, lng, lat in [("Concepción", -73.05, -36.825), ("Talcahuano", -73.115, -36.775), ("Hualpén", -73.10, -36.795),
                           ("San Pedro\nde la Paz", -73.105, -36.855), ("Chiguayante", -73.02, -36.87), ("Biobío River", -73.075, -36.838)]:
        ax.text(lng, lat, name, fontsize=8.5, color=INK2, ha="center", style="italic" if "River" in name else "normal", zorder=6,
                bbox=dict(facecolor=BG, edgecolor="none", alpha=0.7, pad=1))


def fig_red(df):
    G = E.construir(df, "auto")
    fig, ax = plt.subplots(figsize=(8.5, 7))
    base(ax, G, 0.3)
    for k, col, lw, lab in [("arterial", BLUE, 0.9, "Avenues"), ("autopista", ORANGE, 1.4, "Motorways and highways")]:
        ax.add_collection(LineCollection(segs(G, G.kind == k), colors=col, linewidths=lw, zorder=2, label=lab))
    ax.add_collection(LineCollection(segs(G, G.bridge), colors=AQUA, linewidths=3.0, zorder=3, label="Bridges"))
    pi = df[df.osm_id.astype(int).isin(PUENTE)]
    for g in pi.geometry:
        x, y = g.xy; ax.plot(x, y, color=INK, lw=3.2, zorder=4)
    ax.plot([], [], color=INK, lw=3.2, label="Puente Industrial (bridge)")
    etiquetas(ax)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.set_title("The real network: the Biobío can only be crossed at its bridges", loc="left", fontsize=13, color=INK, fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "1_red_concepcion.png"), dpi=170); plt.close(fig)


def flujo_od(G, cost, theta, o, d):
    n = G.n; deg = np.bincount(G.r, minlength=n)
    w = np.exp(-np.log(deg[G.r]) - theta * cost)
    W = sp.csr_matrix((w, (G.r, G.c)), shape=(n, n))
    A = (sp.identity(n, format="csc") - W).tocsc()
    zc = splu(A).solve(np.eye(n, 1, -d).ravel() if False else _e(n, d))
    zr = splu(A.T.tocsc()).solve(_e(n, o))
    f = zr[G.r] * w * zc[G.c] / zc[o]
    M = sp.csr_matrix((cost, (G.r, G.c)), shape=(n, n))
    _, P = dijkstra(M, indices=o, return_predecessors=True)
    path = [d]
    while path[-1] != o:
        path.append(int(P[path[-1]]))
    return f, path[::-1]


def _e(n, i):
    v = np.zeros(n); v[i] = 1.0; return v


def fig_flujos(df):
    paneles = [("a pie", 64.0, (-36.8265, -73.0505), (-36.8275, -73.0360), "On foot (θ = 64): spreads over several parallel streets"),
               ("auto", 16.0, (-36.7900, -73.0950), (-36.8480, -73.1050), "Car (θ = 16): Hualpén → San Pedro de la Paz")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.2), gridspec_kw={"width_ratios": [1.9, 1]})
    for ax, (modo, th, a, b, tit) in zip(axes, paneles):
        G = E.construir(df, modo); t = cKDTree(np.c_[G.lat, G.lng])
        o, d = int(t.query(a)[1]), int(t.query(b)[1])
        f, path = flujo_od(G, G.L, th, o, d)
        # encuadre: origen, destino, camino más corto y calles con flujo apreciable
        vis = np.r_[path, G.r[f > 0.05], G.c[f > 0.05]]
        lat = G.lat[vis]; lng = G.lng[vis]
        pad = 0.006 if modo == "auto" else 0.004
        ax.add_collection(LineCollection(segs(G), colors=GRID, linewidths=0.4, zorder=1))
        m = f > 0.02
        order = np.argsort(f[m])
        S = segs(G, m)[order]; v = np.clip(f[m][order], 0, 1)
        ax.add_collection(LineCollection(S, colors=plt.cm.Blues(0.3 + 0.7 * v), linewidths=0.8 + 3.5 * v, zorder=2))
        ax.plot(G.lng[path], G.lat[path], color=INK, lw=1.4, ls="--", zorder=3, label="Shortest path")
        ax.plot([], [], color=plt.cm.Blues(0.85), lw=3, label="Path integral: expected passages per street")
        for p, lab in ((o, "Origin"), (d, "Destination")):
            ax.scatter(G.lng[p], G.lat[p], s=70, color=BG, edgecolor=INK, lw=1.6, zorder=5)
            ax.annotate(lab, (G.lng[p], G.lat[p]), xytext=(6, 6), textcoords="offset points", fontsize=9, color=INK)
        ax.set_xlim(lng.min() - pad, lng.max() + pad); ax.set_ylim(lat.min() - pad, lat.max() + pad)
        ax.set_aspect(1 / np.cos(np.radians(-36.82))); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(tit, loc="left", fontsize=11, color=INK)
        ax.legend(loc="lower left", frameon=False, fontsize=8.5)
    fig.suptitle("Same model, real streets: the propagator spreads each trip over all reasonable routes",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "2_flujos_reales.png"), dpi=170); plt.close(fig)


def fig_resultados():
    rows = []
    for m, lab in (("a_pie", "On foot"), ("auto", "Car"), ("bici", "Bike")):
        r = json.load(open(os.path.join(HERE, f"res_eod_{m}.json")))["bootstrap"]
        q = json.load(open(os.path.join(HERE, f"res_eod_rival_{m}.json")))["bootstrap"]
        rows += [(lab, "Real streets vs straight line", r["Camino más corto − Euclídea"]),
                 (lab, "Path integral vs shortest path", r["Integral de caminos − Camino más corto"]),
                 (lab, "Path integral vs shortest path + per-intersection cost", {"mejora_LL_por_viaje": q["Integral de caminos − Camino más corto + coste por cruce"]["mejora"], "IC95": q["Integral de caminos − Camino más corto + coste por cruce"]["IC95"]})]
    comps = ["Real streets vs straight line", "Path integral vs shortest path", "Path integral vs shortest path + per-intersection cost"]
    cols = [INK2, BLUE, ORANGE]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    modos = ["On foot", "Car", "Bike"]
    for i, mo in enumerate(modos):
        for k, (c, col) in enumerate(zip(comps, cols)):
            r = [x for x in rows if x[0] == mo and x[1] == c][0][2]
            y = i * 4 + k
            ax.plot(r["IC95"], [y, y], color=col, lw=2, solid_capstyle="round")
            ax.scatter(r["mejora_LL_por_viaje"], y, s=60, color=col, edgecolor=BG, lw=1.5, zorder=3, label=c if i == 0 else None)
            ax.text(r["IC95"][1] + 0.004, y, f"{r['mejora_LL_por_viaje']:+.3f}", va="center", fontsize=8.5, color=INK2)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks([i * 4 + 1 for i in range(3)]); ax.set_yticklabels(modos, fontsize=11, color=INK)
    ax.invert_yaxis(); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("Log-likelihood improvement per trip in unseen households (95 % CI)")
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    ax.set_title("2015 OD survey, Gran Concepción: the path integral predicts better where people go",
                 loc="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "3_resultados_destinos.png"), dpi=170); plt.close(fig)


def fig_puente(df):
    t = pd.read_csv(os.path.join(HERE, "e2_prediccion_por_celda.csv"))
    ch = 100 * (t["Integral de caminos después"] / t["Integral de caminos antes"] - 1)
    G = E.construir(df, "auto")
    fig, ax = plt.subplots(figsize=(8.5, 7))
    base(ax, G, 0.25)
    polys = [[(lng, lat) for lat, lng in h3.cell_to_boundary(c)] for c in t.celda]
    lim = 6
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("div", [ORANGE, "#e9e8e4", BLUE])
    pc = PolyCollection(polys, array=np.clip(ch.values, -lim, lim), cmap=cmap, clim=(-lim, lim), edgecolors=BG, linewidths=0.4, alpha=0.9, zorder=2)
    ax.add_collection(pc)
    for g in df[df.osm_id.astype(int).isin(PUENTE)].geometry:
        x, y = g.xy; ax.plot(x, y, color=INK, lw=3.2, zorder=4)
    ax.annotate("Puente Industrial (bridge)", (-73.092, -36.824), xytext=(-73.165, -36.835), fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.8), zorder=6)
    etiquetas(ax)
    cb = fig.colorbar(pc, ax=ax, shrink=0.6, pad=0.01); cb.set_label("Change in car arrivals (%)", color=INK2); cb.outline.set_visible(False)
    ax.set_title("Registered prediction: San Pedro and Hualpén gain destinations when the bridge opens",
                 loc="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "4_puente_industrial.png"), dpi=170); plt.close(fig)


if __name__ == "__main__":
    df = pyogrio.read_dataframe(SHP, bbox=E.BBOX, columns=["osm_id", "fclass", "oneway", "bridge"])
    fig_red(df); fig_resultados(); fig_puente(df); fig_flujos(df)
    print("figuras en", OUT)
