"""
fig11_clean.py: Fig 11 with the CLEANED walking choice (PI theta=256, beta from res_uaa_clean.json). Adapted from access_map_h3.py (feynman/access-map-h3).
access_map_h3.py -- walking accessibility in Gran Concepcion on H3 r9: path-integral (PI) logsum vs the "15-minute city"
threshold score (UAA logic).  Illustration of how the two measures differ on the SAME supply; no validation, no claim
that either is better (see ACCESS_MAP_NOTES.md).

Run (from the worktree, one core, light):
    nice -n 15 ../../.venv_hABM/bin/python feynman/gran_concepcion/access_map/access_map_h3.py

Read-only inputs (original checkout / caches): E2 PI impedance (theta=1, walk), UAA walk-network distances,
train split e2_stage1.pkl, fitted PI walking beta from res_eod_uaa.json.  Nothing is refitted except the closed-form
A_d fixed-point of the existing E1/E2 convention (E.fit_dest) used for the sensitivity.
POI category scheme: reused from madrid_h3_urban_benchmark (src/h3uab/osm_data.py classifier), collapsed to 7 daily-needs groups.
"""
import json
import os
import pickle
import subprocess
import sys

import h3
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from scipy.special import logsumexp
from scipy.stats import spearmanr, rankdata

ORIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gran_concepcion")
MATS = os.environ.get("FIG11_MATS", "mats") + "/"   # folder with a_pie_pi_256.0.npy (see recompute_pi256.py)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "v3_clean")
sys.path.insert(0, ORIG)
import run_eod as E          # noqa: E402
E.HERE = ORIG
import run_eod_e2 as M       # noqa: E402

PBF = os.path.expanduser("~/h-abm-data/chile/chile-250101.osm.pbf")
CACHE = os.path.expanduser("~/h-abm-data/chile/access_cache")
DUAA = os.path.expanduser("~/h-abm-data/chile/uaa_cache/D_uaa_walk_m.npy")
TIERS = (400, 800, 1200)
CATS = ["grocery", "food", "retail", "health", "education", "parks_leisure", "transit"]


# ------------------------------------------------------------------ POI category scheme (madrid benchmark, collapsed)
def category(p):
    g = lambda k: (p.get(k) or "").strip().lower()
    am, sh, le, he, to, hw, rw, pt = (g(k) for k in ("amenity", "shop", "leisure", "healthcare", "tourism", "highway", "railway", "public_transport"))
    if hw == "bus_stop" or rw in ("station", "halt") or pt == "platform":
        return "transit"
    if am in ("restaurant", "cafe", "ice_cream", "bar", "pub", "biergarten", "fast_food", "food_court"):
        return "food"       # benchmark D21-D24 (+ fast_food/food_court, common in Chile)
    if am == "pharmacy" or he == "pharmacy" or am in ("hospital", "clinic", "doctors", "dentist") or \
            he in ("hospital", "clinic", "doctor", "doctors", "dentist", "physiotherapist", "psychotherapist", "optometrist", "laboratory", "rehabilitation", "alternative"):
        return "health"     # benchmark D8 + D17
    if am in ("school", "college", "university", "library", "music_school", "language_school", "kindergarten", "childcare"):
        return "education"  # benchmark D5 + D19
    if sh in ("supermarket", "convenience", "greengrocer", "grocery", "butcher", "bakery", "deli", "seafood", "cheese", "farm") or am == "marketplace":
        return "grocery"    # benchmark D15
    if sh:
        return "retail"     # benchmark D3
    if am in ("bank", "post_office", "atm"):
        return "retail"     # services (not in benchmark scheme; daily-needs services)
    if le in ("fitness_centre", "sports_centre", "pitch", "swimming_pool", "fitness_station", "park", "garden", "dog_park", "playground", "nature_reserve") or \
            to in ("museum", "gallery", "attraction", "viewpoint", "picnic_site"):
        return "parks_leisure"   # benchmark D16 + D25
    return None


def load_pois():
    os.makedirs(CACHE, exist_ok=True)
    gj = os.path.join(CACHE, "poi.geojsonseq")
    if not os.path.exists(gj):
        c, f = os.path.join(CACHE, "conc.osm.pbf"), os.path.join(CACHE, "poi.osm.pbf")
        sh = lambda *a: subprocess.run(["nice", "-n", "15", "osmium", *a], check=True)
        sh("extract", "-b", "-73.27,-37.22,-72.73,-36.58", "--strategy=simple", PBF, "-o", c, "--overwrite")
        sh("tags-filter", c, "nwr/amenity", "nwr/shop", "nwr/leisure", "nwr/healthcare", "nwr/tourism", "n/highway=bus_stop",
           "nwr/railway=station", "nwr/railway=halt", "nwr/public_transport=platform", "-o", f, "--overwrite")
        sh("export", f, "-f", "geojsonseq", "-o", gj, "--overwrite")
    from shapely.geometry import shape
    rows = []
    for line in open(gj):
        line = line.strip().lstrip("\x1e")
        if not line:
            continue
        ft = json.loads(line)
        cat = category(ft.get("properties", {}))
        if cat is None:
            continue
        pt = shape(ft["geometry"]).representative_point() if ft["geometry"]["type"] != "Point" else shape(ft["geometry"])
        rows.append((cat, pt.y, pt.x))
    return pd.DataFrame(rows, columns=["cat", "lat", "lng"])


def pct(x):
    return (rankdata(x) - 0.5) / len(x)       # percentile rank in (0,1), ties averaged


def main():
    v, cells, _ = M.prep(); nc = len(cells); cid = {c: i for i, c in enumerate(cells)}
    poi = load_pois(); poi["cell"] = [h3.latlng_to_cell(a, b, 9) for a, b in zip(poi.lat, poi.lng)]
    poi = poi[poi.cell.isin(cid)]; print("POIs in cells", len(poi))
    S = np.zeros((nc, len(CATS)))
    for k, c in enumerate(CATS):
        np.add.at(S[:, k], poi[poi.cat == c].cell.map(cid).values, 1)
    D = np.load(DUAA).astype(float); D = np.where(np.isfinite(D), D, 1e6)
    def prep_cost(C):
        C = np.where(np.isfinite(C), C, 1e3); off = C + np.diag(np.full(nc, np.inf)); C[np.diag_indices(nc)] = 0.5 * off.min(1); return C
    C = prep_cost(np.load(MATS + "a_pie_pi_256.0.npy").astype(float))
    Csp = prep_cost(np.load(os.path.join(ORIG, "data", "e2_a_pie_sp_None.npy")).astype(float))
    res = json.load(open(os.path.join(HERE, "..", "barrido", "res_uaa_clean.json")))["models"]
    beta = res["PI256"]["beta"][0]; beta_sp = res["SP"]["beta"][0]; print("beta PI256", beta, "beta SP", beta_sp)
    tier = np.zeros((nc, len(CATS))); within = np.zeros((nc, len(CATS)))
    for k in range(len(CATS)):
        dm = D[:, S[:, k] > 0].min(1)
        tier[:, k] = 3 * (dm <= 400) + 2 * ((dm > 400) & (dm <= 800)) + 1 * ((dm > 800) & (dm <= 1200)); within[:, k] = dm <= 1200
    score = tier.mean(1) / 3.0; share = within.mean(1)
    def lsum(W, pres=False):
        return np.column_stack([logsumexp(W[:, S[:, k] > 0], b=None if pres else S[:, k][S[:, k] > 0][None, :], axis=1) for k in range(len(CATS))]).mean(1)
    ls = lsum(-beta * C); ls_pres = lsum(-beta * C, True); ls_sp = lsum(-beta_sp * Csp)
    rho = lambda a, b: float(spearmanr(a, b)[0])
    p_ls, p_sc = pct(ls), pct(score); diff = p_ls - p_sc
    # shortest-path distance to nearest POI (mean over categories): plain SP distance, no logsum
    dnear = np.column_stack([Csp[:, S[:, k] > 0].min(1) for k in range(len(CATS))]).mean(1)
    out = {"cells": nc, "pois_in_cells": int(len(poi)), "poi_counts": {c: int(S[:, k].sum()) for k, c in enumerate(CATS)}, "beta_PI256": beta, "beta_SP": beta_sp,
           "rho_PI256_vs_15min": rho(ls, score), "rho_PI256_vs_share": rho(ls, share),
           "frac_abs_diff_gt_0.25": float((np.abs(diff) > .25).mean()), "frac_PI_higher_gt_0.25": float((diff > .25).mean()), "frac_15min_higher_gt_0.25": float((diff < -.25).mean()),
           "rho_presence_PI256_vs_15min": rho(ls_pres, score), "rho_presence_PI256_vs_PI256": rho(ls_pres, ls),
           "rho_PI256_vs_SPlogsum": rho(ls, ls_sp), "rho_PI256_vs_neg_mean_SP_nearest_distance": rho(ls, -dnear), "rho_SPlogsum_vs_15min": rho(ls_sp, score),
           "rho_PI256_vs_SPdistance_neg_total_mean": None}
    # plain SP distance (cell-to-all-cells mean cost to nearest, above) and SP-cost logsum are reported; also PI256 impedance vs SP matrix
    iu = np.triu_indices(nc, 1); sub = np.random.default_rng(0).choice(len(iu[0]), 200000, replace=False)
    out["rho_PI256_cost_vs_SP_cost_pairs"] = rho(C[iu][sub], Csp[iu][sub]); del out["rho_PI256_vs_SPdistance_neg_total_mean"]
    json.dump(out, open(os.path.join(OUT, "fig11_clean_results.json"), "w"), indent=1)
    for k, x in out.items(): print(k, x)
    lat, lng = np.array([h3.cell_to_latlng(c) for c in cells]).T
    polys = [[(lng_, lat_) for lat_, lng_ in h3.cell_to_boundary(c)] for c in cells]
    pad = lambda lo, hi: (lo - 0.03 * (hi - lo), hi + 0.03 * (hi - lo))
    XL, YL = pad(*np.percentile(lng, [1, 99])), pad(*np.percentile(lat, [1, 99]))   # urban-area crop: 1st-99th percentile of cell coordinates
    clipped = int(((lng < XL[0]) | (lng > XL[1]) | (lat < YL[0]) | (lat > YL[1])).sum())
    print("cells outside the map crop:", clipped)
    asp = 1 / np.cos(np.radians(-36.85)); r = (XL[1] - XL[0]) / ((YL[1] - YL[0]) * asp)     # width/height of the cropped, equal-aspect map
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8})
    fig = plt.figure(figsize=(6.8, 7.3))
    gs = fig.add_gridspec(3, 12, height_ratios=[1.35, 0.045, 1.25], hspace=0.40, wspace=0.3, left=0.03, right=0.985, top=0.95, bottom=0.07)
    axs = [fig.add_subplot(gs[0, 0:4]), fig.add_subplot(gs[0, 4:8]), fig.add_subplot(gs[0, 8:12])]
    def hexmap(a, vals, cmap, vmin, vmax, title):
        pc = PolyCollection(polys, array=vals, cmap=cmap, edgecolors="none"); pc.set_clim(vmin, vmax)
        a.add_collection(pc); a.set_xlim(*XL); a.set_ylim(*YL); a.set_aspect(asp)
        a.set_title(title, fontsize=9); a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
        return pc
    pa = hexmap(axs[0], p_ls, "viridis", 0, 1, "(a) PI logsum\n(cleaned walks, \u03b8 = 256)")
    hexmap(axs[1], p_sc, "viridis", 0, 1, "(b) 15-minute score\n(tiers 400/800/1200 m)")
    pc = hexmap(axs[2], diff, "RdBu_r", -0.6, 0.6, "(c) rank difference (a) \u2212 (b)\nred = PI ranks higher")
    cb1 = fig.colorbar(pa, cax=fig.add_subplot(gs[1, 0:7]), orientation="horizontal", ticks=[0, 0.25, 0.5, 0.75, 1]); cb1.set_label("percentile rank, panels (a) and (b)", fontsize=8.5); cb1.ax.tick_params(labelsize=8)
    cb2 = fig.colorbar(pc, cax=fig.add_subplot(gs[1, 8:12]), orientation="horizontal", ticks=[-0.6, -0.3, 0, 0.3, 0.6]); cb2.set_label("difference in percentile rank", fontsize=8.5); cb2.ax.tick_params(labelsize=8)
    a = fig.add_subplot(gs[2, 3:9])
    a.hexbin(p_sc, p_ls, gridsize=16, cmap="Blues", mincnt=1, bins="log", linewidths=0.2, edgecolors="white")
    a.plot([0, 1], [0, 1], color="#c0392b", lw=1, ls="--")
    a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_box_aspect(1)
    a.set_xlabel("15-minute score, percentile rank", fontsize=9); a.set_ylabel("PI logsum, percentile rank", fontsize=9)
    a.text(0.03, 0.97, f"Spearman \u03c1 = {out['rho_PI256_vs_15min']:.2f}\nn = {nc} cells\n|diff| > 0.25: {100*out['frac_abs_diff_gt_0.25']:.0f}% of cells", transform=a.transAxes, va="top", fontsize=8.5,
           bbox=dict(boxstyle="round", fc="white", ec="#bbbbbb"))
    a.set_title("(d) rank agreement (darker = more cells, log)", fontsize=9)
    fig.savefig(os.path.join(OUT, "Fig11_access_map_clean.png"), dpi=300)

if __name__ == "__main__":
    main()
