"""
run_eod_e1bis.py — E1 bis (E2_PROTOCOLO.md): run_eod_robust.py with ONE access node per cell (k = 1).
Original docstring: E1 rival re-run after the review (M1, M2): Gran Concepción EOD 2015, one mode.

Changes with respect to run_eod_rival.py:
  - the path integral uses the stable F (rsp_stable.py, no clamp at 1e-300), with θ up to 256;
  - the crossing penalty of the shortest-path rival is FREE (λ·log deg, λ on its own grid) instead of 1/θ,
    plus a second rival with a constant cost per intersection (μ km);
  - share of cell pairs / test trips the old clamp cut, per θ.
Same partition (seed 2015), same destination model and bootstrap as run_eod_rival.py.

    python run_eod_robust.py "a pie" <roads shapefile>
"""
import json
import multiprocessing as mp
import os
import pickle
import sys
import tempfile
import time

import numpy as np

import run_eod as E
from run_osm import dist_sp
from rsp_stable import log_zh_stable

THETAS = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0)
LAMBDAS = tuple(round(1.0 / t, 6) for t in (256.0, 128.0, 64.0, 32.0, 16.0, 8.0, 4.0, 2.0, 1.0))
MUS = (0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28)
CTX = {}


def _init(path):
    CTX.update(pickle.load(open(path, "rb")))


def task(spec):
    kind, p = spec
    G, nodes, Ttr, Tte = CTX["G"], CTX["nodes"], CTX["Ttr"], CTX["Tte"]
    extra = {}
    if kind == "pi":
        a, unf, _ = log_zh_stable(G.r, G.c, G.L, G.n, nodes, p, return_stats=True)
        C = -a / p
        extra = {"pairs_clamped_old": float(unf.mean()), "trips_clamped_old": float((unf * Tte).sum() / Tte.sum())}
    elif kind == "sp":
        C = dist_sp(G.net(), nodes, G.n)
    elif kind == "sp_logdeg":
        deg = np.bincount(G.r, minlength=G.n)
        C = dist_sp((G.r, G.c, G.L + p * np.log(deg[G.r])), nodes, G.n)
    else:  # sp_step
        C = dist_sp((G.r, G.c, G.L + p), nodes, G.n)
    ll_tr, _, b, A, Cc = E.best({None: C}, Ttr)
    lo = E.ll_per_origin(E.probs(Cc, A, b), Tte)
    return spec, {"ll_fit": float(ll_tr), "beta": float(b), "lo": lo, "ll_test": float(lo.sum() / Tte.sum()), **extra}


def main(modo, shp, procs=9):
    t0 = time.time()
    v, cells, _ = E.preparar(modo)
    import h3
    from dataclasses import replace
    from scipy.spatial import cKDTree
    cid = {c: k for k, c in enumerate(cells)}; nc = len(cells)
    lat, lng = np.array([h3.cell_to_latlng(c) for c in cells]).T
    G = E.construir(E.leer_vias(shp, E.BBOX), modo)
    S = E.km(lat, lng); d, j = cKDTree(G.xy).query(S, k=1); d, j = d[:, None], j[:, None]
    R, C, L = [], [], []
    for s in range(nc):
        for q in range(1):
            if q == 0 or d[s, q] <= 0.15:
                u, w, l = G.n + s, int(j[s, q]), max(float(d[s, q]), 1e-3)
                R += [u, w]; C += [w, u]; L += [l, l]
    G = replace(G, lat=np.r_[G.lat, lat], lng=np.r_[G.lng, lng], xy=np.r_[G.xy, S], r=np.r_[G.r, R],
                c=np.r_[G.c, C], L=np.r_[G.L, L], kind=np.r_[G.kind, ["conector"] * len(R)],
                bridge=np.r_[G.bridge, [False] * len(R)])
    nodes = G.n - nc + np.arange(nc)

    def counts(df):
        T = np.zeros((nc, nc)); np.add.at(T, (df.oc.map(cid).values, df.dc.map(cid).values), 1); return T
    Ttr, Tte = counts(v[v.ajuste]), counts(v[~v.ajuste])
    CTX.update(G=G, nodes=nodes, Ttr=Ttr, Tte=Tte)
    # Workers are SPAWNED, not forked: forking a process that already loaded pyproj/GDAL crashes on macOS.
    ctxfile = tempfile.NamedTemporaryFile(suffix=".pkl", delete=False).name
    pickle.dump(dict(G=G, nodes=nodes, Ttr=Ttr, Tte=Tte), open(ctxfile, "wb"))
    specs = [("pi", th) for th in THETAS[::-1]] + [("sp", None)] + \
            [("sp_logdeg", lam) for lam in LAMBDAS] + [("sp_step", mu) for mu in MUS]
    print(f"[{modo}] {nc} cells, network {G.n} nodes, {len(specs)} tasks ({time.time()-t0:.0f} s)", flush=True)
    res = {}
    with mp.get_context("spawn").Pool(procs, initializer=_init, initargs=(ctxfile,)) as pool:
        for s, r in pool.imap_unordered(task, specs):
            res[s] = r
            print(f"[{modo}] done {s} fit={r['ll_fit']:.4f} ({time.time()-t0:.0f} s)", flush=True)

    def best(kind):
        return max(((s, r) for s, r in res.items() if s[0] == kind), key=lambda t: t[1]["ll_fit"])
    models = {"SP": best("sp"), "SP + log-degree penalty (free)": best("sp_logdeg"),
              "SP + per-intersection cost (free)": best("sp_step"), "PI (stable F)": best("pi")}
    rng = np.random.default_rng(0); w = Tte.sum(1); idx = [rng.integers(0, nc, nc) for _ in range(1000)]
    boot = {}
    for a, c in [("PI (stable F)", "SP"), ("PI (stable F)", "SP + log-degree penalty (free)"),
                 ("PI (stable F)", "SP + per-intersection cost (free)"), ("SP + log-degree penalty (free)", "SP")]:
        dd = models[a][1]["lo"] - models[c][1]["lo"]
        boot[f"{a} - {c}"] = {"gain": float(dd.sum() / w.sum()),
                              "CI95": [float(x) for x in np.percentile([dd[i].sum() / w[i].sum() for i in idx], [2.5, 97.5])]}
    out = {"mode": modo, "cells": nc, "nodes": int(G.n),
           "models": {k: {"param": s[1], **{kk: vv for kk, vv in r.items() if kk != "lo"}} for k, (s, r) in models.items()},
           "bootstrap": boot,
           "pi_profile": {th: {kk: vv for kk, vv in res[("pi", th)].items() if kk != "lo"} for th in THETAS},
           "logdeg_profile": {lam: res[("sp_logdeg", lam)]["ll_fit"] for lam in LAMBDAS},
           "step_profile": {mu: res[("sp_step", mu)]["ll_fit"] for mu in MUS},
           "seconds": round(time.time() - t0)}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    json.dump(out, open(os.path.join(E.HERE, f"res_eod_e1bis_{modo.replace(' ', '_')}.json"), "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
