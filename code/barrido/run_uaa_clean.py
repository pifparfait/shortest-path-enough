"""
run_uaa_clean.py (adapted from run_eod_uaa.py of the uaa-rival worktree; UNCHANGED model code) : same Section-5.7 design on CLEANED walks - walking trips with implied speed >7 or <1 km/h (walking-graph SP km / reported minutes) dropped from fit AND test.
argv[1]: fd; argv[2]: optional dir with a_pie_pi_256.0.npy and a_pie_sp_logdeg_0.003906.npy to also use the cleaned-refit PI/SPpen choices.
original docstring:
run_eod_uaa.py — UAA rival vs path integral, walking (see UAA_PROTOCOL.md, fixed before any comparison).

Reuses run_eod_e2.py (prep: trips, r9 cells, household split; fixed_point), run_eod.py (E.best grid fit) and the stored E2
impedance matrices (read only, original checkout).  New: network distances on the UAA walk street network and the
step / linear / continuous models of the protocol.

    .venv_hABM/bin/python run_eod_uaa.py            (from feynman/gran_concepcion of the worktree)
"""
import json
import os
import pickle
import sys
import time

import h3
import numpy as np
import pandas as pd
import pyproj
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.special import logsumexp

ORIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gran_concepcion")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [ORIG, os.path.join(ORIG, "..", "codigo", "bluebikes")]
os.environ.setdefault("E2_TMP", __import__("tempfile").mkdtemp(prefix="uaaclean_"))
MATS = sys.argv[2] if len(sys.argv) > 2 else None
import run_eod as E          # noqa: E402
E.HERE = ORIG                # data/ and e2_stage1.pkl are not versioned: read from the original checkout
import run_eod_e2 as M       # noqa: E402

CACHE = os.path.expanduser("~/h-abm-data/chile/uaa_cache")
DFILE = os.path.join(CACHE, "D_uaa_walk_m.npy")
UAA_CUTS = (400, 800, 1200)                       # UAA
EXT_CUTS = (400, 800, 1200, 2000, 3000, 5000)     # R1x: cuts beyond 1200 are not UAA's
BANDS_KM = (0, 1, 2, 3, 5, np.inf)
EN = "a pie"


# ------------------------------------------------------------------ UAA network distances
def uaa_distances(cells, t0):
    """Network distance in metres between all cell centres on the UAA walk network (cells attached as in E2)."""
    if os.path.exists(DFILE):
        return np.load(DFILE), json.load(open(DFILE + ".json"))
    nodes = pd.read_parquet(os.path.join(CACHE, "walk", "nodes.parquet"), columns=["node_id", "x", "y"])
    edges = pd.read_parquet(os.path.join(CACHE, "walk", "edges.parquet"), columns=["u", "v", "length_m"])
    ids = nodes.node_id.values; order = np.argsort(ids); ids_s = ids[order]
    pos = lambda a: order[np.searchsorted(ids_s, a)]
    ok = np.isin(edges.u.values, ids) & np.isin(edges.v.values, ids)
    r, c, w = pos(edges.u.values[ok]), pos(edges.v.values[ok]), edges.length_m.values[ok]
    n0 = len(nodes); xy = nodes[["x", "y"]].values
    nc = len(cells)
    lat, lng = np.array([h3.cell_to_latlng(x) for x in cells]).T
    cx, cy = pyproj.Transformer.from_crs(4326, 32718, always_xy=True).transform(lng, lat)
    S = np.column_stack([cx, cy])
    d, j = cKDTree(xy).query(S, k=4)
    Rr, Cc, L = [], [], []
    for s in range(nc):
        for q in range(4):
            if q == 0 or d[s, q] <= 150.0:
                Rr += [n0 + s]; Cc += [int(j[s, q])]; L += [max(float(d[s, q]), 1.0)]
    r = np.r_[r, Rr]; c = np.r_[c, Cc]; w = np.r_[w, L]
    df = pd.DataFrame({"a": np.minimum(r, c), "b": np.maximum(r, c), "w": w}).groupby(["a", "b"], as_index=False).w.min()
    N = n0 + nc
    G = sp.csr_matrix((df.w.values, (df.a.values, df.b.values)), shape=(N, N))
    cell_nodes = n0 + np.arange(nc)
    D = np.empty((nc, nc), dtype=np.float32)
    for i in range(0, nc, 40):
        part = dijkstra(G, directed=False, indices=cell_nodes[i:i + 40])
        D[i:i + 40] = part[:, cell_nodes]
        if (i // 40) % 5 == 0:
            print(f"  dijkstra {i}/{nc} ({time.time()-t0:.0f} s)", flush=True)
    info = {"uaa_nodes": int(n0), "uaa_undirected_edges": int(len(df) - len(Rr)), "uaa_km_undirected": float(w[: len(w) - len(Rr)].sum() / 2000),
            "cells": int(nc), "cells_nearest_node_gt150m": int((d[:, 0] > 150).sum()), "cells_nearest_node_gt500m": int((d[:, 0] > 500).sum()),
            "median_snap_m": float(np.median(d[:, 0])),
            "unreachable_pairs": int((~np.isfinite(D)).sum() - (np.isinf(np.diag(D)).sum())), "n_pairs": int(nc * (nc - 1))}
    np.save(DFILE, D); json.dump(info, open(DFILE + ".json", "w"), indent=1)
    return D, info


# ------------------------------------------------------------------ logit with A_d, features F_k, V = -sum beta_k F_k
def fit(Fs, Ttr, bounds=None, label=""):
    """ML for beta (L-BFGS-B, analytic gradient) alternating with the A_d fixed point (as fit_nested)."""
    nc = Ttr.shape[0]; K = len(Fs); ntr = Ttr.sum()
    Dj = Ttr.sum(0) + E.ALPHA; Oi = Ttr.sum(1)
    bnds = bounds or [(0.0, 20.0)] * K
    beta = np.array([0.5] * K); A = None; prev = -np.inf
    eye = np.eye(nc, dtype=bool)

    def V_of(b):
        V = -sum(bk * F for bk, F in zip(b, Fs)); V[eye] = -np.inf; return V

    def f(b, logA):
        V = V_of(b); L = logA[None, :] + V
        lse = logsumexp(L, axis=1); P = np.exp(L - lse[:, None])
        ll = (Ttr * np.where(Ttr > 0, L - lse[:, None], 0.0)).sum()
        dll = np.array([-(Ttr * F).sum() + (Oi[:, None] * P * F).sum() for F in Fs])   # d ll / d beta_k
        return -ll / ntr, -dll / ntr

    for it in range(500):
        A = M.fixed_point(-sum(bk * F for bk, F in zip(beta, Fs)), Oi, Dj, A, 300)
        logA = np.log(A)
        r = minimize(lambda b: f(b, logA), beta, jac=True, method="L-BFGS-B", bounds=bnds)
        beta = r.x
        A = M.fixed_point(-sum(bk * F for bk, F in zip(beta, Fs)), Oi, Dj, A, 300)
        ll = float(-f(beta, np.log(A))[0])
        if abs(ll - prev) < 1e-8:
            break
        prev = ll
    print(f"  [{label}] {'NOT CONVERGED ' if it == 499 else ''}beta={np.round(beta, 4).tolist()} ll_fit/trip={ll:.5f} ({it+1} outer)", flush=True)
    return beta, A, ll


def fit_fd(Fs, Ttr, label=""):
    """Primary convention (same A_d as E1/E2): A_d = E.fit_dest (200 multiplicative updates from arrivals + 0.5, no rescaling),
    beta by maximum likelihood on the profile log-likelihood (continuous; scalar search for one parameter, L-BFGS-B otherwise)."""
    from scipy.optimize import minimize_scalar
    ntr = Ttr.sum(); K = len(Fs)

    def prof(b):
        Cm = sum(bk * F for bk, F in zip(b, Fs)); A = E.fit_dest(Cm, Ttr, 1.0)
        return -(E.ll_per_origin(E.probs(Cm, A, 1.0), Ttr).sum() / ntr), A
    if K == 1:
        r = minimize_scalar(lambda lb: prof([np.exp(lb)])[0], bounds=(np.log(1e-3), np.log(50)), method="bounded", options={"xatol": 1e-4})
        beta = np.array([np.exp(r.x)])
    else:
        x0 = 0.6 * np.arange(1, K + 1) ** 0.8
        r = minimize(lambda b: prof(b)[0], x0, method="L-BFGS-B", bounds=[(0.0, 30.0)] * K, options={"eps": 1e-3, "maxfun": 4000})
        beta = r.x
    nll, A = prof(beta)
    print(f"  [{label}] beta={np.round(beta, 4).tolist()} ll_fit/trip={-nll:.5f} ({'ok' if r.success else 'NOT CONVERGED: ' + str(r.message)})", flush=True)
    return beta, A, float(-nll)


def logP(Fs, beta, A):
    V = -sum(bk * F for bk, F in zip(beta, Fs)); np.fill_diagonal(V, -np.inf)
    L = np.log(A)[None, :] + V
    return L - logsumexp(L, axis=1)[:, None]


def per_origin(lp, T):
    return (T * np.where(T > 0, lp, 0.0)).sum(1)


def bands_idx(Dm, cuts):
    return np.searchsorted(np.asarray(cuts, float), Dm, side="left")   # 0: <=cut1 ... len(cuts): > last cut


def onehots(idx, nb):
    return [(idx == t).astype(float) for t in range(1, nb)]


def ld_abs(p):
    x = np.load(p).astype(float); return np.where(np.isfinite(x), x, 1e3)


def main(mode="fd"):
    t0 = time.time()
    fitter = fit_fd if mode == "fd" else fit
    v, cells, n_all = M.prep(); nc = len(cells)
    cid = {c: k for k, c in enumerate(cells)}
    Csp = np.load(os.path.join(ORIG, "data", "e2_a_pie_sp_None.npy")).astype(float); wk = (v.modo == "a pie"); oo = v.oc.map(cid).values; dd_ = v.dc.map(cid).values
    spd = np.where(wk, Csp[oo, dd_] / (v.minutos.values / 60), np.nan); bad = wk & ((spd > 7) | (spd < 1)); v2 = v[~bad]
    Ttr = M.counts(v2[(v2.modo == EN) & v2.ajuste], cid, nc); Tte = M.counts(v2[(v2.modo == EN) & ~v2.ajuste], cid, nc)
    print("dropped implausible walking trips: fit", int((bad & v.ajuste).sum()), "test", int((bad & ~v.ajuste).sum()), flush=True)
    print(f"{nc} cells; walk fit {int(Ttr.sum())} test {int(Tte.sum())}", flush=True)
    Dm, info = uaa_distances(cells, t0)
    Dm = np.where(np.isfinite(Dm), Dm, 1e6).astype(float)
    print("UAA network:", info, flush=True)

    ld = lambda f: np.where(np.isfinite(x := np.load(os.path.join(ORIG, "data", f)).astype(float)), x, 1e3)
    C = {"SP": ld("e2_a_pie_sp_None.npy"), "SPpen": ld("e2am1_a_pie_sp_logdeg_2.0.npy"), "PI": ld("e2_a_pie_pi_1.0.npy")}
    C["SP_UAA"] = Dm / 1000.0
    if MATS:
        C["PI256"] = ld_abs(os.path.join(MATS, "a_pie_pi_256.0.npy")); C["SPpen256"] = ld_abs(os.path.join(MATS, "a_pie_sp_logdeg_0.003906.npy"))
    I4, I7 = bands_idx(Dm, UAA_CUTS), bands_idx(Dm, EXT_CUTS)
    feats = {"R1": onehots(I4, 4), "R1x": onehots(I7, 7), "R1b": [I4.astype(float)],
             "R1x_E2net": onehots(bands_idx(C["SP"] * 1000.0, EXT_CUTS), 7)}   # Amendment 1: same bands on the E2 shapefile network
    for k in ("SP", "SPpen", "PI", "SP_UAA") + (("PI256", "SPpen256") if MATS else ()):
        feats[k] = [C[k]]
    models, LP, PO = {}, {}, {}
    ntest = Tte.sum()
    for k, Fs in feats.items():
        beta, A, llfit = fitter(Fs, Ttr, label=k)
        LP[k] = logP(Fs, beta, A); PO[k] = per_origin(LP[k], Tte)
        models[k] = {"beta": beta.tolist(), "ll_fit": llfit, "ll_test": float(PO[k].sum() / ntest), "n_params": len(beta)}
        print(f"[{k}] test ll/trip {models[k]['ll_test']:.4f} ({time.time()-t0:.0f} s)", flush=True)
    grid = {}
    for k in ("SP", "SPpen", "PI"):      # check against the E1/E2 grid fit
        ll, _, b, A, Cc = E.best({None: C[k]}, Ttr)
        P = E.probs(Cc, A, b); grid[k] = {"beta": float(b), "ll_test": float((Tte * np.log(np.maximum(P, 1e-300))).sum() / ntest)}
    # distance bands (E2 shortest-path distance, km)
    bid = np.digitize(C["SP"], BANDS_KM[1:-1], right=False)   # 0:<1, 1:1-2, 2:2-3, 3:3-5, 4:>5
    bnames = ["0-1 km", "1-2 km", "2-3 km", "3-5 km", ">5 km"]
    rng = np.random.default_rng(0); idx = [rng.integers(0, nc, nc) for _ in range(1000)]
    w = Tte.sum(1)

    def boot(dd, ww):
        b = [dd[i].sum() / max(ww[i].sum(), 1) for i in idx]
        return {"gain": float(dd.sum() / ww.sum()), "CI95": [float(x) for x in np.percentile(b, [2.5, 97.5])]}
    pairs = [("PI", "R1x"), ("PI", "R1"), ("SPpen", "R1x"), ("SPpen", "R1"), ("R1x", "SP"), ("R1x", "SP_UAA"), ("SP_UAA", "SP"),
             ("R1b", "R1x"), ("R1", "R1x"), ("PI", "SP_UAA"), ("PI", "SPpen"), ("PI", "SP")]+([("PI256", "R1x"), ("PI256", "R1"), ("PI256", "SP_UAA"), ("PI256", "SPpen256"), ("PI256", "SP"), ("SPpen256", "R1x")] if MATS else [])+[("PI", "SP"), ("R1", "SP_UAA"), ("PI", "R1x_E2net"), ("SPpen", "R1x_E2net"), ("R1x_E2net", "R1x"), ("R1x_E2net", "SP")]
    comps = {f"{a} - {b}": boot(PO[a] - PO[b], w) for a, b in pairs}
    by_band = {}
    for a, b in (("PI", "R1x"), ("PI", "R1"), ("SPpen", "R1x"), ("R1x", "SP_UAA"), ("PI", "R1x_E2net")):
        dpair = np.where(Tte > 0, Tte * (LP[a] - LP[b]), 0.0)
        out = {}
        for q, nm in enumerate(bnames):
            m = bid == q
            dd = (dpair * m).sum(1); wq = (Tte * m).sum(1)
            out[nm] = {"n_test": int(wq.sum()), "per_trip_in_band": boot(dd, wq) if wq.sum() > 0 else None,
                       "contribution_to_total": boot(dd, w)}
        by_band[f"{a} - {b}"] = out
    # share of test trips beyond the UAA range
    d_od = np.array([Dm[i, j] for i, j in zip(*np.nonzero(Tte)) for _ in range(int(Tte[i, j]))])
    out = {"cells": nc, "trips_walk": {"fit": int(Ttr.sum()), "test": int(ntest)}, "uaa_network": info,
           "models": models, "grid_check_E1style": grid, "comparisons": comps, "by_band": by_band,
           "test_trip_uaa_dist_m": {"median": float(np.median(d_od)), "share_le_1200": float((d_od <= 1200).mean()),
                                    "share_gt_3000": float((d_od > 3000).mean()), "share_gt_5000": float((d_od > 5000).mean())},
           "seconds": round(time.time() - t0)}
    json.dump(out, open(os.path.join(HERE, "res_uaa_clean.json"), "w"), indent=2)
    for k, vv in comps.items():
        print(f"{k:22s} {vv['gain']:+.4f}  [{vv['CI95'][0]:+.4f}, {vv['CI95'][1]:+.4f}]")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fd")
