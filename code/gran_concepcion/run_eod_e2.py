"""
run_eod_e2.py — E2 (see E2_PROTOCOLO.md): joint destination + mode choice with a common currency (logsum).

Reuses run_eod.py (data, partition, graph, dest. model), run_eod_robust.py (grids, stable F, SP rivals) and
rsp_stable.py.  Stage 1 picks the network parameters per mode with the single-mode destination model of E1
(on the common H3 r9 cells and the all-trip household partition); stage 2 fits the nested model
(destination on top, mode below) for each impedance, and the separate-models / MNL benchmarks.

    python run_eod_e2.py <roads shapefile>
"""
import json
import multiprocessing as mp
import os
import pickle
import shutil
import sys
import tempfile
import time
from dataclasses import replace

import h3
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial import cKDTree
from scipy.special import logsumexp

import run_eod as E
import run_eod_robust as R
from run_osm import dist_sp
from rsp_stable import log_zh_stable

MODES = ("a pie", "bici", "auto")
EN = {"a pie": "walk", "bici": "bike", "auto": "car"}
IMPS = ("SP", "SPpen", "PI")
os.environ.setdefault("E2_TMP", tempfile.mkdtemp(prefix="e2_"))
CTX = {}


# ---------------------------------------------------------------- data
def prep():
    v = pd.read_parquet(os.path.join(E.HERE, "data", "eod_viajes.parquet"))
    v = v[v.modo.isin(MODES)].copy()
    v["oc"] = [h3.latlng_to_cell(a, b, 9) for a, b in zip(v.olat, v.olng)]
    v["dc"] = [h3.latlng_to_cell(a, b, 9) for a, b in zip(v.dlat, v.dlng)]
    n_all = len(v)
    v = v[v.oc != v.dc]
    hog = np.sort(v.hogar.unique())
    perm = np.random.default_rng(E.SEED).permutation(len(hog))
    v["ajuste"] = v.hogar.isin(set(hog[perm[: len(hog) // 2]]))
    cells = sorted(set(v.oc) | set(v.dc))
    return v, cells, n_all


def build_graph(modo, cells, shp):
    nc = len(cells)
    lat, lng = np.array([h3.cell_to_latlng(c) for c in cells]).T
    G = E.construir(E.leer_vias(shp, E.BBOX), modo)
    S = E.km(lat, lng); d, j = cKDTree(G.xy).query(S, k=4)
    Rr, Cc, L = [], [], []
    for s in range(nc):
        for q in range(4):
            if q == 0 or d[s, q] <= 0.15:
                u, w, l = G.n + s, int(j[s, q]), max(float(d[s, q]), 1e-3)
                Rr += [u, w]; Cc += [w, u]; L += [l, l]
    G = replace(G, lat=np.r_[G.lat, lat], lng=np.r_[G.lng, lng], xy=np.r_[G.xy, S], r=np.r_[G.r, Rr],
                c=np.r_[G.c, Cc], L=np.r_[G.L, L], kind=np.r_[G.kind, ["conector"] * len(Rr)],
                bridge=np.r_[G.bridge, [False] * len(Rr)])
    return G, G.n - nc + np.arange(nc)


def counts(df, cid, nc):
    T = np.zeros((nc, nc)); np.add.at(T, (df.oc.map(cid).values, df.dc.map(cid).values), 1); return T


# ---------------------------------------------------------------- stage 1 (workers, spawn)
def _init(path):
    CTX.update(pickle.load(open(path, "rb")))


def task1(spec):
    kind, p = spec
    G, nodes, Ttr = CTX["G"], CTX["nodes"], CTX["Ttr"]
    if kind == "pi":
        C = -log_zh_stable(G.r, G.c, G.L, G.n, nodes, p) / p
    elif kind == "sp":
        C = dist_sp(G.net(), nodes, G.n)
    elif kind == "sp_logdeg":
        deg = np.bincount(G.r, minlength=G.n)
        C = dist_sp((G.r, G.c, G.L + p * np.log(deg[G.r])), nodes, G.n)
    else:
        C = dist_sp((G.r, G.c, G.L + p), nodes, G.n)
    ll, _, b, _, _ = E.best({None: C}, Ttr)
    path = os.path.join(TMP_DIR, f"{CTX['modo'].replace(' ', '_')}_{kind}_{p}.npy")
    np.save(path, C.astype(np.float32))
    return spec, {"ll_fit": float(ll), "beta": float(b), "path": path}


TMP_DIR = os.environ["E2_TMP"]


def stage1(v, cells, shp, procs, t0):
    nc = len(cells); cid = {c: k for k, c in enumerate(cells)}
    tr = {m: counts(v[(v.modo == m) & v.ajuste], cid, nc) for m in MODES}
    te = {m: counts(v[(v.modo == m) & ~v.ajuste], cid, nc) for m in MODES}
    chosen, prof = {}, {}
    for m in MODES:
        G, nodes = build_graph(m, cells, shp)
        ctx = os.path.join(TMP_DIR, "ctx.pkl")
        pickle.dump(dict(G=G, nodes=nodes, Ttr=tr[m], modo=m), open(ctx, "wb"))
        specs = [("pi", th) for th in R.THETAS[::-1]] + [("sp", None)] + \
                [("sp_logdeg", x) for x in R.LAMBDAS] + [("sp_step", x) for x in R.MUS]
        print(f"[{m}] network {G.n} nodes, {len(specs)} tasks ({time.time()-t0:.0f} s)", flush=True)
        res = {}
        with mp.get_context("spawn").Pool(procs, initializer=_init, initargs=(ctx,)) as pool:
            for s, r in pool.imap_unordered(task1, specs):
                res[s] = r; print(f"[{m}] done {s} fit={r['ll_fit']:.4f} ({time.time()-t0:.0f} s)", flush=True)

        def best(kinds):
            return max(((s, r) for s, r in res.items() if s[0] in kinds), key=lambda t: t[1]["ll_fit"])
        sel = {"SP": best(("sp",)), "SPpen": best(("sp_logdeg", "sp_step")), "PI": best(("pi",))}
        chosen[m] = {k: {"kind": s[0], "param": s[1], "ll_fit": r["ll_fit"], "beta_single": r["beta"], "path": r["path"]}
                     for k, (s, r) in sel.items()}
        prof[m] = {f"{s[0]}_{s[1]}": r["ll_fit"] for s, r in res.items()}
        print(f"[{m}] chosen: " + ", ".join(f"{k}={c['kind']}({c['param']}) {c['ll_fit']:.4f}" for k, c in chosen[m].items()), flush=True)
    return tr, te, chosen, prof


# ---------------------------------------------------------------- stage 2: models
def load(chosen, imp):
    out = []
    for m in MODES:
        C = np.load(chosen[m][imp]["path"]).astype(float)
        out.append(np.where(np.isfinite(C), C, 1e3))
    return out


def prep_arrays(Cs):
    return [np.asarray(C) for C in Cs]


def fixed_point(Lmat, Otot, Dj, A0=None, iters=300):
    """A_d such that predicted arrivals = observed arrivals + pseudo-count. P(d|o) ∝ A_d exp(Lmat[o,d])."""
    Lm = Lmat.copy(); np.fill_diagonal(Lm, -np.inf)
    K = np.exp(Lm - Lm.max(1, keepdims=True))
    Dj = Dj * Otot.sum() / Dj.sum()      # same proportions; total made equal to the trips so the fixed point exists
    A = Dj.copy() if A0 is None else A0.copy()
    for _ in range(iters):
        pred = A * (K.T @ (Otot / np.maximum(K @ A, 1e-300)))
        A = A * Dj / np.maximum(pred, 1e-300); A /= A.mean()
    return A


def nested_terms(theta, Cs, mu_fixed):
    """Returns V list, S, mu from parameters [asc_b, asc_c, b_w, b_b, b_c, mu]."""
    asc = (0.0, theta[0], theta[1]); beta = theta[2:5]
    mu = mu_fixed if mu_fixed is not None else theta[5]
    V = [asc[k] - beta[k] * Cs[k] for k in range(3)]
    S = logsumexp(np.stack(V), axis=0)
    return V, S, mu


def nested_ll(theta, Cs, T, logA, mu_fixed):
    V, S, mu = nested_terms(theta, Cs, mu_fixed)
    L = logA[None, :] + mu * S
    np.fill_diagonal(L, -np.inf)
    lse = logsumexp(L, axis=1)
    Ttot = T[0] + T[1] + T[2]
    ld = np.where(Ttot > 0, L - lse[:, None], 0.0)
    ll = (Ttot * ld).sum()
    for k in range(3):
        ll += (T[k] * (V[k] - S)).sum()
    return ll


def conc_ll(theta, Cs, T, Dj, mu_fixed, A0=None, iters=300):
    V, S, mu = nested_terms(theta, Cs, mu_fixed)
    Ttot = T[0] + T[1] + T[2]
    A = fixed_point(mu * S, Ttot.sum(1), Dj, A0, iters)
    return nested_ll(theta, Cs, T, np.log(A), mu_fixed), A


def fit_nested(Cs, T, mu_fixed, label, hess=True):
    Ttot = T[0] + T[1] + T[2]; ntr = Ttot.sum()
    Dj = Ttot.sum(0) + E.ALPHA
    th = np.array([-2.0, -1.0, 1.0, 1.0, 0.5, 0.5])
    bnds = [(-30, 30), (-30, 30), (0, 10), (0, 10), (0, 10), (1e-3, 1.0)]
    if mu_fixed is not None:
        th[5] = mu_fixed; bnds[5] = (mu_fixed, mu_fixed)
    A = None; prev = -np.inf
    for it in range(30):
        ll0, A = conc_ll(th, Cs, T, Dj, mu_fixed, A)
        logA = np.log(A)
        r = minimize(lambda x: -nested_ll(x, Cs, T, logA, mu_fixed) / ntr, th, method="L-BFGS-B", bounds=bnds)
        th = r.x
        ll1, A = conc_ll(th, Cs, T, Dj, mu_fixed, A)
        print(f"  [{label}] outer {it} ll/trip={ll1/ntr:.6f}", flush=True)
        if abs(ll1 - prev) / ntr < 1e-7:
            break
        prev = ll1
    out = {"theta": th.tolist(), "ll_fit": float(ll1 / ntr), "names": ["asc_bike", "asc_car", "beta_walk", "beta_bike", "beta_car", "mu"]}
    if hess:
        free = [i for i in range(6) if bnds[i][0] != bnds[i][1]]
        f = lambda x: conc_ll(np.r_[x], Cs, T, Dj, mu_fixed, A, 150)[0]
        H = np.zeros((len(free), len(free))); h = 1e-3
        for a, i in enumerate(free):
            for b, j in enumerate(free):
                if b < a: continue
                def ev(si, sj):
                    x = th.copy(); x[i] += si * h; x[j] += sj * h; return f(x)
                if i == j:
                    H[a, a] = (ev(1, 0) - 2 * f(th) + ev(-1, 0)) / h ** 2
                else:
                    H[a, b] = H[b, a] = (ev(1, 1) - ev(1, -1) - ev(-1, 1) + ev(-1, -1)) / (4 * h * h)
        try:
            cov = np.linalg.inv(-H); se = np.sqrt(np.diag(cov))
            if not np.all(np.isfinite(se)): raise np.linalg.LinAlgError
            out["se"] = {out["names"][i]: float(se[a]) for a, i in enumerate(free)}
        except np.linalg.LinAlgError:
            out["se"] = None
    return out, th, A


def nested_pred(th, A, Cs, mu_fixed):
    """log P(d|o) and log P(m|o,d) per mode, on the full grid."""
    V, S, mu = nested_terms(th, Cs, mu_fixed)
    L = np.log(A)[None, :] + mu * S
    np.fill_diagonal(L, -np.inf)
    lPd = L - logsumexp(L, axis=1)[:, None]
    return lPd, [V[k] - S for k in range(3)]


def per_origin(lPd, lPm, T):
    """Per-origin test log-lik: total, destination part, mode part, and per mode (joint)."""
    out = {"dest": (sum(T) * np.where(sum(T) > 0, lPd, 0)).sum(1)}
    out["mode"] = sum((T[k] * np.where(T[k] > 0, lPm[k], 0)).sum(1) for k in range(3))
    out["joint"] = out["dest"] + out["mode"]
    out["joint_m"] = [(T[k] * np.where(T[k] > 0, lPd + lPm[k], 0)).sum(1) for k in range(3)]
    return out


def fit_separate(Cs, Ttr, label):
    """Separate models: per mode destination model with its own A_d and beta (continuous ML),
    times a mode share per origin (train counts + 1 pseudo-trip spread by the global shares)."""
    Ls, As, bs = [], [], []
    for k in range(3):
        Tk = Ttr[k]; Dj = Tk.sum(0) + E.ALPHA; Oi = Tk.sum(1)
        cache = {}
        def nll(lb):
            b = float(np.exp(lb))
            A = fixed_point(-b * Cs[k], Oi, Dj, cache.get("A"), 300); cache["A"] = A
            Lm = np.log(A)[None, :] - b * Cs[k]; np.fill_diagonal(Lm, -np.inf)
            return -(Tk * np.where(Tk > 0, Lm - logsumexp(Lm, axis=1)[:, None], 0)).sum() / Tk.sum()
        r = minimize_scalar(nll, bounds=(np.log(1e-3), np.log(20)), method="bounded", options={"xatol": 1e-4})
        b = float(np.exp(r.x)); A = fixed_point(-b * Cs[k], Oi, Dj, cache.get("A"), 500)
        Lm = np.log(A)[None, :] - b * Cs[k]; np.fill_diagonal(Lm, -np.inf)
        Ls.append(Lm - logsumexp(Lm, axis=1)[:, None]); bs.append(b)
        print(f"  [{label}] separate {EN[MODES[k]]}: beta={b:.3f} ll_fit={-r.fun:.4f}", flush=True)
    n = np.array([Ttr[k].sum() for k in range(3)]); g = n / n.sum()
    nom = np.stack([Ttr[k].sum(1) for k in range(3)], 1)
    share = (nom + g[None, :]) / (nom.sum(1, keepdims=True) + 1)
    return Ls, share, bs


def sep_pred(Ls, share):
    lj = [np.log(share[:, k])[:, None] + Ls[k] for k in range(3)]
    lPd = logsumexp(np.stack(lj), axis=0)
    return lPd, [lj[k] - lPd for k in range(3)]


def stage2_one(args):
    imp, struct = args
    CTX2 = CTX["data"]; chosen, Ttr, Tte = CTX2["chosen"], CTX2["Ttr"], CTX2["Tte"]
    Cs = load(chosen, imp); t0 = time.time(); lab = f"{imp}/{struct}"
    if struct == "separate":
        Ls, share, bs = fit_separate(Cs, Ttr, lab)
        lPd, lPm = sep_pred(Ls, share)
        info = {"betas": dict(zip(map(EN.get, MODES), bs))}
    else:
        mu_fixed = 1.0 if struct == "mnl" else None
        info, th, A = fit_nested(Cs, Ttr, mu_fixed, lab, hess=True)
        lPd, lPm = nested_pred(th, A, Cs, mu_fixed)
    po = per_origin(lPd, lPm, Tte)
    ntest = sum(Tte[k].sum() for k in range(3))
    info.update({"imp": imp, "struct": struct, "ll_test": float(po["joint"].sum() / ntest),
                 "ll_test_dest": float(po["dest"].sum() / ntest), "ll_test_mode": float(po["mode"].sum() / ntest),
                 "ll_test_by_mode": {EN[MODES[k]]: float(po["joint_m"][k].sum() / Tte[k].sum()) for k in range(3)},
                 "seconds": round(time.time() - t0)})
    print(f"[{lab}] test ll/trip={info['ll_test']:.4f} (dest {info['ll_test_dest']:.4f}, mode {info['ll_test_mode']:.4f}) {info['seconds']} s", flush=True)
    return (imp, struct), info, po


def _init2(path):
    CTX["data"] = pickle.load(open(path, "rb"))


def main(shp, procs=14):
    t0 = time.time()
    v, cells, n_all = prep(); nc = len(cells)
    print(f"{nc} common r9 cells, {len(v)} trips ({n_all-len(v)} intra-cell excluded)", flush=True)
    stage_file = os.path.join(E.HERE, "e2_stage1.pkl")
    if os.path.exists(stage_file):
        tr, te, chosen, prof = pickle.load(open(stage_file, "rb"))
        print("stage 1 loaded from cache", flush=True)
    else:
        tr, te, chosen, prof = stage1(v, cells, shp, 9, t0)
        keep = {}
        for m in MODES:  # keep only the three chosen matrices, drop the rest of the tmp files
            for imp in IMPS:
                src = chosen[m][imp]["path"]; dst = os.path.join(E.HERE, "data", "e2_" + os.path.basename(src))
                shutil.copy(src, dst); chosen[m][imp]["path"] = dst
        pickle.dump((tr, te, chosen, prof), open(stage_file, "wb"))
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    Ttr = [tr[m] for m in MODES]; Tte = [te[m] for m in MODES]
    dpath = os.path.join(tempfile.gettempdir(), "e2_stage2.pkl")
    pickle.dump(dict(chosen=chosen, Ttr=Ttr, Tte=Tte), open(dpath, "wb"))
    jobs = [(i, s) for i in IMPS for s in ("nested", "mnl", "separate")]
    res, PO = {}, {}
    with mp.get_context("spawn").Pool(min(procs, len(jobs)), initializer=_init2, initargs=(dpath,)) as pool:
        for key, info, po in pool.imap_unordered(stage2_one, jobs):
            res[key] = info; PO[key] = po
    # bootstrap over origin cells
    rng = np.random.default_rng(0); idx = [rng.integers(0, nc, nc) for _ in range(1000)]
    wall = sum(Tte[k].sum(1) for k in range(3)); ww = Tte[0].sum(1)

    def boot(a, b, mode=None):
        if mode is None:
            dd = PO[a]["joint"] - PO[b]["joint"]; w = wall
        else:
            dd = PO[a]["joint_m"][mode] - PO[b]["joint_m"][mode]; w = Tte[mode].sum(1)
        bs = [dd[i].sum() / max(w[i].sum(), 1) for i in idx]
        return {"gain": float(dd.sum() / w.sum()), "CI95": [float(x) for x in np.percentile(bs, [2.5, 97.5])]}
    comps = {}
    comps["K1 nested PI - nested SPpen"] = boot(("PI", "nested"), ("SPpen", "nested"))
    for m in range(3):
        comps[f"K1 nested PI - nested SPpen [{EN[MODES[m]]} test trips only]"] = boot(("PI", "nested"), ("SPpen", "nested"), m)
    comps["K1b nested SPpen - nested SP"] = boot(("SPpen", "nested"), ("SP", "nested"))
    for i in IMPS:
        comps[f"K2 nested - separate [{i}]"] = boot((i, "nested"), (i, "separate"))
        comps[f"K3 nested - MNL [{i}]"] = boot((i, "nested"), (i, "mnl"))
    out = {"cells": nc, "trips": {"total": int(len(v)), "intracell_excluded": int(n_all - len(v)),
                                  **{EN[m]: {"fit": int(tr[m].sum()), "test": int(te[m].sum())} for m in MODES}},
           "chosen_network_params": {EN[m]: {k: {kk: vv for kk, vv in c.items() if kk != "path"} for k, c in chosen[m].items()} for m in MODES},
           "stage1_profiles": {EN[m]: prof[m] for m in MODES},
           "models": {f"{i}/{s}": res[(i, s)] for (i, s) in res},
           "comparisons": comps, "seconds": round(time.time() - t0)}
    json.dump(out, open(os.path.join(E.HERE, "res_eod_e2.json"), "w"), ensure_ascii=False, indent=2)
    print(json.dumps(out["comparisons"], indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
