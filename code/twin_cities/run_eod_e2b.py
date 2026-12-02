"""
run_eod_e2b.py — E2B (see E2B_PROTOCOLO.md): E2 + Amendment 1 of Gran Concepción replicated in Twin Cities (TBI 2023).

Reuses the model code of ../gran_concepcion (run_eod_e2.py, run_eod_e2_am1.py, run_eod.py, run_eod_robust.py) unchanged;
only data preparation, network construction and the chunked path-integral/Dijkstra workers are new.

    python run_eod_e2b.py <roads shapefile gis_osm_roads_free_1.shp> [procs]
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

HERE = os.path.dirname(os.path.abspath(__file__))
GC = os.path.join(HERE, "..", "gran_concepcion")
sys.path[:0] = [HERE, GC, os.path.join(HERE, "..", "codigo", "bluebikes")]
DATA = os.path.join(HERE, "data")
os.environ.setdefault("E2_TMP", tempfile.mkdtemp(prefix="e2b_", dir=DATA))

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import e2b_lib as L
import red_tc as RT
import run_eod as E
import run_eod_e2 as M
import run_eod_e2_am1 as A
import run_eod_robust as R

MODES, EN, IMPS = M.MODES, M.EN, M.IMPS
THETAS = R.THETAS
LAMBDAS = tuple(R.LAMBDAS) + A.EXTRA_LAM
MUS = tuple(R.MUS) + A.EXTRA_STEP
BBOX = (-93.778, 44.775, -92.974, 45.257)
TMP = os.environ["E2_TMP"]


def prep():
    v = pd.read_parquet(os.path.join(DATA, "tbi_viajes.parquet")).rename(columns={"hh_id": "hogar", "o_bg": "oc", "d_bg": "dc"})
    z = pd.read_parquet(os.path.join(DATA, "zonas.parquet")).set_index("GEOID")
    hog = np.sort(v.hogar.unique())
    perm = np.random.default_rng(E.SEED).permutation(len(hog))
    v["ajuste"] = v.hogar.isin(set(hog[perm[: len(hog) // 2]]))
    cells = sorted(set(v.oc) | set(v.dc))
    return v, cells, z.loc[cells]


def build_graph(modo, cells, zones, shp):
    nc = len(cells)
    lat, lng = zones.lat.values, zones.lng.values
    G = RT.construir(RT.leer_vias(shp, BBOX), modo)
    S = RT.km(lat, lng); d, j = cKDTree(G.xy).query(S, k=4)
    Rr, Cc, Ll = [], [], []
    for s in range(nc):
        for q in range(4):
            if q == 0 or d[s, q] <= 0.15:
                u, w, l = G.n + s, int(j[s, q]), max(float(d[s, q]), 1e-3)
                Rr += [u, w]; Cc += [w, u]; Ll += [l, l]
    G = replace(G, lat=np.r_[G.lat, lat], lng=np.r_[G.lng, lng], xy=np.r_[G.xy, S], r=np.r_[G.r, Rr],
                c=np.r_[G.c, Cc], L=np.r_[G.L, Ll], kind=np.r_[G.kind, ["conector"] * len(Rr)],
                bridge=np.r_[G.bridge, [False] * len(Rr)])
    stats = {"zones_without_node_within_150m": int((d[:, 0] > 0.15).sum()), "nearest_node_m_median": float(np.median(d[:, 0]) * 1000),
             "nearest_node_m_p95": float(np.percentile(d[:, 0], 95) * 1000), "nearest_node_m_max": float(d[:, 0].max() * 1000),
             "network_nodes": int(G.n - nc), "network_info": G.info}
    return G, G.n - nc + np.arange(nc), stats


def stage1(v, cells, zones, shp, procs, t0):
    nc = len(cells); cid = {c: k for k, c in enumerate(cells)}
    tr = {m: M.counts(v[(v.modo == m) & v.ajuste], cid, nc) for m in MODES}
    te = {m: M.counts(v[(v.modo == m) & ~v.ajuste], cid, nc) for m in MODES}
    chosen, prof, gstats = {}, {}, {}
    for m in MODES:
        cache = os.path.join(DATA, f"e2b_stage1_{EN[m]}.pkl")
        if os.path.exists(cache):
            chosen[m], prof[m], gstats[m] = pickle.load(open(cache, "rb")); print(f"[{m}] stage 1 loaded from cache", flush=True); continue
        G, nodes, gs = build_graph(m, cells, zones, shp)
        ctx = os.path.join(TMP, "ctx.pkl")
        pickle.dump(dict(G=G, nodes=nodes, Ttr=tr[m], modo=m, tmp=TMP), open(ctx, "wb"))
        specs = [("pi", th) for th in THETAS[::-1]] + [("sp", None)] + \
                [("sp_logdeg", x) for x in LAMBDAS] + [("sp_step", x) for x in MUS]
        print(f"[{m}] network {gs['network_nodes']} nodes, {len(specs)} tasks ({time.time()-t0:.0f} s); connectors: "
              f"{gs['zones_without_node_within_150m']} zones without a node <=150 m, nearest-node median {gs['nearest_node_m_median']:.0f} m, "
              f"p95 {gs['nearest_node_m_p95']:.0f} m, max {gs['nearest_node_m_max']:.0f} m", flush=True)
        res = {}
        with mp.get_context("spawn").Pool(procs, initializer=L.init, initargs=(ctx,)) as pool:
            for s, r in pool.imap_unordered(L.task1, specs):
                res[s] = r; print(f"[{m}] done {s} fit={r['ll_fit']:.4f} ({time.time()-t0:.0f} s)", flush=True)

        def best(kinds):
            return max(((s, r) for s, r in res.items() if s[0] in kinds), key=lambda t: t[1]["ll_fit"])
        sel = {"SP": best(("sp",)), "SPpen": best(("sp_logdeg", "sp_step")), "PI": best(("pi",))}
        chosen[m] = {}
        for k, (s, r) in sel.items():
            dst = os.path.join(DATA, f"e2b_{os.path.basename(r['path'])}"); shutil.copy(r["path"], dst)
            chosen[m][k] = {"kind": s[0], "param": s[1], "ll_fit": r["ll_fit"], "beta_single": r["beta"], "path": dst}
        prof[m] = {f"{s[0]}_{s[1]}": r["ll_fit"] for s, r in res.items()}; gstats[m] = gs
        pickle.dump((chosen[m], prof[m], gs), open(cache, "wb"))
        for f in os.listdir(TMP):
            if f.endswith(".npy"): os.remove(os.path.join(TMP, f))
        print(f"[{m}] chosen: " + ", ".join(f"{k}={c['kind']}({c['param']}) {c['ll_fit']:.4f}" for k, c in chosen[m].items()), flush=True)
    return tr, te, chosen, prof, gstats


def main(shp, procs=12):
    t0 = time.time()
    v, cells, zones = prep(); nc = len(cells)
    print(f"{nc} block groups, {len(v)} trips: " + str(v.modo.value_counts().to_dict()) + f", {v.hogar.nunique()} households", flush=True)
    tr, te, chosen, prof, gstats = stage1(v, cells, zones, shp, procs, t0)
    shutil.rmtree(TMP, ignore_errors=True)
    Ttr = [tr[m] for m in MODES]; Tte = [te[m] for m in MODES]
    dpath = os.path.join(tempfile.gettempdir(), "e2b_stage2.pkl")
    pickle.dump(dict(chosen=chosen, Ttr=Ttr, Tte=Tte), open(dpath, "wb"))
    jobs = [(i, s) for i in IMPS for s in ("nested", "mnl", "separate", "b1", "b2")]
    res, PO = {}, {}
    with mp.get_context("spawn").Pool(min(procs, len(jobs)), initializer=M._init2, initargs=(dpath,)) as pool:
        for key, info, po in pool.imap_unordered(A.job, jobs):
            res[key] = info; PO[key] = po
    rng = np.random.default_rng(0); idx = [rng.integers(0, nc, nc) for _ in range(1000)]
    wall = sum(Tte[k].sum(1) for k in range(3))

    def boot(a, b, mode=None):
        if mode is None:
            dd = PO[a]["joint"] - PO[b]["joint"]; w = wall
        else:
            dd = PO[a]["joint_m"][mode] - PO[b]["joint_m"][mode]; w = Tte[mode].sum(1)
        bs = [dd[i].sum() / max(w[i].sum(), 1) for i in idx]
        return {"gain": float(dd.sum() / w.sum()), "CI95": [float(x) for x in np.percentile(bs, [2.5, 97.5])]}
    comps = {"K1 nested PI - nested SPpen": boot(("PI", "nested"), ("SPpen", "nested"))}
    for m in range(3):
        comps[f"K1 [{EN[MODES[m]]} test trips only]"] = boot(("PI", "nested"), ("SPpen", "nested"), m)
    comps["K1b nested SPpen - nested SP"] = boot(("SPpen", "nested"), ("SP", "nested"))
    for i in IMPS:
        comps[f"K2 nested - separate [{i}]"] = boot((i, "nested"), (i, "separate"))
        comps[f"K3 nested - MNL [{i}]"] = boot((i, "nested"), (i, "mnl"))
        comps[f"K2' MNL(common A_d) - b1 [{i}]"] = boot((i, "mnl"), (i, "b1"))
        comps[f"K2'' MNL(common A_d) - b2 [{i}]"] = boot((i, "mnl"), (i, "b2"))
    out = {"zones": nc, "households": int(v.hogar.nunique()),
           "trips": {"total": int(len(v)), **{EN[m]: {"fit": int(tr[m].sum()), "test": int(te[m].sum())} for m in MODES}},
           "network_and_connectors": gstats,
           "chosen_network_params": {EN[m]: {k: {kk: vv for kk, vv in c.items() if kk != "path"} for k, c in chosen[m].items()} for m in MODES},
           "stage1_profiles": {EN[m]: prof[m] for m in MODES},
           "models": {f"{i}/{s}": res[(i, s)] for (i, s) in res}, "comparisons": comps, "seconds": round(time.time() - t0)}
    json.dump(out, open(os.path.join(HERE, "res_e2b.json"), "w"), ensure_ascii=False, indent=2, default=str)
    print(json.dumps(comps, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12)
