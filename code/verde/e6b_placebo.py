"""e6b_placebo.py - placebo: green index permuted among walking edges of the same kind within 500 m blocks; PI theta=2; full refit (lambda, beta)."""
import json, multiprocessing as mp, os, pickle, sys, tempfile, time
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(v, '2')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); GC = os.path.join(HERE, "..", "gran_concepcion")
sys.path.insert(0, HERE); sys.path.insert(0, GC); sys.path.insert(0, os.path.join(HERE, "..", "codigo", "bluebikes"))
NPERM = int(os.environ.get("NPERM", "50")); CTX = {}


def _init(path): CTX.update(pickle.load(open(path, "rb")))


def solve(spec):
    from rsp_stable import log_zh_stable
    seed, lam = spec
    G, nodes, g = CTX["G"], CTX["nodes"], CTX["perm"][seed]
    return spec, (-log_zh_stable(G.r, G.c, G.L * np.exp(-lam * g), G.n, nodes, 2.0) / 2.0).astype(np.float32)


def main():
    import h3, run_eod as E, green, e6b_build as BB
    from dataclasses import replace
    from scipy.spatial import cKDTree
    import e6b_analyze as A
    v, cells, _ = E.preparar("a pie"); nc = len(cells)
    lat, lng = np.array([h3.cell_to_latlng(c) for c in cells]).T
    G = E.construir(E.leer_vias(os.path.join(BB.SHP, "gis_osm_roads_free_1.shp"), E.BBOX), "a pie")
    T, U, _ = green.read_shp_green(BB.SHP, E.BBOX, E.km)
    g0 = green.edge_green(G.xy, G.r, G.c, T, U)[0]
    S = E.km(lat, lng); d, j = cKDTree(G.xy).query(S, k=4); R, C, L = [], [], []
    for s in range(nc):
        for q in range(4):
            if q == 0 or d[s, q] <= 0.15:
                u, wv, l = G.n + s, int(j[s, q]), max(float(d[s, q]), 1e-3); R += [u, wv]; C += [wv, u]; L += [l, l]
    G2 = replace(G, lat=np.r_[G.lat, lat], lng=np.r_[G.lng, lng], xy=np.r_[G.xy, S], r=np.r_[G.r, R], c=np.r_[G.c, C], L=np.r_[G.L, L],
                 kind=np.r_[G.kind, ["conector"] * len(R)], bridge=np.r_[G.bridge, [False] * len(R)])
    mid = (G.xy[G.r] + G.xy[G.c]) / 2
    key = np.array([f"{a}|{b}|{k}" for a, b, k in zip(np.floor(mid[:, 0] / .5).astype(int), np.floor(mid[:, 1] / .5).astype(int), G.kind)])
    groups = {}
    for i, k in enumerate(key): groups.setdefault(k, []).append(i)
    perm = {}
    for s in range(NPERM):
        rng = np.random.default_rng(900 + s); gg = g0.copy()
        for idx in groups.values():
            idx = np.array(idx); gg[idx] = g0[rng.permutation(idx)]
        perm[s] = np.r_[gg, np.zeros(len(R))]
    nodes = G2.n - nc + np.arange(nc)
    path = os.path.join(tempfile.mkdtemp(), "ctx.pkl"); pickle.dump({"G": G2, "nodes": nodes, "perm": perm}, open(path, "wb"))
    A.setup(); real = json.load(open(os.path.join(HERE, "res_e6b.json")))
    Cz = A.loadC("pi", 2.0)[0.0]
    res = []; t0 = time.time()
    with mp.get_context("spawn").Pool(4, initializer=_init, initargs=(path,)) as pool:
        for s in range(NPERM):
            Cd = {0.0: Cz}
            for spec, C_ in pool.imap_unordered(solve, [(s, l) for l in A.LAMBDAS if l != 0.0]):
                Cd[spec[1]] = np.where(np.isfinite(C_), C_, 1e3).astype(np.float64)
            rec = {}
            for gname in ("leisure", "work"):
                m = A.GROUPS[gname]; t = A.TRIPS; per = {}
                for dr in "AB":
                    trf = t.foldA.values if dr == "A" else ~t.foldA.values
                    f = lambda mm: (t.o.values[mm], t.d.values[mm], np.ones(mm.sum()))
                    per[dr] = A.sel(A.tables(Cd, f(m & trf), f(m & ~trf), A.NC))
                n = sum(per[d][3] for d in "AB")
                rec[gname] = {"lambda": float(np.mean([per[d][0] for d in "AB"])), "gain": float(sum((per[d][1] - per[d][2]) * per[d][3] for d in "AB") / n)}
            res.append(rec); print(s, rec, f"{time.time()-t0:.0f} s", flush=True)
            json.dump(res, open(os.path.join(HERE, "res_e6b_placebo.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
