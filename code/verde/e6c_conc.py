"""e6c_conc.py - Amendment 4: ESA WorldCover canopy (class 10) as the green layer in the Gran Concepcion walking destination model.
Real layer: PI theta in {0.25,0.5,1,2} x lambda grid. Placebo: 30 layers displaced 2-5 km, theta in {0.5,2}. Cross-fit over home blocks as in e6b."""
import json, multiprocessing as mp, os, pickle, sys, tempfile, time
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ.setdefault(v, '2')
HERE = os.path.dirname(os.path.abspath(__file__)); GC = os.path.join(HERE, "..", "gran_concepcion")
sys.path.insert(0, HERE); sys.path.insert(0, GC); sys.path.insert(0, os.path.join(HERE, "..", "codigo", "bluebikes"))
import numpy as np
LAMS = (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
THETAS_REAL = (0.25, 0.5, 1.0, 2.0); THETAS_PL = (0.5, 2.0); NSHIFT = int(os.environ.get("NSHIFT", "30"))
CLASSES = tuple(int(x) for x in os.environ.get("WC_CLASSES", "10").split(",")); TAG = "wc" + "".join(map(str, CLASSES)) + "_"
CTX = {}


def _init(path): CTX.update(pickle.load(open(path, "rb")))


def solve(spec):
    from rsp_stable import log_zh_stable
    key, th, lam = spec
    G, nodes, g = CTX["G"], CTX["nodes"], CTX["g"][key]
    return spec, (-log_zh_stable(G.r, G.c, G.L * np.exp(-lam * g), G.n, nodes, th) / th).astype(np.float32)


def main():
    import h3, rasterio, rasterio.windows as W, run_eod as E, e6b_build as BB, e6b_analyze as A
    from dataclasses import replace
    from scipy.spatial import cKDTree
    import red_concepcion as RC
    t0 = time.time()
    v, cells, _ = E.preparar("a pie"); nc = len(cells)
    lat, lng = np.array([h3.cell_to_latlng(c) for c in cells]).T
    G = E.construir(E.leer_vias(os.path.join(BB.SHP, "gis_osm_roads_free_1.shp"), E.BBOX), "a pie")
    S = E.km(lat, lng); d, j = cKDTree(G.xy).query(S, k=4); R, C, L = [], [], []
    for s in range(nc):
        for q in range(4):
            if q == 0 or d[s, q] <= 0.15:
                u, wv, l = G.n + s, int(j[s, q]), max(float(d[s, q]), 1e-3); R += [u, wv]; C += [wv, u]; L += [l, l]
    G2 = replace(G, lat=np.r_[G.lat, lat], lng=np.r_[G.lng, lng], xy=np.r_[G.xy, S], r=np.r_[G.r, R], c=np.r_[G.c, C], L=np.r_[G.L, L],
                 kind=np.r_[G.kind, ["conector"] * len(R)], bridge=np.r_[G.bridge, [False] * len(R)])
    # samples along original edges
    a, b = G.xy[G.r], G.xy[G.c]; dd = np.hypot(*(b - a).T); n = np.maximum(1, np.ceil(dd / 0.010).astype(int))
    eid = np.repeat(np.arange(len(G.r)), n); k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n); f = (k + 0.5) / n[eid]
    P = a[eid] + f[:, None] * (b - a)[eid]; cnt = np.bincount(eid, minlength=len(G.r)).astype(float)
    tif = os.path.join(HERE, "data_worldcover", "ESA_WorldCover_10m_2021_v200_S39W075_Map.tif")
    with rasterio.open(tif) as ds:
        win = W.from_bounds(-73.5, -37.5, -72.5, -36.3, ds.transform).round_offsets().round_lengths(); arr = ds.read(1, window=win); tr = ds.window_transform(win)
    ok = np.isin(arr, CLASSES)
    def canopy(off):
        x, y = P[:, 0] + off[0], P[:, 1] + off[1]; lo = x / RC.KX + RC.LNG0; la = y / RC.KY + RC.LAT0
        col = np.floor((lo - tr.c) / tr.a).astype(int); row = np.floor((la - tr.f) / tr.e).astype(int)
        inb = (row >= 0) & (row < ok.shape[0]) & (col >= 0) & (col < ok.shape[1])
        hit = np.zeros(len(P), bool); hit[inb] = ok[row[inb], col[inb]]
        return np.r_[np.bincount(eid, weights=hit.astype(float), minlength=len(G.r)) / cnt, np.zeros(len(R))]
    gs = {"real": canopy((0.0, 0.0))}
    for s in range(NSHIFT):
        rng = np.random.default_rng(1700 + s); ang = rng.uniform(0, 2 * np.pi); dist = rng.uniform(2.0, 5.0)
        gs[f"s{s}"] = canopy((dist * np.cos(ang), dist * np.sin(ang)))
    w = G.L; g0 = gs["real"][:len(G.r)]
    desc = {"classes": CLASSES, "km_weighted_mean_canopy": float((w * g0).sum() / w.sum()), "share_km_gt_0.5": float((w * (g0 > .5)).sum() / w.sum()),
            "corr_with_osm_green": None, "edges": len(G.r), "s": round(time.time() - t0)}
    json.dump(desc, open(os.path.join(HERE, f"layer_concepcion_{TAG}.json"), "w"), indent=1); print(desc, flush=True)
    nodes = G2.n - nc + np.arange(nc)
    path = os.path.join(tempfile.mkdtemp(), "ctx.pkl"); pickle.dump({"G": G2, "nodes": nodes, "g": gs}, open(path, "wb"))
    A.setup(); A.LAMBDAS = LAMS
    Cz = {th: np.where(np.isfinite(x := np.load(os.path.join(A.OUT, f"C_pi_{th}_0.0.npy")).astype(np.float64)), x, 1e3) for th in THETAS_REAL}
    def tables_for(Cd, g):   # cross-fit selection per direction over the supplied {theta: {lam: C}}
        per = {}
        for dr in "AB":
            t = A.TRIPS; m = A.GROUPS[g]; trf = t.foldA.values if dr == "A" else ~t.foldA.values
            f_ = lambda mm: (t.o.values[mm], t.d.values[mm], np.ones(mm.sum()))
            T = {th: A.tables(Cd[th], f_(m & trf), f_(m & ~trf), A.NC) for th in Cd}
            th_, l_ = max(((th, l) for th in Cd for l in LAMS), key=lambda c: T[c[0]][c[1]][0]); th0 = max(Cd, key=lambda th: T[th][0.0][0])
            per[dr] = {"theta": th_, "lambda": l_, "test": T[th_][l_][1], "test0": T[th0][0.0][1], "n": T[th_][l_][2], "table": {str(th): {str(l): T[th][l][1] for l in LAMS} for th in Cd}}
        n = sum(per[d]["n"] for d in "AB"); return {"gain": sum((per[d]["test"] - per[d]["test0"]) * per[d]["n"] for d in "AB") / n, "lambda": float(np.mean([per[d]["lambda"] for d in "AB"])), "theta": [per[d]["theta"] for d in "AB"], "per": per}
    out = {}
    with mp.get_context("spawn").Pool(4, initializer=_init, initargs=(path,)) as pool:
        def Cdict(key, ths):
            Cd = {th: {0.0: Cz[th] if th in Cz else None} for th in ths}
            for spec, C_ in pool.imap_unordered(solve, [(key, th, l) for th in ths for l in LAMS if l != 0.0]):
                Cd[spec[1]][spec[2]] = np.where(np.isfinite(C_), C_, 1e3).astype(np.float64)
            return Cd
        Cr = Cdict("real", THETAS_REAL)
        out["real_theta4"] = {g: tables_for(Cr, g) for g in ("leisure", "work")}
        out["real_theta05_2"] = {g: tables_for({th: Cr[th] for th in THETAS_PL}, g) for g in ("leisure", "work")}
        json.dump(out, open(os.path.join(HERE, f"res_e6c_conc_{TAG}.json"), "w"), indent=1, default=float); print("real done", time.time() - t0, flush=True)
        out["placebo"] = []
        for s in range(NSHIFT):
            Cs = Cdict(f"s{s}", THETAS_PL)
            out["placebo"].append({g: {k: v for k, v in tables_for(Cs, g).items() if k != "per"} for g in ("leisure", "work")}); print("shift", s, out["placebo"][-1], f"{time.time()-t0:.0f} s", flush=True)
            json.dump(out, open(os.path.join(HERE, f"res_e6c_conc_{TAG}.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
