"""e6b_placebo.py - shifted-layer placebo for the E6b theta-lambda sweep (lambda up to 64, theta free), OSM and WorldCover, per purpose group.
Each placebo layer is the real layer displaced by a random 2-5 km vector (seeds as in e6b_shift.py / e6c_conc.py); the whole selection is repeated:
cell (theta, lambda) and beta chosen on the fit half over the grid below, gain = test LL at that cell minus test LL at the best lambda = 0 cell (theta free).
    python e6b_placebo.py  -> res_e6b_placebo.pkl  (NSHIFT env, default 30)"""
import multiprocessing as mp, os, pickle, sys, tempfile, time
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ.setdefault(v, '1')
import numpy as np
G_ = os.path.dirname(os.path.abspath(__file__)); V = os.path.join(G_, "..", "verde"); sys.path.insert(0, G_)
import e6b_sweep as S
TH_P = (1 / 64, 1 / 16, 0.25, 1.0, 4.0); LAM_P = (2.0, 8.0, 32.0, 64.0)
NSHIFT = int(os.environ.get("NSHIFT", "30"))


def build(path):
    import h3, rasterio, rasterio.windows as W, run_eod as E, green
    from dataclasses import replace
    from scipy.spatial import cKDTree
    import red_concepcion as RC
    v, cells, _ = E.preparar("a pie"); nc = len(cells)
    lat, lng = np.array([h3.cell_to_latlng(c) for c in cells]).T
    G = E.construir(E.leer_vias(os.path.join(S.SHP, "gis_osm_roads_free_1.shp"), E.BBOX), "a pie")
    T, U, _ = green.read_shp_green(S.SHP, E.BBOX, E.km)
    Sx = E.km(lat, lng); d, j = cKDTree(G.xy).query(Sx, k=4); R, C, L = [], [], []
    for s in range(nc):
        for q in range(4):
            if q == 0 or d[s, q] <= 0.15:
                u, wv, l = G.n + s, int(j[s, q]), max(float(d[s, q]), 1e-3); R += [u, wv]; C += [wv, u]; L += [l, l]
    G2 = replace(G, lat=np.r_[G.lat, lat], lng=np.r_[G.lng, lng], xy=np.r_[G.xy, Sx], r=np.r_[G.r, R], c=np.r_[G.c, C], L=np.r_[G.L, L],
                 kind=np.r_[G.kind, ["conector"] * len(R)], bridge=np.r_[G.bridge, [False] * len(R)])
    a, b = G.xy[G.r], G.xy[G.c]; dd = np.hypot(*(b - a).T); n = np.maximum(1, np.ceil(dd / 0.010).astype(int))
    eid = np.repeat(np.arange(len(G.r)), n); k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n); f = (k + 0.5) / n[eid]
    P = a[eid] + f[:, None] * (b - a)[eid]; cnt = np.bincount(eid, minlength=len(G.r)).astype(float)
    with rasterio.open(os.path.join(V, "data_worldcover", "ESA_WorldCover_10m_2021_v200_S39W075_Map.tif")) as ds:
        win = W.from_bounds(-73.5, -37.5, -72.5, -36.3, ds.transform).round_offsets().round_lengths(); arr = ds.read(1, window=win); tr = ds.window_transform(win)
    ok = arr == 10
    def canopy(off):
        x, y = P[:, 0] + off[0], P[:, 1] + off[1]; lo = x / RC.KX + RC.LNG0; la = y / RC.KY + RC.LAT0
        col = np.floor((lo - tr.c) / tr.a).astype(int); row = np.floor((la - tr.f) / tr.e).astype(int)
        inb = (row >= 0) & (row < ok.shape[0]) & (col >= 0) & (col < ok.shape[1]); hit = np.zeros(len(P), bool); hit[inb] = ok[row[inb], col[inb]]
        return np.r_[np.bincount(eid, weights=hit.astype(float), minlength=len(G.r)) / cnt, np.zeros(len(R))]
    z = np.zeros(len(R)); gs = {}
    for s in range(NSHIFT):
        rng = np.random.default_rng(700 + s); ang = rng.uniform(0, 2 * np.pi); dist = rng.uniform(2.0, 5.0); off = np.array([dist * np.cos(ang), dist * np.sin(ang)])
        gs[f"osm_s{s}"] = np.r_[green.edge_green(G.xy + off, G.r, G.c, T, U)[0], z]
        rng = np.random.default_rng(1700 + s); ang = rng.uniform(0, 2 * np.pi); dist = rng.uniform(2.0, 5.0)
        gs[f"worldcover_s{s}"] = canopy((dist * np.cos(ang), dist * np.sin(ang)))
    pickle.dump({"G": G2, "nodes": G2.n - nc + np.arange(nc), "g": gs}, open(path, "wb"))


if __name__ == "__main__":
    t0 = time.time(); path = os.path.join(tempfile.mkdtemp(), "ctx.pkl"); build(path); print("ctx built", f"{time.time()-t0:.0f}s", flush=True)
    specs = [(f"{l}_s{s}", th, lam) for s in range(NSHIFT) for l in ("osm", "worldcover") for th in TH_P for lam in LAM_P]
    out = {}; fo = os.path.join(G_, "res_e6b_placebo.pkl")
    with mp.get_context("spawn").Pool(int(os.environ.get("PROCS", "10")), initializer=S._init, initargs=(path,)) as pool:
        for spec, res in pool.imap_unordered(S.task, specs, chunksize=1):
            out[spec] = res; print(spec, f"{time.time()-t0:.0f}s", len(out), "/", len(specs), flush=True)
            if len(out) % 20 == 0: pickle.dump(dict(out=out), open(fo, "wb"))
    pickle.dump(dict(out=out), open(fo, "wb")); print("done", time.time() - t0)
