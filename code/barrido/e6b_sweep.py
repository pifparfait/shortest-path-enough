"""e6b_sweep.py - theta x lambda x beta sweep for greenery in Gran Concepcion walking destination choice (E6b setup).
Layers: OSM (trees + parks) and ESA WorldCover tree cover (class 10). PI cost with green: L*exp(-lambda*g).
For each (layer, theta, lambda) and each purpose group (leisure, work, other) and fold direction (fit A -> test B, and B -> A):
train/test LL per trip over a wide beta grid. Same trips, home blocks and folds as E6b (data_e6b/trips.parquet).
    python e6b_sweep.py -> res_e6b_sweep.pkl"""
import json, multiprocessing as mp, os, pickle, sys, tempfile, time
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ.setdefault(v, '1')
G_ = os.path.dirname(os.path.abspath(__file__)); V = os.path.join(G_, "..", "verde"); GC = os.path.join(G_, "..", "gran_concepcion")
sys.path.insert(0, V); sys.path.insert(0, GC); sys.path.insert(0, os.path.join(G_, "..", "codigo", "bluebikes"))
import numpy as np
SHP = os.path.expanduser(os.environ.get("EOD_ROOT", "~/eod_data") + "/data/osm/raw/chile-250101-free-shp")
LAM = np.r_[-np.geomspace(0.125, 8, 7)[::-1], 0.0, np.geomspace(0.125, 8, 7)]
TH = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
BE = np.geomspace(0.002, 20.0, 16)
GROUPS = ("leisure", "work", "other")
CTX = {}


def _init(path):
    import e6b_analyze as A
    CTX.update(pickle.load(open(path, "rb"))); A.setup(); CTX["A"] = A


def curves(C, Ttr, Tte, alpha=0.5):
    """train/test LL per trip over BE (same IPF estimator as e6b_analyze.row, restricted to active origins)."""
    act = np.where((Ttr.sum(1) + Tte.sum(1)) > 0)[0]
    Cs, Tr_, Te_ = C[act], Ttr[act], Tte[act]
    Oi = Tr_.sum(1); Dj = Ttr.sum(0) + alpha; ar = np.arange(len(act)); tr = np.full(len(BE), np.nan); te = np.full(len(BE), np.nan)
    for k, b in enumerate(BE):
        K = np.exp(-b * Cs); K[ar, act] = 0; A = Dj.copy()
        with np.errstate(all="ignore"):
            for _ in range(150):
                pred = A * (K.T @ (Oi / np.maximum(K @ A, 1e-300))); A = A * Dj / np.maximum(pred, 1e-300)
                if np.max(np.abs(pred - Dj) / np.maximum(Dj, 1e-9)) < 1e-3: break
            P = K * A[None]; P /= np.maximum(P.sum(1, keepdims=True), 1e-300)
            if np.all(np.isfinite(A)):
                tr[k] = (Tr_ * np.log(np.maximum(P, 1e-300))).sum() / Tr_.sum(); te[k] = (Te_ * np.log(np.maximum(P, 1e-300))).sum() / max(Te_.sum(), 1)
    return tr, te, float(Te_.sum())


def task(spec):
    from rsp_stable import log_zh_stable
    layer, th, lam = spec; G, nodes, A = CTX["G"], CTX["nodes"], CTX["A"]
    g = CTX["g"][layer]
    C = -log_zh_stable(G.r, G.c, G.L * np.exp(-lam * g), G.n, nodes, th) / th
    C = np.where(np.isfinite(C), C, 1e3); t = A.TRIPS; res = {}
    for grp in GROUPS:
        m = A.GROUPS[grp]
        for dr in "AB":
            trf = t.foldA.values if dr == "A" else ~t.foldA.values
            f = lambda mm: np.zeros((A.NC, A.NC))
            Ttr = A.counts(A.NC, t.o.values[m & trf], t.d.values[m & trf], np.ones((m & trf).sum()))
            Tte = A.counts(A.NC, t.o.values[m & ~trf], t.d.values[m & ~trf], np.ones((m & ~trf).sum()))
            res[(grp, dr)] = curves(C, Ttr, Tte)
    return spec, res


def build(path):
    import h3, rasterio, rasterio.windows as W, run_eod as E, green
    from dataclasses import replace
    from scipy.spatial import cKDTree
    import red_concepcion as RC
    v, cells, _ = E.preparar("a pie"); nc = len(cells)
    lat, lng = np.array([h3.cell_to_latlng(c) for c in cells]).T
    G = E.construir(E.leer_vias(os.path.join(SHP, "gis_osm_roads_free_1.shp"), E.BBOX), "a pie")
    S = E.km(lat, lng); d, j = cKDTree(G.xy).query(S, k=4); R, C, L = [], [], []
    for s in range(nc):
        for q in range(4):
            if q == 0 or d[s, q] <= 0.15:
                u, wv, l = G.n + s, int(j[s, q]), max(float(d[s, q]), 1e-3); R += [u, wv]; C += [wv, u]; L += [l, l]
    G2 = replace(G, lat=np.r_[G.lat, lat], lng=np.r_[G.lng, lng], xy=np.r_[G.xy, S], r=np.r_[G.r, R], c=np.r_[G.c, C], L=np.r_[G.L, L],
                 kind=np.r_[G.kind, ["conector"] * len(R)], bridge=np.r_[G.bridge, [False] * len(R)])
    T, U, info = green.read_shp_green(SHP, E.BBOX, E.km); g_osm = np.r_[green.edge_green(G.xy, G.r, G.c, T, U)[0], np.zeros(len(R))]
    a, b = G.xy[G.r], G.xy[G.c]; dd = np.hypot(*(b - a).T); n = np.maximum(1, np.ceil(dd / 0.010).astype(int))
    eid = np.repeat(np.arange(len(G.r)), n); k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n); f = (k + 0.5) / n[eid]
    P = a[eid] + f[:, None] * (b - a)[eid]; cnt = np.bincount(eid, minlength=len(G.r)).astype(float)
    with rasterio.open(os.path.join(V, "data_worldcover", "ESA_WorldCover_10m_2021_v200_S39W075_Map.tif")) as ds:
        win = W.from_bounds(-73.5, -37.5, -72.5, -36.3, ds.transform).round_offsets().round_lengths(); arr = ds.read(1, window=win); tr = ds.window_transform(win)
    lo = P[:, 0] / RC.KX + RC.LNG0; la = P[:, 1] / RC.KY + RC.LAT0
    col = np.floor((lo - tr.c) / tr.a).astype(int); row = np.floor((la - tr.f) / tr.e).astype(int)
    inb = (row >= 0) & (row < arr.shape[0]) & (col >= 0) & (col < arr.shape[1]); hit = np.zeros(len(P), bool); hit[inb] = arr[row[inb], col[inb]] == 10
    g_wc = np.r_[np.bincount(eid, weights=hit.astype(float), minlength=len(G.r)) / cnt, np.zeros(len(R))]
    nodes = G2.n - nc + np.arange(nc)
    pickle.dump({"G": G2, "nodes": nodes, "g": {"osm": g_osm, "worldcover": g_wc}}, open(path, "wb"))


if __name__ == "__main__":
    t0 = time.time(); path = os.path.join(tempfile.mkdtemp(), "ctx.pkl"); build(path); print("ctx built", f"{time.time()-t0:.0f}s", flush=True)
    EXT = bool(os.environ.get("EXT"))
    NEWTH = (1 / 64, 1 / 32, 1 / 16); LAMX = (16.0, 32.0, 64.0); LAMALL = tuple(LAM) + LAMX
    if EXT:
        specs = [("osm", th, 0.0) for th in NEWTH] + [(l, th, lam) for l in ("osm", "worldcover") for th in NEWTH for lam in LAMALL if lam != 0.0] \
                + [(l, th, lam) for l in ("osm", "worldcover") for th in TH for lam in LAMX]
    else: specs = [("osm", th, 0.0) for th in TH] + [(l, th, lam) for l in ("osm", "worldcover") for th in TH[::-1] for lam in LAM if lam != 0.0] if not EXT else specs
    out = {}
    OUTF = "res_e6b_sweep_ext.pkl" if EXT else "res_e6b_sweep.pkl"
    with mp.get_context("spawn").Pool(int(os.environ.get("PROCS", "9")), initializer=_init, initargs=(path,)) as pool:
        for spec, res in pool.imap_unordered(task, specs):
            out[spec] = res; print(spec, f"{time.time()-t0:.0f}s", len(out), "/", len(specs), flush=True)
            if len(out) % 10 == 0: pickle.dump(dict(out=out, LAM=LAM, TH=TH, BE=BE), open(os.path.join(G_, OUTF), "wb"))
    for th in (NEWTH if EXT else TH): out[("worldcover", th, 0.0)] = out[("osm", th, 0.0)]
    pickle.dump(dict(out=out, LAM=LAM, TH=TH, BE=BE), open(os.path.join(G_, OUTF), "wb")); print("done", time.time() - t0)
