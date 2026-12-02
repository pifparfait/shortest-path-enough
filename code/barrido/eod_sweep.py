"""eod_sweep.py - theta-beta sweep for the Gran Concepcion EOD 2015 destination model (E1/E2 setup, one mode).
Same cells, split (seed 2015), network, stable F and destination model as run_eod_robust.py; wide log grids.
Saves train and test log-likelihood per trip on the full (theta, beta) grid.
    python eod_sweep.py "a pie"|auto|bici"""
import os, sys, pickle, tempfile, time
import multiprocessing as mp
import numpy as np
G_ = os.path.dirname(os.path.abspath(__file__)); GC = os.path.join(G_, "..", "gran_concepcion")
sys.path.insert(0, GC); sys.path.insert(0, os.path.join(G_, "..", "codigo", "bluebikes"))
import run_eod as E
from run_osm import dist_sp
from rsp_stable import log_zh_stable
SHP = os.path.expanduser(os.environ.get("EOD_ROOT", "~/eod_data") + "/data/osm/raw/chile-250101-free-shp/gis_osm_roads_free_1.shp")
LO, HI = (int(x) for x in os.environ.get("TH_RANGE", "-8,20").split(","))
TH = 2.0 ** (np.arange(LO, HI + 1) / 2)          # default 0.0625 ... 1024, half octaves; TH_RANGE=-24,-9 extends downwards
GAMMA = bool(os.environ.get("GAMMA"))     # beta = theta * gamma on a gamma grid (hot limit: P ~ A_d * Z_h^gamma)
GAM = np.geomspace(0.01, 100.0, 61)
SUFFIX = os.environ.get("SUFFIX", "")
BE = np.geomspace(1e-3, 100.0, 61)
CTX = {}


def _init(path): CTX.update(pickle.load(open(path, "rb")))


def surface(C, Ttr, Tte, BE=BE):
    C = np.where(np.isfinite(C), C, 1e3); A = None; tr = np.full(len(BE), np.nan); te = np.full(len(BE), np.nan)
    for k, b in enumerate(BE):
        K = np.exp(-b * C); np.fill_diagonal(K, 0); Oi = Ttr.sum(1); Dj = Ttr.sum(0) + E.ALPHA
        A = Dj.copy()
        with np.errstate(all="ignore"):
            for _ in range(200):          # identical to run_eod.fit_dest (200 IPF sweeps from Dj)
                pred = A * (K.T @ (Oi / np.maximum(K @ A, 1e-300)))
                A = A * Dj / np.maximum(pred, 1e-300)
            P = K * A[None]; P /= np.maximum(P.sum(1, keepdims=True), 1e-300)
        tr[k] = E.ll_per_origin(P, Ttr).sum() / Ttr.sum(); te[k] = E.ll_per_origin(P, Tte).sum() / Tte.sum()
    return tr, te


def task(th):
    G, nodes, Ttr, Tte = CTX["G"], CTX["nodes"], CTX["Ttr"], CTX["Tte"]
    if th is None: C = dist_sp(G.net(), nodes, G.n)
    else:
        a = log_zh_stable(G.r, G.c, G.L, G.n, nodes, th); C = -a / th
    return (th,) + surface(C, Ttr, Tte, (th * GAM) if (GAMMA and th is not None) else BE)


def main(modo):
    t0 = time.time(); import h3
    from dataclasses import replace
    from scipy.spatial import cKDTree
    v, cells, _ = E.preparar(modo); cid = {c: k for k, c in enumerate(cells)}; nc = len(cells)
    lat, lng = np.array([h3.cell_to_latlng(c) for c in cells]).T
    G = E.construir(E.leer_vias(SHP, E.BBOX), modo); S = E.km(lat, lng); d, j = cKDTree(G.xy).query(S, k=4)
    R, C, L = [], [], []
    for s in range(nc):
        for q in range(4):
            if q == 0 or d[s, q] <= 0.15:
                u, w, l = G.n + s, int(j[s, q]), max(float(d[s, q]), 1e-3); R += [u, w]; C += [w, u]; L += [l, l]
    G = replace(G, lat=np.r_[G.lat, lat], lng=np.r_[G.lng, lng], xy=np.r_[G.xy, S], r=np.r_[G.r, R], c=np.r_[G.c, C], L=np.r_[G.L, L],
                kind=np.r_[G.kind, ["conector"] * len(R)], bridge=np.r_[G.bridge, [False] * len(R)])
    nodes = G.n - nc + np.arange(nc)
    def counts(df):
        T = np.zeros((nc, nc)); np.add.at(T, (df.oc.map(cid).values, df.dc.map(cid).values), 1); return T
    Ttr, Tte = counts(v[v.ajuste]), counts(v[~v.ajuste])
    path = tempfile.NamedTemporaryFile(suffix=".pkl", delete=False).name
    pickle.dump(dict(G=G, nodes=nodes, Ttr=Ttr, Tte=Tte), open(path, "wb"))
    print(f"[{modo}] {nc} cells, {int(Ttr.sum())}/{int(Tte.sum())} trips, {G.n} nodes ({time.time()-t0:.0f}s)", flush=True)
    specs = [None] + list(TH[::-1]) if not SUFFIX else list(TH[::-1]); TR = np.zeros((len(TH), len(BE))); TE = np.zeros_like(TR)
    with mp.get_context("spawn").Pool(int(os.environ.get("PROCS", "9")), initializer=_init, initargs=(path,)) as pool:
        for th, tr, te in pool.imap_unordered(task, specs):
            if th is None: sp_tr, sp_te = tr, te
            else: i = int(np.argmin(abs(TH - th))); TR[i], TE[i] = tr, te
            print(f"[{modo}] theta {th} best test {np.nanmax(te):.4f} ({time.time()-t0:.0f}s)", flush=True)
    np.savez(os.path.join(G_, f"res_eod_sweep_{modo.replace(' ', '_')}{SUFFIX}.npz"), theta=TH, beta=GAM if GAMMA else BE, train=TR, test=TE, **({} if SUFFIX else dict(sp_train=sp_tr, sp_test=sp_te)))
    print("done", time.time() - t0)


if __name__ == "__main__":
    main(sys.argv[1])
