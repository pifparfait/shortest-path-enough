"""build.py - routes, edge exposure, exposure-blind choice sets and route features. Protocol: PROTOCOL.md.
    python build.py boston bike | concepcion bike | concepcion walk        -> cache/<city>_<mode>_*.{npz,pkl}
Data root (untracked GPS / OSM files) is read from $HABM_DATA (default: the main checkout's feynman/)."""
import glob
import os
import pickle
import sys
import time
import datetime as dt
import multiprocessing as mp

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("HABM_DATA", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE = os.path.join(HERE, "cache"); os.makedirs(CACHE, exist_ok=True)
for p in ("rutas", "verde", "gran_concepcion", os.path.join("codigo", "bluebikes")):
    sys.path.insert(0, os.path.join(HERE, "..", p))
import r2_gps as R   # noqa: E402
import layers as LY  # noqa: E402

SEED = 2015
LOOP_KM, SINUOUS, MIN_KM = 0.25, 2.0, 0.5
K_PEN, PEN_FACTOR, N_RAND, SIGMA, MAX_ALT_RATIO = 5, 1.5, 6, 0.4, 2.5
SHP = os.path.expanduser("~/Documents/santiago_synthetic_population_v2/data/osm/raw/chile-250101-free-shp")
VELKEY = {"bike": "bici", "walk": "a pie"}
BBOX_C = (-73.25, -37.2, -72.75, -36.6)


def load_net(city, mode):
    if city == "boston":
        from osm_network import load_osm
        from geo import km
        G = load_osm(os.path.join(DATA, "codigo", "bluebikes", "data", "osm.osm.gz"))
    else:
        from red_concepcion import construir, leer_vias, km
        G = construir(leer_vias(os.path.join(SHP, "gis_osm_roads_free_1.shp"), BBOX_C), VELKEY[mode])
    return G, km


def load_routes(G, km, city, mode):
    """matched routes (node lists) and GPX file id; Boston bike reuses ../verde/routes_boston.pkl (same pipeline)."""
    f = os.path.join(DATA, "verde", "routes_boston.pkl")
    if city == "boston" and os.path.exists(f):
        return pickle.load(open(f, "rb"))
    tree = cKDTree(G.xy); M = sp.csr_matrix((G.L, (G.r, G.c)), shape=(G.n, G.n)); mc = {}
    lo, hi = R.VEL[VELKEY[mode]]
    routes, fid = [], []
    files = sorted(glob.glob(os.path.join(DATA, "rutas", "data", f"gps_{city}", "**", "p*.gpx"), recursive=True))
    for k, fn in enumerate(files):
        segs = []
        raw = open(fn, "rb").read()
        for trk in raw.split(b"<trk>")[1:]:
            for seg in trk.split(b"<trkseg>")[1:]:
                pts = R.PT.findall(seg)
                if len(pts) < 10:
                    continue
                lat = np.array([float(a) for a, _, _ in pts]); lng = np.array([float(b) for _, b, _ in pts])
                t = np.array([dt.datetime.fromisoformat(c.decode().replace("Z", "+00:00")).timestamp() for _, _, c in pts])
                segs.append((lat, lng, t))
        for xy, v, dist in R.cortar(segs, km):
            if not (lo <= v <= hi):
                continue
            for r in R.emparejar(xy, tree, M, mc):
                if len(r) >= 11 and sum(M[a, b] for a, b in zip(r[:-1], r[1:])) >= 0.5:
                    routes.append(r); fid.append(k)
    return routes, np.array(fid)


def edge_points(G):
    a, b = G.xy[G.r], G.xy[G.c]
    n = np.maximum(1, np.ceil(G.L / 0.010).astype(int))
    eid = np.repeat(np.arange(len(G.r)), n)
    k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    f = (k + 0.5) / n[eid]
    return a[eid] + f[:, None] * (b - a)[eid], eid


def edge_frac(masks, grid, P, eid, nE):
    cnt = np.bincount(eid, minlength=nE).astype(float)
    return {key: np.bincount(eid, weights=LY.lookup(m, grid, P).astype(float), minlength=nE) / cnt for key, m in masks.items()}


# ---- choice sets ------------------------------------------------------------------------------------------
_G = {}


def _path_edges(pred, o, d):
    if o == d or pred[d] < 0:
        return None
    nodes = [d]
    while nodes[-1] != o:
        p = pred[nodes[-1]]
        if p < 0:
            return None
        nodes.append(int(p))
    nodes = nodes[::-1]
    return np.asarray(_G["EI"][nodes[:-1], nodes[1:]]).ravel() - 1


def _sp(cost, o, d, lim):
    A = _G["A"]; A.data = cost
    D, P = dijkstra(A, indices=o, return_predecessors=True, limit=lim)
    return _path_edges(P, o, d) if np.isfinite(D[d]) else None


def gen_trip(args):
    i, obs_nodes = args
    L = _G["L"]; EI = _G["EI"]
    o, d = obs_nodes[0], obs_nodes[-1]
    obs = np.asarray(EI[obs_nodes[:-1], obs_nodes[1:]]).ravel() - 1
    Lobs = L[obs].sum()
    lim = 6 * Lobs + 2
    sp_e = _sp(L.copy(), o, d, lim)
    if sp_e is None:
        return i, None
    Lsp = L[sp_e].sum()
    rng = np.random.default_rng(SEED + i)
    cand = [sp_e]
    cost = L.copy()
    for _ in range(K_PEN):
        cost[cand[-1]] *= PEN_FACTOR
        e = _sp(cost.copy(), o, d, lim * 8)
        if e is not None:
            cand.append(e)
    for _ in range(N_RAND):
        e = _sp(L * np.exp(SIGMA * rng.standard_normal(len(L))), o, d, lim * 3)
        if e is not None:
            cand.append(e)
    routes = [(obs, True, False)]
    seen = {tuple(obs)}
    for k, e in enumerate(cand):
        key = tuple(e)
        if key in seen:
            if k == 0:   # shortest path equals the observed route
                routes[0] = (obs, True, True)
            continue
        if L[e].sum() > MAX_ALT_RATIO * Lsp:
            continue
        seen.add(key); routes.append((e, False, k == 0))
    return i, (Lobs, Lsp, routes)


def main(city, mode):
    t0 = time.time(); tag = f"{city}_{mode}"
    G, km = load_net(city, mode)
    nE = len(G.r)
    print(f"[{tag}] network {G.n} nodes {nE} edges ({time.time()-t0:.0f}s)", flush=True)
    routes, fid = load_routes(G, km, city, mode)
    print(f"[{tag}] {len(routes)} matched routes ({time.time()-t0:.0f}s)", flush=True)

    # edge exposure
    mf = os.path.join(CACHE, f"{city}_masks.npz")
    P, eid = edge_points(G)
    pad = 7.0
    bounds = (G.xy[:, 0].min() - pad, G.xy[:, 1].min() - pad, G.xy[:, 0].max() + pad, G.xy[:, 1].max() + pad)
    if os.path.exists(mf):
        z = np.load(mf, allow_pickle=True)
        grid = tuple(z["grid"].tolist()); masks = {(c, float(r)): z[f"m_{c}_{int(r)}"] for c in LY.CATS for r in LY.RADII}
        ch = z["charles"] if "charles" in z else None
    else:
        if city == "boston":
            lay = LY.read_osm_layers(os.path.join(DATA, "codigo", "bluebikes", "data", "osm.osm.gz"), km)
        else:
            lay = LY.read_shp_layers(SHP, BBOX_C, km)
        masks, grid, cov = LY.build_masks(lay, bounds)
        print(f"[{tag}] raster coverage {cov} ({time.time()-t0:.0f}s)", flush=True)
        ch = None
        if city == "boston":
            from scipy.ndimage import distance_transform_edt
            base = LY.rasterize(lay["charles"][0], lay["charles"][1], grid[0], grid[1], grid[2], grid[3])
            ch = distance_transform_edt(~base, sampling=LY.RES * 1000.0) <= 100.0 if base.any() else np.zeros_like(base)
            print(f"[{tag}] Charles River polygons {len(lay['charles'][0])} lines {len(lay['charles'][1])}", flush=True)
        sv = {f"m_{c}_{int(r)}": m for (c, r), m in masks.items()}; sv["grid"] = np.array(grid, dtype=object)
        if ch is not None: sv["charles"] = ch
        np.savez_compressed(mf, **sv)
    fr = edge_frac(masks, grid, P, eid, nE)
    frch = np.bincount(eid, weights=LY.lookup(ch, grid, P).astype(float), minlength=nE) / np.bincount(eid, minlength=nE) if ch is not None else np.zeros(nE)
    keys = sorted(fr)
    print(f"[{tag}] edge exposure done ({time.time()-t0:.0f}s)", flush=True)

    # trips: filters, choice sets
    kind = np.asarray(G.kind)
    _G.update(L=G.L.copy(), EI=sp.csr_matrix((np.arange(nE) + 1, (G.r, G.c)), shape=(G.n, G.n)))
    A = sp.csr_matrix((G.L.copy(), (G.r, G.c)), shape=(G.n, G.n))
    assert (A.indices == G.c).all() and (np.diff(A.indptr) == np.bincount(G.r, minlength=G.n)).all(), "edge order != csr order"
    _G["A"] = A
    Lobs_all = np.array([G.L[np.asarray(_G["EI"][r[:-1], r[1:]]).ravel() - 1].sum() for r in routes])
    eu = np.array([np.hypot(*(G.xy[r[-1]] - G.xy[r[0]])) for r in routes])
    ok = Lobs_all >= MIN_KM
    todo = [(i, routes[i]) for i in range(len(routes)) if ok[i] and eu[i] >= LOOP_KM]
    with mp.get_context("fork").Pool(14) as pool:
        res = dict(pool.imap_unordered(gen_trip, todo, chunksize=8))
    print(f"[{tag}] choice sets done ({time.time()-t0:.0f}s)", flush=True)

    # flatten
    trip_rows, trips = [], []
    rt_trip, rt_obs, rt_sp, rt_ptr, rt_edges = [], [], [], [0], []
    for i in range(len(routes)):
        info = dict(i=i, fid=int(fid[i]), L_obs=float(Lobs_all[i]), euclid=float(eu[i]), short=bool(not ok[i]), loop=bool(ok[i] and eu[i] < LOOP_KM), L_sp=np.nan, nalt=0)
        if i in res and res[i] is not None:
            Lo, Ls, rts = res[i]
            info.update(L_sp=float(Ls), nalt=len(rts) - 1)
            t = len(trips)
            for e, o_, s_ in rts:
                rt_trip.append(t); rt_obs.append(o_); rt_sp.append(s_); rt_edges.append(e); rt_ptr.append(rt_ptr[-1] + len(e))
            info["t"] = t
            info["charles"] = float((G.L[rts[0][0]] * frch[rts[0][0]]).sum() / Lo)
        else:
            info["t"] = -1; info["charles"] = np.nan
        trips.append(info)
    cstat = dict(routes=len(routes), short=int(sum(x["short"] for x in trips)), loops=int(sum(x["loop"] for x in trips)),
                 with_choice_set=int(sum(x["t"] >= 0 for x in trips)))
    print(f"[{tag}] {cstat}", flush=True)
    out = dict(rt_trip=np.array(rt_trip), rt_obs=np.array(rt_obs), rt_sp=np.array(rt_sp), rt_ptr=np.array(rt_ptr),
               rt_edges=np.concatenate(rt_edges), keys=np.array([f"{c}_{int(r)}" for c, r in keys]),
               edge_frac=np.array([fr[k] for k in keys]), edge_frac_charles=frch, edge_L=G.L, edge_kind=kind, edge_r=G.r, edge_c=G.c,
               node_xy=G.xy, P=P, eid=eid, grid=np.array(grid, dtype=object))
    np.savez_compressed(os.path.join(CACHE, f"{tag}_build.npz"), **out)
    pickle.dump(dict(trips=trips, stats=cstat, city=city, mode=mode), open(os.path.join(CACHE, f"{tag}_trips.pkl"), "wb"))
    print(f"[{tag}] saved ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
