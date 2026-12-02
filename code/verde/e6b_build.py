"""e6b_build.py - Gran Concepcion walking: green edge index, cost matrices C[family, theta, lambda], trips with purpose group and home block.
Protocol: E6_PROTOCOL.md. Workers are spawned (GDAL/pyproj + fork crashes on macOS)."""
import multiprocessing as mp, os, pickle, sys, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GC = os.path.join(HERE, "..", "gran_concepcion")
sys.path.insert(0, HERE); sys.path.insert(0, GC); sys.path.insert(0, os.path.join(HERE, "..", "codigo", "bluebikes"))
LAMBDAS = (-1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
THETAS = (1.0, 2.0)
MU = 0.16
SHP = os.path.expanduser("~/Documents/santiago_synthetic_population_v2/data/osm/raw/chile-250101-free-shp")
OUT = os.path.join(HERE, "data_e6b"); CTX = {}


def _init(path):
    CTX.update(pickle.load(open(path, "rb")))


def task(spec):
    from rsp_stable import log_zh_stable
    from run_osm import dist_sp
    fam, th, lam = spec
    G, nodes, g = CTX["G"], CTX["nodes"], CTX["g"]
    cost = G.L * np.exp(-lam * g)
    if fam == "pi":
        C = -log_zh_stable(G.r, G.c, cost, G.n, nodes, th) / th
    else:
        C = dist_sp((G.r, G.c, cost + MU), nodes, G.n)
    np.save(os.path.join(OUT, f"C_{fam}_{th}_{lam}.npy"), C.astype(np.float32))
    return spec


def main():
    import h3, pandas as pd
    from dataclasses import replace
    from scipy.spatial import cKDTree
    import run_eod as E
    import green
    t0 = time.time(); os.makedirs(OUT, exist_ok=True)
    v, cells, n_all = E.preparar("a pie")
    cid = {c: k for k, c in enumerate(cells)}; nc = len(cells)
    lat, lng = np.array([h3.cell_to_latlng(c) for c in cells]).T
    G = E.construir(E.leer_vias(os.path.join(SHP, "gis_osm_roads_free_1.shp"), E.BBOX), "a pie")
    T, U, info = green.read_shp_green(SHP, E.BBOX, E.km)
    g0, gt0, gp0 = green.edge_green(G.xy, G.r, G.c, T, U)
    w = G.L
    desc = {**info, "edges": len(G.r), "km_weighted_mean_g": float((w * g0).sum() / w.sum()), "km_share_g_gt_0.5": float((w * (g0 > .5)).sum() / w.sum()),
            "corr_tree_poly": float(np.corrcoef(gt0, gp0)[0, 1]),
            "mean_g_by_kind": {k: float((w[G.kind == k] * g0[G.kind == k]).sum() / w[G.kind == k].sum()) for k in np.unique(G.kind)}}
    S = E.km(lat, lng); d, j = cKDTree(G.xy).query(S, k=4)
    R, C, L = [], [], []
    for s in range(nc):
        for q in range(4):
            if q == 0 or d[s, q] <= 0.15:
                u, wv, l = G.n + s, int(j[s, q]), max(float(d[s, q]), 1e-3); R += [u, wv]; C += [wv, u]; L += [l, l]
    G2 = replace(G, lat=np.r_[G.lat, lat], lng=np.r_[G.lng, lng], xy=np.r_[G.xy, S], r=np.r_[G.r, R], c=np.r_[G.c, C], L=np.r_[G.L, L],
                 kind=np.r_[G.kind, ["conector"] * len(R)], bridge=np.r_[G.bridge, [False] * len(R)])
    g = np.r_[g0, np.zeros(len(R))]
    nodes = G2.n - nc + np.arange(nc)
    # destination-cell greenness (control D1): 300 random points within 0.17 km of the centroid
    rng = np.random.default_rng(0)
    ang = rng.uniform(0, 2 * np.pi, (nc, 300)); rad = 0.17 * np.sqrt(rng.uniform(0, 1, (nc, 300)))
    P = np.stack([S[:, 0, None] + rad * np.cos(ang), S[:, 1, None] + rad * np.sin(ang)], -1).reshape(-1, 2)
    import shapely; shapely.prepare(U)
    inp = shapely.contains_xy(U, P[:, 0], P[:, 1]); nt = cKDTree(T).query(P, distance_upper_bound=green.TREE_R)[0] < np.inf
    gcell = (inp | nt).reshape(nc, 300).mean(1)
    # purpose groups, home block (home = modal destination of purpose-7 trips; else origin of the household's first trip)
    grp = np.where(v.proposito.isin([6, 9, 13]), "leisure", np.where(v.proposito.isin([1, 2, 12]), "work", "other"))
    v = v.assign(grp=grp, leisure13=(v.proposito == 13).values)
    home = {}
    h7 = v[v.proposito == 7].groupby("hogar").apply(lambda x: (x.dlat.round(4).mode().iloc[0], x.dlng.round(4).mode().iloc[0]))
    first = v.sort_values(["hogar", "persona", "viaje"]).groupby("hogar").first()
    hxy = {h: (first.loc[h, "olat"], first.loc[h, "olng"]) for h in first.index}
    hxy.update(h7.to_dict())
    hk = np.array([hxy[h] for h in v.hogar]); hb = np.floor(E.km(hk[:, 0], hk[:, 1]) / 2.0).astype(int)
    _, blk = np.unique(hb, axis=0, return_inverse=True)
    ub = np.unique(blk); perm = np.random.default_rng(2015).permutation(len(ub)); fa = set(ub[perm[: len(ub) // 2]])
    trips = pd.DataFrame({"o": v.oc.map(cid).values, "d": v.dc.map(cid).values, "grp": v.grp.values, "leisure13": v.leisure13.values,
                          "proposito": v.proposito.values, "hogar": v.hogar.values, "block": blk.ravel(), "foldA": [b in fa for b in blk.ravel()]})
    trips.to_parquet(os.path.join(OUT, "trips.parquet"))
    np.save(os.path.join(OUT, "gcell.npy"), gcell)
    desc.update(cells=nc, trips=len(trips), blocks=int(len(ub)), by_group=trips.grp.value_counts().to_dict(), leisure13=int(trips.leisure13.sum()),
                gcell_mean=float(gcell.mean()), gcell_q75=float(np.quantile(gcell, .75)))
    import json; json.dump(desc, open(os.path.join(HERE, "layer_concepcion.json"), "w"), indent=1, default=float); print(json.dumps(desc, indent=1, default=float), flush=True)
    path = os.path.join(tempfile.mkdtemp(), "ctx.pkl"); pickle.dump({"G": G2, "nodes": nodes, "g": g}, open(path, "wb"))
    specs = [("pi", th, lam) for th in THETAS for lam in LAMBDAS] + [("sp", 0, lam) for lam in LAMBDAS]
    if os.environ.get("NEW_THETAS"):
        specs = [("pi", float(th), lam) for th in os.environ["NEW_THETAS"].split(",") for lam in LAMBDAS]
    with mp.get_context("spawn").Pool(4, initializer=_init, initargs=(path,)) as pool:
        for s in pool.imap_unordered(task, specs): print("done", s, f"{time.time()-t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
