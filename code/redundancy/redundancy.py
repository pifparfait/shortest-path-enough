"""redundancy.py — network redundancy measures R1-R3 (see REDUNDANCY_PROTOCOL.md). No choice model is run.

  python feynman/redundancy/redundancy.py <city> <roads.shp | roads.json> <lng0,lat0> <minlng,minlat,maxlng,maxlat> [modes=walk,bike,car]

Networks are built with feynman/twin_cities/red_tc.construir (same code as E2B/E2C; Concepción's red_concepcion.construir is identical in logic).
Writes feynman/redundancy/res_redundancy_<city>.json. Only aggregates are written.
"""
import json, os, sys, time
import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra, connected_components
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "twin_cities"))
import red_tc

SEED, NPAIRS, DMIN, DMAX, TOL = 2015, 400, 0.5, 5.0, 1.10
MODEMAP = {"walk": "a pie", "bike": "bici", "car": "auto"}


def load_roads(path, bbox):
    if path.endswith(".json"):  # Overpass export (Andorra)
        import pandas as pd
        from shapely.geometry import LineString
        rows = []
        for e in json.load(open(path))["elements"]:
            g = e.get("geometry"); t = e["tags"]
            if not g or len(g) < 2: continue
            ow = t.get("oneway", "no"); ow = "F" if ow in ("yes", "true", "1") else "T" if ow == "-1" else "B"
            rows.append((LineString([(p["lon"], p["lat"]) for p in g]), t["highway"], ow, "T" if t.get("bridge") not in (None, "no") else "F"))
        return pd.DataFrame(rows, columns=["geometry", "fclass", "oneway", "bridge"])
    return red_tc.leer_vias(path, bbox)


def measures(G, rng, mask=None):  # mask: optional bool array over nodes; pairs need both ends inside (NYC protocol)
    n = G.n
    km = lambda lat, lng: np.column_stack([(lng - red_tc.LNG0) * red_tc.KX, (lat - red_tc.LAT0) * red_tc.KY])
    xy = km(G.lat, G.lng)
    # R1: undirected simple graph
    a, b = np.minimum(G.r, G.c), np.maximum(G.r, G.c); keep = a != b
    und = np.unique(np.column_stack([a[keep], b[keep]]), axis=0); E = len(und)
    deg = np.bincount(und.ravel(), minlength=n)
    alpha = (E - n + 1) / (2 * n - 5)
    out = dict(nodes=int(n), undirected_edges=int(E), alpha=float(alpha), dead_end_share=float((deg == 1).mean()),
               mean_degree=float(2 * E / n))
    # sampled OD pairs, Euclid 0.5-5 km, within the network
    tree = cKDTree(xy); pairs = []
    if mask is None: o = rng.choice(n, size=NPAIRS * 3, replace=False if n > NPAIRS * 3 else True)
    else:
        pool = np.flatnonzero(mask); o = rng.choice(pool, size=NPAIRS * 3, replace=False if len(pool) > NPAIRS * 3 else True)
    for i in o:
        cand = np.array(tree.query_ball_point(xy[i], DMAX)); 
        if len(cand) == 0: continue
        d = np.hypot(*(xy[cand] - xy[i]).T); cand = cand[(d >= DMIN) & (d <= DMAX)]
        if mask is not None: cand = cand[mask[cand]]
        if len(cand): pairs.append((i, rng.choice(cand)))
        if len(pairs) == NPAIRS: break
    # parallel edges: take the minimum
    order = np.lexsort((G.L, G.c, G.r)); r, c, L = G.r[order], G.c[order], G.L[order]
    first = np.r_[True, (r[1:] != r[:-1]) | (c[1:] != c[:-1])]
    M = sp.csr_matrix((L[first], (r[first], c[first])), shape=(n, n))
    circ, ratio, ok = [], [], 0
    for s, t in pairs:
        lim = 3.0 * np.hypot(*(xy[s] - xy[t]))
        d, pred = dijkstra(M, indices=s, return_predecessors=True, limit=lim)
        if not np.isfinite(d[t]): continue
        circ.append(d[t] / np.hypot(*(xy[s] - xy[t])))
        path = [t]
        while path[-1] != s: path.append(pred[path[-1]])
        M2 = M.copy()
        for u, v in zip(path[1:], path[:-1]):   # edge u->v (and reverse for non-car handled by also blocking v->u)
            for p, q in ((u, v), (v, u)):
                k = np.searchsorted(M2.indices[M2.indptr[p]:M2.indptr[p + 1]], q)
                lo = M2.indptr[p]
                if k < M2.indptr[p + 1] - lo and M2.indices[lo + k] == q: M2.data[lo + k] = 1e9
        d2 = dijkstra(M2, indices=s, limit=d[t] * 3.0)
        ratio.append(d2[t] / d[t] if np.isfinite(d2[t]) and d2[t] < 1e8 else np.inf)
    ratio = np.array(ratio)
    out.update(n_pairs=len(circ), circuity_median=float(np.median(circ)),
               R3_share_alt_within_10pct=float((ratio <= TOL).mean()), alt_ratio_median=float(np.median(ratio)),
               no_alt_share=float(np.isinf(ratio).mean()))
    return out


def main(city, path, ll, bb, modes):
    red_tc.LNG0, red_tc.LAT0 = map(float, ll.split(",")); red_tc.KX = 111.32 * np.cos(np.radians(red_tc.LAT0))
    bbox = tuple(map(float, bb.split(","))); df = load_roads(path, bbox); res = {"city": city, "bbox": bbox, "seed": SEED}
    for m in modes:
        t0 = time.time(); G = red_tc.construir(df, MODEMAP[m]); rng = np.random.default_rng(SEED)
        res[m] = measures(G, rng); res[m]["seconds"] = round(time.time() - t0, 1); print(city, m, res[m], flush=True)
    json.dump(res, open(os.path.join(HERE, f"res_redundancy_{city}.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], (sys.argv[5] if len(sys.argv) > 5 else "walk,bike,car").split(","))
