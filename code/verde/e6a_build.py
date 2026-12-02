"""e6a_build.py - routes + per-route log-likelihood matrices for every (lambda, eps|theta) cell. Protocol: E6_PROTOCOL.md.
    python e6a_build.py <config>   config: primary | untyped | trees | polys | perm<seed>   -> data_e6a_<config>.npz"""
import glob, os, pickle, sys, time, re
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "rutas")); sys.path.insert(0, os.path.join(HERE, "..", "codigo", "bluebikes"))
import r2_gps as R
from osm_network import load_osm
from geo import km

LAMBDAS = (-1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
THETAS = R.THETAS
EPS = R.EPS
TYPED = {"ciclovía": 0.8, "arterial": 1.0, "peatonal": 1.5, "contrasentido": 2.0}


def load_routes(G):
    cache = os.path.join(HERE, "routes_boston.pkl")
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    tree = cKDTree(G.xy); M = sp.csr_matrix((G.L, (G.r, G.c)), shape=(G.n, G.n)); mcache = {}
    routes, fid = [], []
    files = sorted(glob.glob(os.path.join(HERE, "..", "rutas", "data", "gps_boston", "**", "p*.gpx"), recursive=True))
    import datetime as dt
    for k, f in enumerate(files):
        segs = []
        raw = open(f, "rb").read()
        for trk in raw.split(b"<trk>")[1:]:
            for seg in trk.split(b"<trkseg>")[1:]:
                pts = R.PT.findall(seg)
                if len(pts) < 10: continue
                lat = np.array([float(a) for a, _, _ in pts]); lng = np.array([float(b) for _, b, _ in pts])
                t = np.array([dt.datetime.fromisoformat(c.decode().replace("Z", "+00:00")).timestamp() for _, _, c in pts])
                segs.append((lat, lng, t))
        for xy, v, dist in R.cortar(segs, km):
            if not (R.VEL["bici"][0] <= v <= R.VEL["bici"][1]): continue
            for r in R.emparejar(xy, tree, M, mcache):
                if len(r) >= 11 and sum(M[a, b] for a, b in zip(r[:-1], r[1:])) >= 0.5:
                    routes.append(r); fid.append(k)
    out = (routes, np.array(fid))
    pickle.dump(out, open(cache, "wb")); return out


def main(config):
    t0 = time.time()
    G = load_osm(os.path.join(HERE, "..", "codigo", "bluebikes", "data", "osm.osm.gz"))
    routes, fid = load_routes(G)
    gz = np.load(os.path.join(HERE, "data_boston_green.npz"))
    g = gz["g"]
    if config == "trees": g = gz["gt"]
    if config == "polys": g = gz["gp"]
    if config.startswith("wc"):        # Amendment 4: ESA WorldCover tree cover (class 10); "wc" = real, "wcshift<seed>" = layer displaced 2-5 km
        import rasterio, rasterio.windows as W
        from geo import KX, KY, LAT0, LNG0
        off = np.zeros(2)
        if config != "wc":
            rng = np.random.default_rng(1700 + int(config[7:])); ang = rng.uniform(0, 2 * np.pi); dist = rng.uniform(2.0, 5.0); off = np.array([dist * np.cos(ang), dist * np.sin(ang)])
        a_, b_ = G.xy[G.r], G.xy[G.c]; d_ = np.hypot(*(b_ - a_).T); n_ = np.maximum(1, np.ceil(d_ / 0.010).astype(int))
        e_ = np.repeat(np.arange(len(G.r)), n_); k_ = np.arange(n_.sum()) - np.repeat(np.cumsum(n_) - n_, n_); f_ = (k_ + 0.5) / n_[e_]
        P_ = a_[e_] + f_[:, None] * (b_ - a_)[e_] + off
        with rasterio.open(os.path.join(HERE, "data_worldcover", "ESA_WorldCover_10m_2021_v200_N42W072_Map.tif")) as ds:
            win = W.from_bounds(-71.4, 42.2, -70.8, 42.5, ds.transform).round_offsets().round_lengths(); arr = ds.read(1, window=win); tr_ = ds.window_transform(win)
        lo = P_[:, 0] / KX + LNG0; la = P_[:, 1] / KY + LAT0
        col = np.floor((lo - tr_.c) / tr_.a).astype(int); row_ = np.floor((la - tr_.f) / tr_.e).astype(int)
        inb = (row_ >= 0) & (row_ < arr.shape[0]) & (col >= 0) & (col < arr.shape[1]); hit = np.zeros(len(P_), bool); hit[inb] = arr[row_[inb], col[inb]] == 10
        g = np.bincount(e_, weights=hit.astype(float), minlength=len(G.r)) / np.bincount(e_, minlength=len(G.r))
    if config.startswith("shift"):     # POST-HOC placebo (Amendment 3): whole green layer displaced by a random 2-5 km vector
        import green
        rng = np.random.default_rng(700 + int(config[5:])); ang = rng.uniform(0, 2 * np.pi); dist = rng.uniform(2.0, 5.0)
        T_, U_, _ = green.read_osm_green(os.path.join(HERE, "..", "codigo", "bluebikes", "data", "osm.osm.gz"), km)
        g = green.edge_green(G.xy + np.array([dist * np.cos(ang), dist * np.sin(ang)]), G.r, G.c, T_, U_)[0]
    if config.startswith("perm"):      # placebo: permute g among edges of the same kind within 500 m blocks (undirected pair shared)
        rng = np.random.default_rng(int(config[4:]))
        mid = (G.xy[G.r] + G.xy[G.c]) / 2
        key = [tuple(x) for x in zip(np.floor(mid[:, 0] / 0.5).astype(int), np.floor(mid[:, 1] / 0.5).astype(int), G.kind)]
        gg = g.copy(); groups = {}
        for i, k in enumerate(key): groups.setdefault(k, []).append(i)
        for idx in groups.values():
            idx = np.array(idx); gg[idx] = g[rng.permutation(idx)]
        g = gg
    mult = np.ones(G.n) if False else None
    m = np.array([TYPED.get(k, 1.0) for k in G.kind]) if config != "untyped" else np.ones(len(G.kind))
    dests = [r[-1] for r in routes]
    n = G.n; nR = len(routes)
    # flat steps
    sr = np.concatenate([[i] * (len(r) - 1) for i, r in enumerate(routes)]).astype(int)
    a = np.concatenate([r[:-1] for r in routes]); b = np.concatenate([r[1:] for r in routes])
    dd = np.concatenate([[d] * (len(r) - 1) for r, d in zip(routes, dests)])
    M0 = sp.csr_matrix((G.L, (G.r, G.c)), shape=(n, n))
    sl = np.asarray(M0[a, b]).ravel()
    cum = np.zeros(len(sr)); tot = np.zeros(nR)
    for i in range(nR): pass
    starts = np.r_[0, np.cumsum(np.bincount(sr, minlength=nR))]
    for i in range(nR):
        s = slice(starts[i], starts[i + 1]); c_ = np.cumsum(sl[s]); cum[s] = c_ - sl[s]; tot[i] = c_[-1]
    mid = (cum >= 0.2) & (tot[sr] - (cum + sl) >= 0.2)
    ud = np.unique(dests); col = {d: k for k, d in enumerate(ud)}; kcol = np.array([col[d] for d in dd])
    deg = np.bincount(G.r, minlength=n)
    # endpoint green-adjacency (50 m of a green polygon) for control C1
    import green
    Tr, U, _ = green.read_osm_green(os.path.join(HERE, "..", "codigo", "bluebikes", "data", "osm.osm.gz"), km) if config == "primary" else (None, None, None)
    out = {"sr": sr, "mid": mid, "fid": fid, "nR": nR, "start_xy": G.xy[[r[0] for r in routes]], "end_xy": G.xy[[r[-1] for r in routes]]}
    if config == "primary":
        import shapely
        shapely.prepare(U)
        near = lambda P: shapely.dwithin(shapely.points(P[:, 0], P[:, 1]), U, 0.05)
        out["endgreen"] = near(out["start_xy"]) | near(out["end_xy"])
        out["circuity"] = np.array([sum(M0[x, y] for x, y in zip(r[:-1], r[1:])) for r in routes])
        D = dijkstra(sp.csr_matrix((G.L, (G.c, G.r)), shape=(n, n)), indices=ud).T
        out["sp_len"] = np.array([D[r[0], col[r[-1]]] for r in routes])
        out["route_len"] = out["circuity"].copy()
        out["green_share"] = np.array([np.sum(sl[starts[i]:starts[i+1]] * 0 ) for i in range(nR)])
        gmap = sp.csr_matrix((g, (G.r, G.c)), shape=(n, n))
        gs = np.asarray(gmap[a, b]).ravel()
        out["green_share"] = np.bincount(sr, weights=sl * gs, minlength=nR) / np.maximum(tot, 1e-9)
    adj_idx = None
    LLsp = np.zeros((len(LAMBDAS), len(EPS), nR)); LLsp_mid = np.zeros_like(LLsp)
    LLpi = np.zeros((len(LAMBDAS), len(THETAS), nR)); LLpi_mid = np.zeros_like(LLpi)
    for li, lam in enumerate(LAMBDAS):
        cost = G.L * m * np.exp(-lam * g)
        # SP + detour
        MT = sp.csr_matrix((cost, (G.c, G.r)), shape=(n, n)); D = dijkstra(MT, indices=ud).T
        adj = sp.csr_matrix((cost, (G.r, G.c)), shape=(n, n))
        on = np.zeros(len(sr), bool); ns = np.ones(len(sr))
        for k in range(len(sr)):
            i, j, dcol = a[k], b[k], kcol[k]
            row = adj.indices[adj.indptr[i]:adj.indptr[i + 1]]; c_ = adj.data[adj.indptr[i]:adj.indptr[i + 1]]
            best = np.isclose(c_ + D[row, dcol], D[i, dcol], rtol=1e-9, atol=1e-9)
            on[k] = j in set(row[best]); ns[k] = max(best.sum(), 1)
        dg = deg[a]
        for ei, e in enumerate(EPS):
            lp = np.log(np.maximum(np.where(on, (1 - e) / ns, 0) + e / dg, 1e-300))
            LLsp[li, ei] = np.bincount(sr, weights=lp, minlength=nR); LLsp_mid[li, ei] = np.bincount(sr, weights=lp * mid, minlength=nR)
        # path integral
        for ti, th in enumerate(THETAS):
            w = np.exp(-np.log(deg[G.r]) - th * cost)
            W = sp.csr_matrix((w, (G.r, G.c)), shape=(n, n))
            lu = splu((sp.identity(n, format="csc") - W).tocsc())
            E = np.zeros((n, len(ud))); E[ud, np.arange(len(ud))] = 1
            Z = lu.solve(E)
            p = np.asarray(W[a, b]).ravel() * Z[b, kcol] / np.maximum(Z[a, kcol], 1e-300)
            lp = np.log(np.maximum(p, 1e-300))
            LLpi[li, ti] = np.bincount(sr, weights=lp, minlength=nR); LLpi_mid[li, ti] = np.bincount(sr, weights=lp * mid, minlength=nR)
        print(f"[{config}] lambda {lam}: {time.time()-t0:.0f} s", flush=True)
    out.update(LLsp=LLsp, LLsp_mid=LLsp_mid, LLpi=LLpi, LLpi_mid=LLpi_mid, nsteps=np.bincount(sr, minlength=nR),
               nsteps_mid=np.bincount(sr, weights=mid, minlength=nR))
    np.savez(os.path.join(HERE, f"data_e6a_{config}.npz"), **out)
    print("done", config, nR, "routes", time.time() - t0, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
