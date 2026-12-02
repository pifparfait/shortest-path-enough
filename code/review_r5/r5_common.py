"""r5_common.py - rebuilds the E9 Concepcion model (same code path as agents_scale/run_e9.py) and caches nets + log z (policy) to disk.
Used by E1 (route cycles) and E2 (computational baselines). No LLM / API calls. One core."""
import json, os, pickle, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); FEY = os.path.join(HERE, "..")
sys.path[:0] = [os.path.join(FEY, "gran_concepcion"), os.path.join(FEY, "codigo", "bluebikes"), os.path.join(FEY, "agents_scale")]
os.environ.setdefault("E2_TMP", "/tmp/e9_tmp")
CACHE = os.environ.get("R5_CACHE", os.path.join(HERE, "r5cache"))
os.makedirs(CACHE, exist_ok=True)
SHP = os.environ.get("CONC_ROADS_SHP", "gis_osm_roads_free_1.shp")   # OSM roads shapefile of the Concepcion/Chile extract (Geofabrik); set CONC_ROADS_SHP
THETA = {"a pie": 1.0, "bici": 32.0, "auto": 1.0}
NPY = ["e2_a_pie_pi_1.0", "e2_bici_pi_32.0", "e2_auto_pi_1.0"]
EN_ = {"a pie": "walk", "bici": "bike", "auto": "car"}

def _read_shp(shp, bbox, columns=None):
    """pure-python replacement for pyogrio.read_dataframe (pyogrio is not installed in .venv_hABM): polylines + dbf attrs, envelope-intersects-bbox filter"""
    import struct, pandas as pd
    from shapely.geometry import LineString, MultiLineString
    base = shp[:-4]; fields = []
    with open(base + ".dbf", "rb") as f:
        h = f.read(32); nrec = struct.unpack("<I", h[4:8])[0]; hl, rl = struct.unpack("<HH", h[8:12])
        off = 1
        while True:
            fd = f.read(32)
            if fd[0] == 0x0D: break
            name = fd[:11].split(b"\x00")[0].decode(); ln = fd[16]; fields.append((name, off, ln)); off += ln
        f.seek(hl); raw = f.read(rl * nrec)
    want = {c: [x for x in fields if x[0] == c][0] for c in ["fclass", "oneway", "bridge"]}
    xmin, ymin, xmax, ymax = bbox; rows = {"fclass": [], "oneway": [], "bridge": []}; geoms = []
    with open(shp, "rb") as f:
        f.seek(100); i = 0
        while True:
            rh = f.read(8)
            if len(rh) < 8: break
            clen = struct.unpack(">i", rh[4:])[0] * 2; body = f.read(clen)
            st = struct.unpack("<i", body[:4])[0]
            if st == 3:
                bx0, by0, bx1, by1 = struct.unpack("<4d", body[4:36])
                if not (bx1 < xmin or bx0 > xmax or by1 < ymin or by0 > ymax):
                    npart, npt = struct.unpack("<2i", body[36:44])
                    parts = list(struct.unpack(f"<{npart}i", body[44:44 + 4 * npart])) + [npt]
                    pts = np.frombuffer(body, "<f8", count=2 * npt, offset=44 + 4 * npart).reshape(npt, 2)
                    rec = raw[i * rl:(i + 1) * rl]
                    for k in range(npart):
                        if parts[k + 1] - parts[k] >= 2:   # multi-part records are split into one row per part
                            geoms.append(LineString(pts[parts[k]:parts[k + 1]]))
                            for c, (nm, o, ln) in want.items(): rows[c].append(rec[o:o + ln].decode("utf8", "ignore").strip())
            i += 1
    df = pd.DataFrame(rows); df["geometry"] = pd.Series(geoms, dtype=object).values
    return df

def model():
    """returns dict with cells, q, Pj (o,d,m), and M (run_eod_e2 module)"""
    import h3
    from scipy.special import logsumexp
    import run_eod_e2 as M
    v, cells, _ = M.prep(); nc = len(cells)
    tr, te, chosen, prof = pickle.load(open(os.path.join(M.E.HERE, "e2_stage1.pkl"), "rb"))
    Ttr = [tr[m] for m in M.MODES]; Dj = sum(T.sum(0) for T in Ttr) + M.E.ALPHA
    th = np.array(json.load(open(os.path.join(M.E.HERE, "res_eod_e2.json")))["models"]["PI/nested"]["theta"])
    Cs = [np.where(np.isfinite(C), C, 1e3) for C in (np.load(os.path.join(M.E.HERE, "data", n + ".npy")).astype(float) for n in NPY)]
    ll, A = M.conc_ll(th, Cs, Ttr, Dj, None)
    asc = np.array([0.0, th[0], th[1]]); beta = th[2:5]; mu = th[5]
    V = np.stack([asc[k] - beta[k] * Cs[k] for k in range(3)]); S = logsumexp(V, axis=0)
    Ld = np.log(A)[None, :] + mu * S; np.fill_diagonal(Ld, -np.inf)
    Pd = np.exp(Ld - logsumexp(Ld, axis=1)[:, None]); Pm = np.exp(V - S[None])
    Pj = np.stack([Pd * Pm[k] for k in range(3)], axis=2)
    cid = {c: k for k, c in enumerate(cells)}
    q = np.bincount(v.oc.map(cid).values, minlength=nc).astype(float); q /= q.sum()
    return dict(M=M, cells=cells, cid=cid, q=q, Pj=Pj, Cs=Cs, theta=th, h3=h3)

def draw_decisions(q, Pj, N, seed):
    rng = np.random.default_rng(seed); nc = len(q)
    cum = np.cumsum(Pj.reshape(nc, -1), axis=1); cum /= cum[:, -1:]
    orig = rng.choice(nc, size=N, p=q); dm = np.empty(N, np.int64)
    for o in np.unique(orig):
        idx = np.where(orig == o)[0]; dm[idx] = np.minimum(np.searchsorted(cum[o], rng.random(len(idx))), cum.shape[1] - 1)
    return orig, dm // 3, dm % 3

def build_and_cache(log=print):
    """builds the three networks, computes policy lz (time recorded), saves everything in CACHE"""
    import e9_lib as L
    X = model(); M = X["M"]; stats = {}
    M.E.leer_vias = lambda shp, bbox: _read_shp(shp, bbox)
    for mi, m in enumerate(M.MODES):
        t0 = time.time(); G, nodes = M.build_graph(m, X["cells"], SHP); tg = time.time() - t0
        net = L.Net(G, THETA[m]); n = net.n
        dem = lambda j, n=n: np.zeros(n)
        t0 = time.time()
        lz, F, fe, occ, t_flow = L.precompute(net, nodes, dem, EN_[m], log, shifted=(m == "bici"))
        tp = time.time() - t0
        np.savez(os.path.join(CACHE, f"net_{EN_[m]}.npz"), r=net.r, c=net.c, L=net.L, n=n, nodes=nodes, lat=net.lat, lng=net.lng, theta=THETA[m])
        np.save(os.path.join(CACHE, f"lz_{EN_[m]}.npy"), lz)
        stats[EN_[m]] = dict(nodes=int(n), edges=int(len(net.r)), build_graph_s=tg, precompute_s_with_zero_demand_flows=tp, flows_s=t_flow)
        log(m, stats[EN_[m]])
    np.savez(os.path.join(CACHE, "model.npz"), q=X["q"], Pj=X["Pj"])
    json.dump(stats, open(os.path.join(CACHE, "build_stats.json"), "w"), indent=1)
    return stats

def load_net(mode):
    import e9_lib as L
    d = np.load(os.path.join(CACHE, f"net_{mode}.npz"))
    class G: pass
    g = G(); g.n = int(d["n"]); g.r = d["r"]; g.c = d["c"]; g.L = d["L"]; g.lat = d["lat"]; g.lng = d["lng"]
    return L.Net(g, float(d["theta"])), d["nodes"]

if __name__ == "__main__":
    t = time.time(); build_and_cache(lambda *a: print(f"[{time.time()-t:5.0f}s]", *a, flush=True))
