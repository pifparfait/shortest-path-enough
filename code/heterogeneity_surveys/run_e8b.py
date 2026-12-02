"""run_e8b.py - E8 part B (see E8_PROTOCOLO.md): theta profile by purpose, single mode (walk / car), PI impedance.
Same cells, split, network, stable F and destination model as barrido/eod_sweep.py (Concepcion) and E2B stage 1 (Twin Cities).
For every theta and beta on the grid and for datasets pooled / work-study / other: train ll, test ll, and test ll summed per test household.
    python run_e8b.py conc|tc  "a pie"|auto  [integer]     (third arg: integer-octave theta grid)
"""
import os, pickle, sys, time
import multiprocessing as mp
import numpy as np
import e8_data as D
HERE = D.HERE
SHP_C = os.path.expanduser("~/Documents/santiago_synthetic_population_v2/data/osm/raw/chile-250101-free-shp/gis_osm_roads_free_1.shp")
SHP_T = os.path.join(D.TCD, "data", "osm", "gis_osm_roads_free_1.shp")
BE = np.geomspace(1e-3, 100.0, 61)
ALPHA = 0.5
CTX = {}


def _init(path): CTX.update(pickle.load(open(path, "rb")))


def ipf_ll(C, Ttr, Pi, Pj_te, hh_te, nhh, betas):
    """for each beta: train ll/trip, test ll/trip and test ll per household (sum). Ttr dense counts; test trips as index arrays."""
    nb = len(betas); tr = np.zeros(nb); te = np.zeros(nb); hh = np.zeros((nb, nhh))
    Oi = Ttr.sum(1); Dj = Ttr.sum(0) + ALPHA; (to, td) = np.nonzero(Ttr); tw = Ttr[to, td]
    for k, b in enumerate(betas):
        K = np.exp(-b * C); np.fill_diagonal(K, 0); A = Dj.copy()
        with np.errstate(all="ignore"):
            for _ in range(200):
                pred = A * (K.T @ (Oi / np.maximum(K @ A, 1e-300)))
                A = A * Dj / np.maximum(pred, 1e-300)
            Z = (K * A[None]).sum(1)
            lp = lambda o, d: np.log(np.maximum(K[o, d] * A[d] / np.maximum(Z[o], 1e-300), 1e-300))
            tr[k] = (tw * lp(to, td)).sum() / Ttr.sum()
            l = lp(Pi, Pj_te); te[k] = l.mean(); hh[k] = np.bincount(hh_te, weights=l, minlength=nhh)
    return tr, te, hh


def task(th):
    G, nodes, nc = CTX["G"], CTX["nodes"], CTX["nc"]
    if CTX["backend"] == "conc":
        from rsp_stable import log_zh_stable
        C = -log_zh_stable(G.r, G.c, G.L, G.n, nodes, th) / th
    else:
        import e2b_lib as L
        C = -L.log_zh_chunked(G.r, G.c, G.L, G.n, nodes, th) / th
    C = np.where(np.isfinite(C), C, 1e3); t0 = time.time(); out = {}
    for name, (Ttr, Pi, Pj, hh, nhh) in CTX["sets"].items():
        out[name] = ipf_ll(C, Ttr, Pi, Pj, hh, nhh, BE)
    return th, out


def build(city, modo):
    """returns (G, nodes, nc, sets, meta)"""
    import h3
    from dataclasses import replace
    from scipy.spatial import cKDTree
    if city == "conc":
        import run_eod as E
        v, cells, _ = E.preparar(modo); v = v.reset_index(drop=True); backend = "conc"
        lat, lng = np.array([h3.cell_to_latlng(c) for c in cells]).T
        v["purpose2"] = np.where(v.proposito.astype(int).isin([1, 2, 3, 4]), "work/study", "other")
        G = E.construir(E.leer_vias(SHP_C, E.BBOX), modo); S = E.km(lat, lng)
    else:
        sys.path[:0] = [D.TCD]
        import red_tc as RT
        v = D.load("tc")[0]; v = v[v.modo == modo].reset_index(drop=True); backend = "tc"
        z = __import__("pandas").read_parquet(os.path.join(D.TCD, "data", "zonas.parquet")).set_index("GEOID")
        cells = sorted(set(D.load("tc")[0].oc) | set(D.load("tc")[0].dc)); lat, lng = z.loc[cells].lat.values, z.loc[cells].lng.values
        BBOX = (-93.778, 44.775, -92.974, 45.257)
        G = RT.construir(RT.leer_vias(SHP_T, BBOX), modo); S = RT.km(lat, lng)
    nc = len(cells); cid = {c: k for k, c in enumerate(cells)}
    v["o"] = v.oc.map(cid).values; v["d"] = v.dc.map(cid).values
    dd, j = cKDTree(G.xy).query(S, k=4); R, C, Ll = [], [], []
    for s in range(nc):
        for q in range(4):
            if q == 0 or dd[s, q] <= 0.15:
                u, w, l = G.n + s, int(j[s, q]), max(float(dd[s, q]), 1e-3); R += [u, w]; C += [w, u]; Ll += [l, l]
    G = replace(G, lat=np.r_[G.lat, lat], lng=np.r_[G.lng, lng], xy=np.r_[G.xy, S], r=np.r_[G.r, R], c=np.r_[G.c, C], L=np.r_[G.L, Ll],
                kind=np.r_[G.kind, ["conector"] * len(R)], bridge=np.r_[G.bridge, [False] * len(R)])
    nodes = G.n - nc + np.arange(nc)
    te = v[~v.ajuste]; hh_u, hh_te = np.unique(te.hogar.values, return_inverse=True)
    sets = {}
    for name, sel in (("pool", np.ones(len(v), bool)), ("work/study", (v.purpose2 == "work/study").values), ("other", (v.purpose2 == "other").values)):
        t = v[sel & v.ajuste.values]; T = np.zeros((nc, nc)); np.add.at(T, (t.o.values, t.d.values), 1)
        tsel = sel[~v.ajuste.values]
        # test trips of this set; household index over ALL test households (global), others get weight 0 automatically
        sets[name] = (T, te.o.values[tsel], te.d.values[tsel], hh_te[tsel], len(hh_u))
    meta = {"nc": nc, "n_train": {k: int(s[0].sum()) for k, s in sets.items()}, "n_test": {k: len(s[1]) for k, s in sets.items()}, "n_test_hh": len(hh_u),
            "hh_test_per_trip_all": hh_te, "hh_counts": np.bincount(hh_te, minlength=len(hh_u)), "test_purpose": te.purpose2.values, "G_n": G.n}
    return G, nodes, nc, sets, meta, backend


def main(city, modo, integer=False):
    t0 = time.time()
    G, nodes, nc, sets, meta, backend = build(city, modo)
    print(f"[{city}/{modo}] {nc} cells, train {meta['n_train']}, test {meta['n_test']}, {G.n} nodes ({time.time()-t0:.0f}s)", flush=True)
    ks = np.arange(-12, 21, 2) if integer else np.arange(-12, 21)
    TH = 2.0 ** (ks / 2)
    import tempfile
    path = tempfile.NamedTemporaryFile(suffix=".pkl", delete=False).name
    pickle.dump(dict(G=G, nodes=nodes, nc=nc, sets=sets, backend=backend), open(path, "wb"))
    res = {}
    with mp.get_context("spawn").Pool(int(os.environ.get("PROCS", "6")), initializer=_init, initargs=(path,)) as pool:
        for th, out in pool.imap_unordered(task, list(TH[::-1])):
            res[th] = out
            print(f"[{city}/{modo}] theta {th:.4g} best train pool {out['pool'][0].max():.4f} ({time.time()-t0:.0f}s)", flush=True)
    names = list(sets)
    arr = {f"{k}_{n}": np.stack([res[t][n][i] for t in TH]) for n in names for i, k in enumerate(("train", "test", "hh"))}
    meta.pop("hh_test_per_trip_all")
    pickle.dump(dict(theta=TH, beta=BE, arrays=arr, meta=meta), open(os.path.join(HERE, "res", f"e8b_{city}_{modo.replace(' ', '_')}.pkl"), "wb"))
    print("done", time.time() - t0)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], len(sys.argv) > 3)
