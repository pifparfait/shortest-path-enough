"""
e7_mecanismo_pie.py — E7: where does the walking path-integral (PI) gain over penalised shortest paths come from?
Reuses run_eod_robust.py: same partition, destination model, graph. Refits only the three selected models
(PI theta=2, SP+lambda*log deg lambda=1/16, SP+mu per intersection mu=0.16 km), then decomposes the test
log-likelihood difference per trip by (a) shortest-path distance bin, (b) origin-cell connectivity terciles,
(c) terciles of PI path multiplicity theta*(C_sp - C_pi). Bootstrap over origin cells (same seed, 1000 draws).
    python e7_mecanismo_pie.py <roads shapefile>
"""
import json, os, sys
import numpy as np
import run_eod as E
import run_eod_robust as R
from run_osm import dist_sp
from rsp_stable import log_zh_stable
from dataclasses import replace
import h3
from scipy.spatial import cKDTree

modo = "a pie"; shp = sys.argv[1]
spec = json.load(open(os.path.join(E.HERE, "res_eod_robust_a_pie.json")))["models"]
TH = spec["PI (stable F)"]["param"]; LAM = spec["SP + log-degree penalty (free)"]["param"]; MU = spec["SP + per-intersection cost (free)"]["param"]
v, cells, _ = E.preparar(modo)
cid = {c: k for k, c in enumerate(cells)}; nc = len(cells)
lat, lng = np.array([h3.cell_to_latlng(c) for c in cells]).T
G = E.construir(E.leer_vias(shp, E.BBOX), modo)
S = E.km(lat, lng); d, j = cKDTree(G.xy).query(S, k=4)
Rr, Cc_, L = [], [], []
for s in range(nc):
    for q in range(4):
        if q == 0 or d[s, q] <= 0.15:
            u, w, l = G.n + s, int(j[s, q]), max(float(d[s, q]), 1e-3)
            Rr += [u, w]; Cc_ += [w, u]; L += [l, l]
n0 = G.n
G = replace(G, lat=np.r_[G.lat, lat], lng=np.r_[G.lng, lng], xy=np.r_[G.xy, S], r=np.r_[G.r, Rr],
            c=np.r_[G.c, Cc_], L=np.r_[G.L, L], kind=np.r_[G.kind, ["conector"] * len(Rr)],
            bridge=np.r_[G.bridge, [False] * len(Rr)])
nodes = G.n - nc + np.arange(nc)
def counts(df):
    T = np.zeros((nc, nc)); np.add.at(T, (df.oc.map(cid).values, df.dc.map(cid).values), 1); return T
Ttr, Tte = counts(v[v.ajuste]), counts(v[~v.ajuste])
a, _, _ = log_zh_stable(G.r, G.c, G.L, G.n, nodes, TH, return_stats=True)
Cpi = -a / TH
Csp = dist_sp(G.net(), nodes, G.n)
deg = np.bincount(G.r, minlength=G.n)
Cld = dist_sp((G.r, G.c, G.L + LAM * np.log(deg[G.r])), nodes, G.n)
Cst = dist_sp((G.r, G.c, G.L + MU), nodes, G.n)
logP = {}
for k, C in [("PI", Cpi), ("SP+logdeg", Cld), ("SP+step", Cst)]:
    ll, _, b, A, Cc = E.best({None: C}, Ttr)
    logP[k] = np.log(np.maximum(E.probs(Cc, A, b), 1e-300))
    print(k, "beta", b, "test ll/trip", (Tte * logP[k]).sum() / Tte.sum(), flush=True)
mult = TH * (Csp - Cpi)  # log effective number of (weighted) paths
# connectivity of origin cells: network nodes within 1 km and mean degree of those nodes
tree = cKDTree(G.xy[:n0]); real_deg = deg[:n0]
nn = np.array([len(x) for x in tree.query_ball_point(S, 1.0)])
md = np.array([real_deg[x].mean() if len(x) else 0 for x in tree.query_ball_point(S, 1.0)])
# effective routes at origin: mean multiplicity over its test trips
Nt = Tte.sum(1); has = Nt > 0
with np.errstate(invalid="ignore", divide="ignore"):
    mo = (Tte * mult).sum(1) / Nt
bins = [0, 1, 2, 3, 5, np.inf]; blab = ["0–1 km", "1–2 km", "2–3 km", "3–5 km", ">5 km"]
Dbin = np.digitize(Csp, bins[1:-1])
rng = np.random.default_rng(0); idx = [rng.integers(0, nc, nc) for _ in range(1000)]
out = {"theta": TH, "lambda": LAM, "mu": MU}

def decompose(grp_of_origin_trip, labels, rival):
    """grp: nc x nc integer group per OD pair (or per origin broadcast). returns table with CI."""
    dll = Tte * (logP["PI"] - logP[rival])
    res = {}
    for g, lab in enumerate(labels):
        m = (grp_of_origin_trip == g)
        s = (dll * m).sum(1); n = (Tte * m).sum(1)
        if n.sum() == 0: continue
        boot = [s[i].sum() / n[i].sum() for i in idx if n[i].sum() > 0]
        res[lab] = {"trips": int(n.sum()), "gain": float(s.sum() / n.sum()),
                    "CI95": [float(x) for x in np.percentile(boot, [2.5, 97.5])]}
    return res

def terc(x, mask):
    q = np.quantile(x[mask], [1/3, 2/3]); return np.digitize(x, q)
tl = ["T1 (low)", "T2", "T3 (high)"]
gd = Dbin
g_nodes = np.broadcast_to(terc(nn, has)[:, None], (nc, nc))
g_deg = np.broadcast_to(terc(md, has)[:, None], (nc, nc))
mm = np.where(np.isfinite(mult) & (Tte > 0), mult, np.nan)
q = np.nanquantile(mm[Tte > 0], [1/3, 2/3]); g_mult = np.where(np.isfinite(mult), np.digitize(mult, q), 0)
g_mo = np.broadcast_to(terc(np.nan_to_num(mo), has)[:, None], (nc, nc))
for rival in ("SP+logdeg", "SP+step"):
    out[rival] = {"distance": decompose(gd, blab, rival), "nodes_1km": decompose(g_nodes, tl, rival),
                  "mean_degree_1km": decompose(g_deg, tl, rival), "PI_multiplicity_pair": decompose(g_mult, tl, rival),
                  "PI_multiplicity_origin": decompose(g_mo, tl, rival)}
out["cuts"] = {"nodes_1km": [float(x) for x in np.quantile(nn[has], [1/3, 2/3])],
               "mean_degree_1km": [float(x) for x in np.quantile(md[has], [1/3, 2/3])],
               "mult_pair": [float(x) for x in q]}
# correlation of connectivity with distance mix and mean multiplicity by distance bin
out["mult_by_dist"] = {lab: float((Tte * mult * (Dbin == g)).sum() / max((Tte * (Dbin == g)).sum(), 1)) for g, lab in enumerate(blab)}
out["corr_origin_nodes_vs_mult"] = float(np.corrcoef(np.log(nn[has] + 1), mo[has])[0, 1])
json.dump(out, open(os.path.join(E.HERE, "res_e7_mecanismo_pie.json"), "w"), indent=2, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
