"""Timing of each distance model on the same OSM network (single process, July 2026 stations)."""
import json, sys, time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
import bluebikes_model as bm, run_osm as R
from osm_network import load_osm
from rsp_stable import log_zh_stable

G = load_osm("data/osm.osm.gz")
tr, te = bm.load_trips("202607"), bm.load_trips("202608")
st = bm.stations(tr, te); st = st.loc[sorted(set(tr.start_station_id) & set(te.start_station_id))]
H, nodes, _ = R.attach_stations(G, st)
deg = np.bincount(H.r, minlength=H.n)
def clock(f, reps=3):
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return round(float(np.median(ts)), 3)
def naive(th):
    w = np.exp(-np.log(deg[H.r]) - th * H.L)
    W = sp.csr_matrix((w, (H.r, H.c)), shape=(H.n, H.n))
    lu = splu((sp.identity(H.n, format="csc") - W).tocsc())
    un = np.unique(nodes); E = np.zeros((H.n, len(un))); E[un, np.arange(len(un))] = 1
    return lu.solve(E)[nodes]
out = {"stations": len(st), "nodes": int(H.n),
       "Euclidean": clock(lambda: bm.dist_euclid(st)),
       "SP (Dijkstra, all station pairs)": clock(lambda: R.dist_sp(H.net(), nodes, H.n)),
       "SP + log-degree penalty": clock(lambda: R.dist_sp((H.r, H.c, H.L + 0.0078 * np.log(deg[H.r])), nodes, H.n))}
for th in (16.0, 32.0, 64.0, 128.0, 256.0):
    out[f"PI old, naive solve (theta={th:g})"] = clock(lambda: naive(th), 2)
    out[f"PI stable (theta={th:g})"] = clock(lambda: log_zh_stable(H.r, H.c, H.L, H.n, nodes, th), 2)
print(json.dumps(out, indent=1)); json.dump(out, open("timing.json", "w"), indent=1)
