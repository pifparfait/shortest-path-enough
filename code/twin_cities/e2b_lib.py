"""
e2b_lib.py — memory-chunked equivalents of rsp_stable.log_zh_stable and run_osm.dist_sp, plus the stage-1 worker task.

Why: the Twin Cities walk/bike networks have ~620k nodes and ~1,500 zones.  The original functions build dense
n × n_zones matrices (7.5 GB each), which does not fit when several workers run in parallel.  The mathematics is
identical (same LU solve, same potential-shift fallback for columns with Z < 1e-200); only the destination columns
are processed in chunks and only the zone rows are kept.  Checked against the originals in test_e2b_lib.py.
"""
import os

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu

CTX = {}
TINY = 1e-200
CHUNK = 64


def log_zh_chunked(r, c, cost, n, nodes, theta, alpha=1.0, chunk=CHUNK):
    r = np.asarray(r); c = np.asarray(c); cost = np.asarray(cost, dtype=float)
    deg = np.bincount(r, minlength=n)
    lw = -alpha * np.log(deg[r])
    W = sp.csr_matrix((np.exp(lw - theta * cost), (r, c)), shape=(n, n))
    lu = splu((sp.identity(n, format="csc") - W).tocsc())
    un = np.unique(nodes); u = {v: k for k, v in enumerate(un)}
    cols = np.array([u[v] for v in nodes])
    logZ = np.empty((len(nodes), len(un)))
    M = MT = None
    for s in range(0, len(un), chunk):
        idx = np.arange(s, min(s + chunk, len(un)))
        E = np.zeros((n, len(idx))); E[un[idx], np.arange(len(idx))] = 1.0
        Zst = lu.solve(E)[nodes]
        del E
        lz = np.log(np.maximum(Zst, 1e-300))
        for jj in np.where((Zst < TINY).any(axis=0))[0]:
            if M is None:
                M = sp.csr_matrix((cost, (r, c)), shape=(n, n)); MT = M.T.tocsr()
            j = idx[jj]; d = un[j]
            phi = dijkstra(MT, directed=True, indices=d)
            wsh = np.exp(lw - theta * (cost + phi[c] - phi[r]))
            Ws = sp.csr_matrix((wsh, (r, c)), shape=(n, n))
            e = np.zeros(n); e[d] = 1.0
            z = splu((sp.identity(n, format="csc") - Ws).tocsc()).solve(e)
            lz[:, jj] = np.log(np.maximum(z[nodes], 1e-300)) - theta * phi[nodes]
            lz[nodes == d, jj] = np.log(z[d])
        logZ[:, idx] = lz
    return logZ[:, cols] - logZ[np.arange(len(nodes)), cols][None, :]


def dist_sp_chunked(net, nodes, n, chunk=100):
    r, c, L = net
    M = sp.csr_matrix((L, (r, c)), shape=(n, n))
    un = np.unique(nodes); u = {v: k for k, v in enumerate(un)}
    out = np.empty((len(un), len(nodes)))
    for s in range(0, len(un), chunk):
        out[s:s + chunk] = dijkstra(M, directed=True, indices=un[s:s + chunk])[:, nodes]
    return out[[u[v] for v in nodes]]


# ------------------------------------------------------------ stage-1 worker (spawned)
def init(path):
    import pickle
    CTX.update(pickle.load(open(path, "rb")))


def task1(spec):
    import run_eod as E
    kind, p = spec
    G, nodes, Ttr, tmp = CTX["G"], CTX["nodes"], CTX["Ttr"], CTX["tmp"]
    if kind == "pi":
        C = -log_zh_chunked(G.r, G.c, G.L, G.n, nodes, p) / p
    elif kind == "sp":
        C = dist_sp_chunked(G.net(), nodes, G.n)
    elif kind == "sp_logdeg":
        deg = np.bincount(G.r, minlength=G.n)
        C = dist_sp_chunked((G.r, G.c, G.L + p * np.log(deg[G.r])), nodes, G.n)
    else:
        C = dist_sp_chunked((G.r, G.c, G.L + p), nodes, G.n)
    ll, _, b, _, _ = E.best({None: C}, Ttr)
    path = os.path.join(tmp, f"{CTX['modo'].replace(' ', '_')}_{kind}_{p}.npy")
    np.save(path, C.astype(np.float32))
    return spec, {"ll_fit": float(ll), "beta": float(b), "path": path}
