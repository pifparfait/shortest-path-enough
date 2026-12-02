"""
rsp_stable.py — Numerically stable log Z_h for the directed path integral (RSP).

Problem fixed (review M1): the old code did  np.log(np.maximum(Z, 1e-300)).  Since Z(o,d) ≈ exp(-θ·Ĉ(o,d)),
every pair with θ·Ĉ > 690.8 was clamped to the same value, which capped F = -log Z / θ at 690.8/θ
(10.8 km at θ = 64, 5.4 km at θ = 128).

Fix: per-destination potential shift.  For destination d let φ(i) = shortest cost from i to d, and
D = diag(exp(θ·φ)).  Then  Z' = D Z D⁻¹ = (I − W')⁻¹  with
    W'_ij = P_ref(i→j)·exp(−θ·(c_ij + φ_j − φ_i)) ≤ P_ref(i→j),
because c_ij + φ_j − φ_i ≥ 0 (triangle inequality).  Z'[i, d] = exp(θ φ_i)·Z[i, d] is no longer
exponentially small, so  log Z[i, d] = log Z'[i, d] − θ·φ_i  is exact.

For speed, the cheap unshifted solve is done first; only destination columns with some Z < 1e-200 are
recomputed with the shift (one sparse factorisation per such destination).

The reference walk is P_ref(i→j) = deg⁺(i)^(−alpha); alpha = 1 is the original model.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu

TINY = 1e-200


def log_zh_stable(r, c, cost, n, nodes, theta, alpha=1.0, return_stats=False):
    """log Z_h[o, d] = log Z[o, d] − log Z[d, d] between the given `nodes` (array of node ids)."""
    r = np.asarray(r); c = np.asarray(c); cost = np.asarray(cost, dtype=float)
    deg = np.bincount(r, minlength=n)
    lw = -alpha * np.log(deg[r])
    W = sp.csr_matrix((np.exp(lw - theta * cost), (r, c)), shape=(n, n))
    lu = splu((sp.identity(n, format="csc") - W).tocsc())
    un = np.unique(nodes); u = {v: k for k, v in enumerate(un)}
    cols = np.array([u[v] for v in nodes])
    E = np.zeros((n, len(un))); E[un, np.arange(len(un))] = 1.0
    Zc = lu.solve(E)                                       # Zc[:, j] = Z[:, un[j]]
    Zst = Zc[nodes]                                        # rows = stations, cols = unique dest nodes
    underflow_naive = Zst < 1e-300                          # what the old clamp would have cut
    logZ = np.log(np.maximum(Zst, 1e-300))
    bad = np.where((Zst < TINY).any(axis=0))[0]
    if len(bad):
        M = sp.csr_matrix((cost, (r, c)), shape=(n, n))
        MT = M.T.tocsr()
        for j in bad:
            d = un[j]
            phi = dijkstra(MT, directed=True, indices=d)   # phi[i] = cost of the shortest path i → d
            wsh = np.exp(lw - theta * (cost + phi[c] - phi[r]))
            Ws = sp.csr_matrix((wsh, (r, c)), shape=(n, n))
            e = np.zeros(n); e[d] = 1.0
            z = splu((sp.identity(n, format="csc") - Ws).tocsc()).solve(e)
            logZ[:, j] = np.log(np.maximum(z[nodes], 1e-300)) - theta * phi[nodes]
            logZ[nodes == d, j] = np.log(z[d])             # the destination itself: phi = 0
    out = logZ[:, cols] - logZ[np.arange(len(nodes)), cols][None, :]
    if return_stats:
        return out, underflow_naive[:, cols], len(bad)
    return out
