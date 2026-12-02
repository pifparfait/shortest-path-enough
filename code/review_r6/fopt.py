"""fopt.py: exact optimal-route comparator of Proposition 2.
For every destination node d: c*(u,d) = shortest-path cost (Dijkstra on the reversed graph) and p*(u,d) = total reference probability of ALL shortest paths from u to d,
p*(d,d) = 1, p*(u,d) = sum over edges u->v lying on the shortest-path DAG (c(u,v) + c*(v) <= c*(u) (1 + tol)) of P_ref(u->v) p*(v,d), with P_ref(u->v) = 1/outdeg(u) per edge
(parallel edges are separate edges, as in the path integral). Solved exactly as a sparse triangular system. F_opt(u,d) = c*(u,d) - log p*(u,d) / theta.
The path integral is F_theta(u,d) = -log Z_h(u,d)/theta with Z_h(u,d) = Z(u,d)/Z(d,d) = total weight of the paths that end on FIRST arrival at d, so that
F_theta -> F_opt as theta -> infinity (Proposition 2) and F_opt is its exact large-theta limit apart from the O(1/theta) terms of near-optimal paths."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve_triangular

TOL = 1e-9


def fopt_matrix(r, c, L, n, nodes, theta, tol=TOL, return_parts=False, progress=None):
    """F_opt for all (origin, destination) pairs in `nodes` (array of node ids); also returns c* and log p* when return_parts."""
    r = np.asarray(r); c = np.asarray(c); L = np.asarray(L, float); nodes = np.asarray(nodes)
    deg = np.bincount(r, minlength=n).astype(float); pref = 1.0 / deg[r]
    key = r.astype(np.int64) * n + c; o = np.argsort(key, kind="stable"); ks = key[o]; first = np.r_[True, ks[1:] != ks[:-1]]; idx = np.where(first)[0]
    Lmin = np.minimum.reduceat(L[o], idx); MT = sp.csr_matrix((Lmin, (c[o][idx], r[o][idx])), shape=(n, n))      # reversed graph with the cheapest parallel edge
    nd = len(nodes); Cs = np.full((nd, nd), np.inf); LP = np.full((nd, nd), -np.inf)
    for j, d in enumerate(nodes):
        cs = dijkstra(MT, directed=True, indices=int(d))                                            # c*(u, d) for all u
        fin = np.isfinite(cs[r]) & np.isfinite(cs[c])
        on = fin & (L + cs[c] <= cs[r] * (1.0 + tol) + 1e-12) & (r != d)                             # edge u->v on the shortest-path DAG towards d
        ee = np.where(on)[0]
        order = np.argsort(cs, kind="stable"); rank = np.empty(n, np.int64); rank[order] = np.arange(n)
        # P_dag[rank(u), rank(v)] = P_ref(u->v): strictly lower triangular (c*(v) < c*(u), ties impossible for L>0)
        Pm = sp.csr_matrix((pref[ee], (rank[r[ee]], rank[c[ee]])), shape=(n, n))
        e = np.zeros(n); e[rank[d]] = 1.0
        p = spsolve_triangular((sp.identity(n, format="csr") - Pm).tocsr(), e, lower=True)             # (I - P_dag) p = e_d
        pp = p[rank]                                                                                  # back to node order
        Cs[:, j] = cs[nodes]; LP[:, j] = np.log(np.where(pp[nodes] > 0, pp[nodes], np.nan))
        if progress and j % progress == 0: print(f"  fopt destination {j+1}/{nd}", flush=True)
    F = Cs - LP / theta
    return (F, Cs, LP) if return_parts else F
