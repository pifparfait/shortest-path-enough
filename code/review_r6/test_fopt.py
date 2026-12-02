"""Unit test of fopt.py and of the path integral on a small enumerable graph: F_opt and F_theta are compared with explicit sums over enumerated paths.
python test_fopt.py"""
import itertools, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "codigo", "bluebikes"))
from fopt import fopt_matrix
from rsp_stable import log_zh_stable
# directed graph with ties and a parallel edge: nodes 0..5; edges (u, v, cost)
E = [(0, 1, 1.0), (0, 2, 1.0), (1, 3, 1.0), (2, 3, 1.0), (0, 3, 2.0), (3, 4, 1.0), (3, 4, 1.0), (4, 5, 1.0), (3, 5, 2.0), (1, 2, 0.5), (2, 1, 0.5), (4, 0, 3.0), (5, 3, 1.0), (1, 0, 1.0)]
r = np.array([e[0] for e in E]); c = np.array([e[1] for e in E]); L = np.array([e[2] for e in E], float); n = 6
deg = np.bincount(r, minlength=n); out = {u: [(k, e[1], e[2]) for k, e in enumerate(E) if e[0] == u] for u in range(n)}
def paths(o, d, maxlen):
    """all edge sequences from o to d with first arrival at d (d is absorbing), up to maxlen edges: returns list of (cost, logPref)"""
    res = []
    stack = [(o, 0.0, 0.0, 0)]
    while stack:
        u, cost, lp, k = stack.pop()
        if u == d and k > 0: res.append((cost, lp)); continue
        if k >= maxlen: continue
        for (_, v, cu) in out[u]: stack.append((v, cost + cu, lp - math.log(deg[u]), k + 1))
    return res
nodes = np.arange(n); worst_opt = worst_th = 0.0
for theta in (6.0, 12.0, 24.0):
    Fopt = fopt_matrix(r, c, L, n, nodes, theta)
    lz = log_zh_stable(r, c, L, n, nodes, theta)                      # log Z_h = log Z(o,d) - log Z(d,d)
    Fth = -lz / theta
    for o_ in range(n):
        for d_ in range(n):
            if o_ == d_: continue
            P = paths(o_, d_, 13)
            cs = min(p[0] for p in P); lp_star = math.log(sum(math.exp(p[1]) for p in P if abs(p[0] - cs) <= 1e-9 * max(cs, 1)))
            f_opt = cs - lp_star / theta
            lw = np.array([-theta * p[0] + p[1] for p in P]); m = lw.max(); f_th = -(m + math.log(np.exp(lw - m).sum())) / theta     # explicit path sum (truncated at 13 edges)
            worst_opt = max(worst_opt, abs(Fopt[o_, d_] - f_opt)); worst_th = max(worst_th, abs(Fth[o_, d_] - f_th))
            assert abs(Fopt[o_, d_] - f_opt) < 1e-9, (theta, o_, d_, Fopt[o_, d_], f_opt)
            assert abs(Fth[o_, d_] - f_th) < 1e-6, (theta, o_, d_, Fth[o_, d_], f_th)
    assert np.all(np.isfinite(Fopt[~np.eye(n, dtype=bool)]))
    # Proposition 2 limit: F_theta - F_opt = O(1/theta) and decreases with theta
    print(f"theta={theta}: max |F_opt - enumerated| {worst_opt:.2e}, max |F_theta - enumerated path sum| {worst_th:.2e}, max |F_theta - F_opt| {np.abs(Fth - Fopt)[~np.eye(n, dtype=bool)].max():.4f}")
print("OK")
