"""Check e2b_lib against the originals on a small random directed graph (incl. the potential-shift branch)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "codigo", "bluebikes")]
from rsp_stable import log_zh_stable
from run_osm import dist_sp
import e2b_lib as L

rng = np.random.default_rng(1); n = 600
r = np.repeat(np.arange(n), 4); c = (r + rng.integers(-5, 6, len(r))) % n
r = np.r_[r, np.arange(n), np.arange(n)]; c = np.r_[c, (np.arange(n) + 1) % n, (np.arange(n) - 1) % n]
m = r != c; r, c = r[m], c[m]; cost = rng.uniform(0.05, 0.5, len(r))
nodes = np.sort(rng.choice(n, 40, replace=False))
for th in (1.0, 8.0, 16.0):
    a = log_zh_stable(r, c, cost, n, nodes, th); b = L.log_zh_chunked(r, c, cost, n, nodes, th, chunk=7)
    print(th, np.nanmax(np.abs(a - b)))
a = dist_sp((r, c, cost), nodes, n); b = L.dist_sp_chunked((r, c, cost), nodes, n, chunk=7)
print("sp", np.nanmax(np.abs(np.where(np.isfinite(a), a, 0) - np.where(np.isfinite(b), b, 0))))
