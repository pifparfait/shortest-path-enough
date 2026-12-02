"""e9_lib.py - exact local policy of the path-integral (RSP) model: precompute, exact expected flows, vectorised route sampling.
Policy for destination d:  pi(u->v) = W_uv z_d(v) / z_d(u),  W_uv = deg(u)^-1 exp(-theta L_uv),  z_d = (I-W)^-1 e_d, absorbed at d.
Stored as lz[u, d] = log z_d(u) (float32), so that pi = W exp(lz(v) - lz(u)) is stable for any theta."""
import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu

NEG = -1e4


class Net:
    def __init__(self, G, theta):
        self.n = G.n; self.theta = theta
        self.r = np.asarray(G.r); self.c = np.asarray(G.c); self.L = np.asarray(G.L, float)
        o = np.argsort(self.r, kind="stable"); self.r, self.c, self.L = self.r[o], self.c[o], self.L[o]
        self.deg = np.bincount(self.r, minlength=self.n)
        self.lw = -np.log(self.deg[self.r])
        self.W = np.exp(self.lw - theta * self.L)
        self.ptr = np.r_[0, np.cumsum(self.deg)]
        self.dmax = int(self.deg.max())
        # padded edge-id table (n, dmax), -1 pad
        self.EID = np.full((self.n, self.dmax), -1, np.int64)
        k = np.arange(len(self.r)) - self.ptr[self.r]
        self.EID[self.r, k] = np.arange(len(self.r))
        self.lat = np.asarray(G.lat); self.lng = np.asarray(G.lng)

    def Wmat(self, w=None):
        return sp.csr_matrix((self.W if w is None else w, (self.r, self.c)), shape=(self.n, self.n))


def exact_flows_dest(lu, wd, zt, d, s, net):
    """expected edge flows and node occupancy for destination d, demand s (mass starting at nodes), absorbing d."""
    ok = zt > 0
    rr = np.where(ok, s / np.where(ok, zt, 1.0), 0.0)
    y0 = lu.solve(rr, trans="T")
    e = np.zeros(net.n); e[d] = 1.0
    u = lu.solve(e, trans="T")
    y = y0 - (y0[d] / u[d]) * u; y[~ok] = 0.0; y[d] = 0.0
    fe = y[net.r] * wd * zt[net.c]
    return fe, y * zt


def precompute(net, nodes, demand_fn, mode_label, log, shifted, chunk=128):
    """Returns lz (n, nd) float32, F (nd, nd) impedance = -log(Z_od/Z_dd)/theta, expected edge flows, node occupancy.
    demand_fn(j) -> vector s over nodes (length n) for destination j.  shifted: per-destination potential shift (needed at large theta)."""
    n, th = net.n, net.theta; nd = len(nodes)
    lz = np.full((n, nd), NEG, np.float32); F = np.empty((nd, nd))
    fe = np.zeros(len(net.r)); occ = np.zeros(n); t_flow = 0.0
    W = net.Wmat(); I = sp.identity(n, format="csc")
    if not shifted:
        lu = splu((I - W).tocsc()); t0 = time.time()
        for s0 in range(0, nd, chunk):
            js = np.arange(s0, min(s0 + chunk, nd))
            E = np.zeros((n, len(js))); E[nodes[js], np.arange(len(js))] = 1.0
            Z = lu.solve(E); del E
            for k, j in enumerate(js):
                z = Z[:, k]; pos = z > 0
                lzc = np.full(n, NEG); lzc[pos] = np.log(z[pos]); lz[:, j] = lzc
                F[:, j] = -(lzc[nodes] - lzc[nodes[j]]) / th
                t1 = time.time()
                f, x = exact_flows_dest(lu, net.W, z, nodes[j], demand_fn(j), net); fe += f; occ += x; t_flow += time.time() - t1
            log(f"[{mode_label}] z columns {js[-1]+1}/{nd}")
    else:
        # per-destination shift, LU per destination
        cmin = {}
        for j in range(nd):
            d = nodes[j]
            if j == 0:
                key = net.r.astype(np.int64) * n + net.c; o = np.argsort(key, kind="stable"); ks = key[o]
                first = np.r_[True, ks[1:] != ks[:-1]]; idx = np.where(first)[0]
                Lmin = np.minimum.reduceat(net.L[o], idx)
                MT = sp.csr_matrix((Lmin, (net.c[o][idx], net.r[o][idx])), shape=(n, n))   # transpose
            phi = dijkstra(MT, directed=True, indices=d)
            inf = ~np.isfinite(phi); phis = np.where(inf, 0.0, phi)
            red = net.L + phis[net.c] - phis[net.r]
            wd = np.exp(net.lw - th * np.maximum(red, 0.0)); wd[inf[net.r] | inf[net.c]] = 0.0
            lu = splu((I - net.Wmat(wd)).tocsc())
            e = np.zeros(n); e[d] = 1.0; zt = lu.solve(e); zt[inf] = 0.0
            pos = zt > 0; lzc = np.full(n, NEG); lzc[pos] = np.log(zt[pos]) - th * phis[pos]; lz[:, j] = lzc
            F[:, j] = -(lzc[nodes] - lzc[d]) / th
            t1 = time.time(); f, x = exact_flows_dest(lu, wd, zt, d, demand_fn(j), net); fe += f; occ += x; t_flow += time.time() - t1
            if j % 100 == 0: log(f"[{mode_label}] shifted destination {j+1}/{nd}")
    return lz, F, fe, occ, t_flow


def sample_routes(net, lz, nodes, o_cell, d_cell, rng, chunk=50000, maxsteps=20000):
    """vectorised sampling of node paths. returns edge visit counts, node visit counts, steps, failed."""
    ne = len(net.r); ecount = np.zeros(ne); ncount = np.zeros(net.n); steps = 0; failed = 0; nsteps_total = 0
    for s0 in range(0, len(o_cell), chunk):
        pos = nodes[o_cell[s0:s0 + chunk]].copy(); dc = d_cell[s0:s0 + chunk].copy(); dn = nodes[dc]
        ok = lz[pos, dc] > -1e3; failed += int((~ok).sum()); pos, dc, dn = pos[ok], dc[ok], dn[ok]
        for t in range(maxsteps):
            if len(pos) == 0: break
            nsteps_total += len(pos)
            ncount += np.bincount(pos, minlength=net.n)
            eid = net.EID[pos]; valid = eid >= 0; e0 = np.where(valid, eid, 0)
            nb = net.c[e0]; w = np.where(valid, net.W[e0], 0.0)
            lu_ = lz[pos, dc].astype(np.float64)
            p = w * np.exp(lz[nb, dc[:, None]].astype(np.float64) - lu_[:, None])
            cs = np.cumsum(p, axis=1); tot = cs[:, -1]
            good = tot > 0
            u = rng.random(len(pos)) * tot
            k = np.minimum((cs < u[:, None]).sum(1), net.dmax - 1)
            k = np.where(valid[np.arange(len(pos)), k], k, valid.sum(1) - 1)
            ee = e0[np.arange(len(pos)), k]
            ecount += np.bincount(ee[good], minlength=ne)
            newpos = nb[np.arange(len(pos)), k]
            keep = good & (newpos != dn)
            failed += int((~good).sum())
            pos, dc, dn = newpos[keep], dc[keep], dn[keep]
        else:
            failed += len(pos)
        steps = max(steps, t + 1)
    return ecount, ncount, nsteps_total, failed
