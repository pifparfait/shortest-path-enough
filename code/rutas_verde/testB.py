"""testB.py - do people detour when green/blue is cheaply available? Protocol: PROTOCOL.md section 4.
    python testB.py        -> results/testB.json"""
import json
import os
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import City, RUNS, CACHE  # noqa: E402

LAMBDAS = (0.5, 1.0, 2.0, 4.0)
BUDGETS = (0.10, 0.20)
LOW = 0.2
MIN_CAND = 30
SEED = 2015


class Net:
    """edge-indexed graph used for green-seeking shortest paths."""
    def __init__(self, cs):
        z = cs.z; self.r, self.c, self.L = z["edge_r"], z["edge_c"], cs.L
        n = len(z["node_xy"]); nE = len(self.L)
        self.A = sp.csr_matrix((self.L.copy(), (self.r, self.c)), shape=(n, n))
        assert (self.A.indices == self.c).all()
        self.EI = sp.csr_matrix((np.arange(nE) + 1, (self.r, self.c)), shape=(n, n))
        self.cyc = (cs.kind == "ciclovía")

    def route(self, cost, o, d, lim):
        self.A.data = cost
        D, P = dijkstra(self.A, indices=o, return_predecessors=True, limit=lim)
        if not np.isfinite(D[d]):
            return None
        nodes = [d]
        while nodes[-1] != o:
            nodes.append(int(P[nodes[-1]]))
        nodes = nodes[::-1]
        return np.asarray(self.EI[nodes[:-1], nodes[1:]]).ravel() - 1


def trip_table(cs, frac):
    """per commute-type trip: SP exposure, obs exposure, lengths, nodes, controls, under exposure fraction `frac` (per edge)."""
    ex = cs.route_sum(cs.L * frac)
    sp_rows = np.where(cs.sp)[0]; ob_rows = np.where(cs.obs)[0]
    assert len(sp_rows) == cs.T and len(ob_rows) == cs.T
    o = cs.z["edge_r"][cs.edges[cs.ptr[sp_rows]]]; d = cs.z["edge_c"][cs.edges[cs.ptr[sp_rows + 1] - 1]]
    return dict(E_sp=ex[sp_rows], E_obs=ex[ob_rows], L_sp=cs.len[sp_rows], L_obs=cs.len[ob_rows], o=o, d=d,
                cyc_sp=cs.cyc[sp_rows], art_sp=cs.art[sp_rows], sp_rows=sp_rows)


def gains(net, tt, frac, trips_idx):
    """available gain G_X (km of exposure) and cycleway km gained, for the listed trips."""
    G = {X: np.zeros(len(trips_idx)) for X in BUDGETS}; CY = {X: np.zeros(len(trips_idx)) for X in BUDGETS}
    for k, t in enumerate(trips_idx):
        Lsp, Esp = tt["L_sp"][t], tt["E_sp"][t]
        for lam in LAMBDAS:
            e = net.route(net.L * np.exp(-lam * frac), tt["o"][t], tt["d"][t], Lsp * 1.0001)
            if e is None:
                continue
            Le, Ee = net.L[e].sum(), (net.L[e] * frac[e]).sum()
            for X in BUDGETS:
                if Le <= (1 + X) * Lsp + 1e-9 and Ee - Esp > G[X][k]:
                    G[X][k] = Ee - Esp; CY[X][k] = net.L[e][net.cyc[e]].sum() - tt["cyc_sp"][t]
    return G, CY


def ols_cluster(y, X, cl):
    n, k = X.shape
    XtXi = np.linalg.pinv(X.T @ X)
    b = XtXi @ X.T @ y
    u = y - X @ b
    cls = np.unique(cl)
    meat = np.zeros((k, k))
    for c in cls:
        s = X[cl == c].T @ u[cl == c]; meat += np.outer(s, s)
    g = len(cls)
    V = XtXi @ meat @ XtXi * g / max(g - 1, 1) * (n - 1) / max(n - k, 1)
    return b, np.sqrt(np.diag(V))


def analyze(cs, frac, net, boot=0, perm=0, seed=SEED, exclude=None):
    tt = trip_table(cs, frac)
    share_sp = tt["E_sp"] / tt["L_sp"]
    ok = ~cs.sinu & (share_sp < LOW)
    if exclude is not None:
        ok &= ~exclude
    cand = np.where(ok)[0]
    if len(cand) < MIN_CAND:
        return dict(candidates=int(len(cand)), note=f"fewer than {MIN_CAND} candidate trips: not estimated", _arrays=None)
    G, CY = gains(net, tt, frac, cand)
    d = tt["L_obs"][cand] / tt["L_sp"][cand] - 1
    dE = tt["E_obs"][cand] - tt["E_sp"][cand]
    ctrl = np.column_stack([np.log(tt["L_sp"][cand]), tt["cyc_sp"][cand] / tt["L_sp"][cand], tt["art_sp"][cand] / tt["L_sp"][cand]])
    cl = cs.fid[cand]
    out = dict(candidates=int(len(cand)), share_sp_low_threshold=LOW)
    rng = np.random.default_rng(seed)
    for X in BUDGETS:
        g = G[X]
        Xd = np.column_stack([np.ones(len(cand)), g, ctrl, CY[X]])
        b, se = ols_cluster(d, Xd, cl)
        bt, set_ = ols_cluster(dE, np.column_stack([np.ones(len(cand)), g, ctrl, CY[X]]), cl)
        r = dict(share_with_gain=float(np.mean(g > 0)), mean_gain_km=float(g.mean()), mean_gain_km_among_positive=float(g[g > 0].mean()) if (g > 0).any() else 0.0,
                 b_detour=float(b[1]), se_detour=float(se[1]), b_takeup=float(bt[1]), se_takeup=float(set_[1]),
                 mean_detour=float(d.mean()), mean_obs_gain_km=float(dE.mean()))
        if boot:
            files = np.unique(cl); by = [np.where(cl == f)[0] for f in files]
            bb, bt2 = [], []
            for _ in range(boot):
                ii = np.concatenate([by[k] for k in rng.integers(0, len(files), len(files))])
                Xi = np.column_stack([np.ones(len(ii)), g[ii], ctrl[ii], CY[X][ii]])
                bb.append(np.linalg.lstsq(Xi, d[ii], rcond=None)[0][1]); bt2.append(np.linalg.lstsq(Xi, dE[ii], rcond=None)[0][1])
            r["b_detour_CI"] = [float(x) for x in np.percentile(bb, [2.5, 97.5])]; r["b_takeup_CI"] = [float(x) for x in np.percentile(bt2, [2.5, 97.5])]
        if perm:
            dec = np.digitize(tt["L_sp"][cand], np.quantile(tt["L_sp"][cand], np.linspace(0.1, 0.9, 9)))
            pb = []
            for _ in range(perm):
                gp = g.copy(); cp = CY[X].copy()
                for q in np.unique(dec):
                    ix = np.where(dec == q)[0]; pi = rng.permutation(ix); gp[ix] = g[pi]; cp[ix] = CY[X][pi]
                pb.append(np.linalg.lstsq(np.column_stack([np.ones(len(cand)), gp, ctrl, cp]), d, rcond=None)[0][1])
            pb = np.array(pb)
            r["perm_placebo"] = dict(reps=perm, real=float(b[1]), p_upper=float(np.mean(pb >= b[1])), pct=float(100 * np.mean(pb < b[1])),
                                      placebo_mean=float(pb.mean()), placebo_sd=float(pb.std()))
        out[f"X{int(100*X)}"] = r
    out["_arrays"] = dict(G=G, d=d, dE=dE)
    return out


if __name__ == "__main__":
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"), exist_ok=True)
    res = []
    for city, mode in RUNS:
        cs = City(city, mode); net = Net(cs)
        for name, sel in (("commute", None), ("commute_no_charles", True)) if city == "boston" else (("commute", None),):
            excl = (cs.charles >= 0.5) if sel else None
            o = analyze(cs, cs.frac["any_50"], net, boot=500, perm=1000, exclude=excl)
            o.pop("_arrays"); o.update(city=city, mode=mode, sample=name)
            res.append(o)
            print(city, mode, name, json.dumps({k: v for k, v in o.items() if k.startswith("X") or k == "candidates"}), flush=True)
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "testB.json"), "w"), indent=1)
