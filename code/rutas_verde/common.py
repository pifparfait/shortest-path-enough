"""common.py - load build output, route features, trip samples, conditional logit. Protocol: PROTOCOL.md."""
import os
import pickle

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
RUNS = [("boston", "bike"), ("concepcion", "bike"), ("concepcion", "walk")]
LABEL = {("boston", "bike"): "Boston–Cambridge, bike", ("concepcion", "bike"): "Gran Concepción, bike", ("concepcion", "walk"): "Gran Concepción, walking"}
CTRL = ["cyc", "art", "ped", "contra", "nint", "ncross", "nturn"]


class City:
    def __init__(self, city, mode):
        self.city, self.mode = city, mode
        zz = np.load(os.path.join(CACHE, f"{city}_{mode}_build.npz"), allow_pickle=True); z = {k: zz[k] for k in zz.files}
        d = pickle.load(open(os.path.join(CACHE, f"{city}_{mode}_trips.pkl"), "rb"))
        self.z = z; self.trips = d["trips"]; self.stats = d["stats"]
        _, self.trip = np.unique(z["rt_trip"], return_inverse=True); self.obs = z["rt_obs"]; self.sp = z["rt_sp"]; self.ptr = z["rt_ptr"]; self.edges = z["rt_edges"]
        self.nR = len(self.trip); self.L = z["edge_L"]; self.kind = z["edge_kind"]
        self.keys = list(z["keys"]); self.frac = {k: z["edge_frac"][i] for i, k in enumerate(self.keys)}
        self.rid = np.repeat(np.arange(self.nR), np.diff(self.ptr))
        self._features()
        tt = [t for t in self.trips if t["t"] >= 0]
        self.T = len(tt)
        self.fid = np.array([t["fid"] for t in tt]); self.Lobs = np.array([t["L_obs"] for t in tt]); self.Lsp = np.array([t["L_sp"] for t in tt])
        self.charles = np.array([t["charles"] for t in tt])
        self.sinu = self.Lobs / self.Lsp > 2.0
        # a trip's rows are contiguous and ordered by trip
        self.row0 = np.searchsorted(self.trip, np.arange(self.T)); self.row1 = np.r_[self.row0[1:], self.nR]

    def route_sum(self, per_edge):
        return np.bincount(self.rid, weights=per_edge[self.edges], minlength=self.nR)

    def expo(self, key, frac=None):
        """route exposure in km for layer key like 'any_50'."""
        f = self.frac[key] if frac is None else frac
        return self.route_sum(self.L * f)

    def _features(self):
        L, kind, e = self.L, self.kind, self.edges
        z = self.z
        self.len = self.route_sum(L)
        for name, k in (("cyc", "ciclovía"), ("art", "arterial"), ("ped", "peatonal"), ("contra", "contrasentido")):
            self.__dict__[name] = self.route_sum(L * (kind == k))
        nedge = np.diff(self.ptr)
        self.nint = np.maximum(nedge - 1, 0).astype(float)
        r, c, xy = z["edge_r"], z["edge_c"], z["node_xy"]
        art_node = np.zeros(len(xy), bool); art_node[r[kind == "arterial"]] = True; art_node[c[kind == "arterial"]] = True
        e1, e2 = e[:-1], e[1:]
        same = self.rid[:-1] == self.rid[1:]
        v1 = xy[c[e1]] - xy[r[e1]]; v2 = xy[c[e2]] - xy[r[e2]]
        cos = (v1 * v2).sum(1) / np.maximum(np.hypot(*v1.T) * np.hypot(*v2.T), 1e-12)
        turn = same & (cos < np.cos(np.radians(45)))
        cross = same & (kind[e1] != "arterial") & (kind[e2] != "arterial") & art_node[c[e1]]
        self.nturn = np.bincount(self.rid[:-1][turn], minlength=self.nR).astype(float)
        self.ncross = np.bincount(self.rid[:-1][cross], minlength=self.nR).astype(float)
        # path-size factor within each trip's choice set
        nE = len(L)
        pair = np.unique(self.rid.astype(np.int64) * nE + e)           # unique (route, edge)
        pr, pe = pair // nE, pair % nE
        pt = self.trip[pr]
        key = pt.astype(np.int64) * nE + pe
        uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        self.lnps = np.log(np.bincount(pr, weights=L[pe] / np.maximum(self.len[pr], 1e-12) / cnt[inv], minlength=self.nR))

    def design(self, names, extra=None):
        cols = []
        for n in names:
            if extra is not None and n in extra:
                cols.append(extra[n])
            elif n == "len": cols.append(self.len)
            elif n == "lnps": cols.append(self.lnps)
            else: cols.append(getattr(self, n))
        return np.column_stack(cols)

    def sample(self, name):
        """boolean over trips (rows of the choice-set table are then selected with rows_of)."""
        ok = np.ones(self.T, bool)
        if name == "commute": return ~self.sinu
        if name == "commute_no_charles": return ~self.sinu & ~(self.charles >= 0.5)
        if name == "charles_only": return ~self.sinu & (self.charles >= 0.5)
        if name == "recreation": return self.sinu
        raise ValueError(name)

    def rows_of(self, tmask):
        idx = np.where(tmask)[0]
        rows = np.concatenate([np.arange(self.row0[t], self.row1[t]) for t in idx]) if len(idx) else np.array([], int)
        return rows, idx


# ---- conditional logit -------------------------------------------------------------------------------------
def _lse_groups(U, starts):
    m = np.maximum.reduceat(U, starts)
    n = np.diff(np.r_[starts, len(U)])
    ex = np.exp(U - np.repeat(m, n))
    s = np.add.reduceat(ex, starts)
    return m + np.log(s), ex / np.repeat(s, n), n


def fit(X, starts, y, ridge=1e-8, iters=60):
    """Conditional logit. X (n,k) rows grouped contiguously (group starts), y bool chosen. Returns dict(b, ll, cov, ok)."""
    sd = X.std(0); keep = sd > 1e-12
    Xk = X[:, keep] / sd[keep]
    k = Xk.shape[1]
    b = np.zeros(k)
    xc = np.add.reduceat(Xk * y[:, None], starts).sum(0)
    ll_old = -np.inf
    for it in range(iters):
        U = Xk @ b
        lse, P, n = _lse_groups(U, starts)
        ll = U[y].sum() - lse.sum()
        S = np.add.reduceat(P[:, None] * Xk, starts)
        g = xc - S.sum(0)
        H = Xk.T @ (P[:, None] * Xk) - S.T @ S + ridge * np.eye(k)
        step = np.linalg.solve(H, g)
        t = 1.0
        while True:
            bn = b + t * step
            Un = Xk @ bn; lsen, _, _ = _lse_groups(Un, starts)
            lln = Un[y].sum() - lsen.sum()
            if lln >= ll - 1e-10 or t < 1e-4:
                break
            t /= 2
        b = bn
        if abs(lln - ll) < 1e-9:
            ll = lln; break
        ll = lln
    U = Xk @ b; lse, P, n = _lse_groups(U, starts); ll = U[y].sum() - lse.sum()
    S = np.add.reduceat(P[:, None] * Xk, starts)
    H = Xk.T @ (P[:, None] * Xk) - S.T @ S + ridge * np.eye(k)
    full = np.zeros(len(sd)); full[keep] = b / sd[keep]
    cov = np.full((len(sd), len(sd)), np.nan)
    ci = np.linalg.inv(H) / np.outer(sd[keep], sd[keep])
    cov[np.ix_(keep, keep)] = ci
    return dict(b=full, ll=float(ll), cov=cov, keep=keep)


def prep(cs, tmask):
    rows, idx = cs.rows_of(tmask)
    t_local = np.searchsorted(idx, cs.trip[rows])
    starts = np.r_[0, np.where(np.diff(t_local) != 0)[0] + 1]
    return rows, idx, starts, cs.obs[rows]


def tripwise_ll(X, b, starts, y):
    U = X @ b
    lse, _, _ = _lse_groups(U, starts)
    return np.add.reduceat(np.where(y, U, 0.0), starts) - lse


def resample_rows(starts, nrow, draw):
    """row indices for trips `draw` (indices into groups) and the new group starts."""
    ends = np.r_[starts[1:], nrow]
    lens = (ends - starts)[draw]
    st = starts[draw]
    new_starts = np.r_[0, np.cumsum(lens)[:-1]]
    rows = np.repeat(st - new_starts, lens) + np.arange(lens.sum())
    return rows, new_starts
