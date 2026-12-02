"""e8_lib.py - joint MNL (destination, mode) with segment-specific beta_{s,m}, asc_{s,m}; shared A.

 log P_s(d,m|o) = log A[d,(m)] + asc[s,m] - beta[s,m] C_m(o,d) - log Z_{s,o},  d != o.
 variant 'M1': A[d,m] per mode (b2 of E2);  variant 'M2': A[d] common (MNL mu=1 of E2).
 Fit = alternating generalised-IPF on A (arrivals per (d,m) / per d) and L-BFGS-B on (log beta, asc), analytic gradient.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

ALPHA = 0.5


class Model:
    def __init__(self, Cs, tr, S, variant, nc):
        """tr: dict of arrays o,d,m,s for training trips."""
        self.Cs, self.S, self.var, self.nc = Cs, S, variant, nc
        self.o, self.d, self.m, self.s = (np.asarray(tr[k]) for k in ("o", "d", "m", "s"))
        self.N = np.zeros((S, nc)); np.add.at(self.N, (self.s, self.o), 1)
        self.n_sm = np.zeros((S, 3)); np.add.at(self.n_sm, (self.s, self.m), 1)
        self.sumC = np.zeros((S, 3))
        for m in range(3):
            sel = self.m == m
            np.add.at(self.sumC[:, m], self.s[sel], Cs[m][self.o[sel], self.d[sel]])
        arr = np.zeros((nc, 3)); np.add.at(arr, (self.d, self.m), 1)
        D = arr + ALPHA; D = D * arr.sum(0) / D.sum(0)          # per mode, total = trips of that mode
        if variant == "M2":
            D = (arr.sum(1) + ALPHA); D = (D * len(self.o) / D.sum())[:, None]
        self.D = D; self.ntr = len(self.o)
        # free parameters: log beta (S x 3) and asc (S x 3)
        free = np.ones((S, 3), bool)
        if variant == "M1": free[0, :] = False             # reference segment: constants absorbed by A_{d,m}
        else: free[:, 0] = False                            # walk = 0
        if S == 1 and variant == "M1": free[:] = False
        self.free_asc = free

    # -- parameters packed as [log beta (S*3), asc free...]
    def pack(self, beta, asc): return np.r_[np.log(beta).ravel(), asc[self.free_asc]]
    def unpack(self, x):
        S = self.S; beta = np.exp(x[: S * 3]).reshape(S, 3); asc = np.zeros((S, 3)); asc[self.free_asc] = x[S * 3:]; return beta, asc

    def kernels(self, beta, asc):
        """shifted K[s][m] = exp(asc - beta C - shift_s[o]) (diag 0) and shift."""
        S = self.S; sh = np.full((S, self.nc), -np.inf); Z = [[None] * 3 for _ in range(S)]
        for s in range(S):
            for m in range(3):
                X = asc[s, m] - beta[s, m] * self.Cs[m]
                np.fill_diagonal(X, -np.inf)
                Z[s][m] = X; sh[s] = np.maximum(sh[s], X.max(1))
        for s in range(S):
            for m in range(3):
                Z[s][m] = np.exp(Z[s][m] - sh[s][:, None])
        return Z, sh

    def fixed_point(self, K, A, iters):
        S = self.S; nm = 3 if self.var == "M1" else 1
        for _ in range(iters):
            if self.var == "M1":
                den = [sum(K[s][m] @ A[:, m] for m in range(3)) for s in range(S)]
                r = [self.N[s] / np.maximum(den[s], 1e-300) for s in range(S)]
                pred = np.stack([A[:, m] * sum(K[s][m].T @ r[s] for s in range(S)) for m in range(3)], 1)
            else:
                den = [sum(K[s][m] for m in range(3)) @ A[:, 0] for s in range(S)] if False else [sum(K[s][m] @ A[:, 0] for m in range(3)) for s in range(S)]
                r = [self.N[s] / np.maximum(den[s], 1e-300) for s in range(S)]
                pred = (A[:, 0] * sum(K[s][m].T @ r[s] for s in range(S) for m in range(3)))[:, None]
            A = A * self.D / np.maximum(pred, 1e-300); A = A / A.mean()
        return A

    def _Am(self, A, m): return A[:, m] if self.var == "M1" else A[:, 0]

    def ll_grad(self, x, A):
        """train ll (total) and gradient wrt x for fixed A."""
        S = self.S; beta, asc = self.unpack(x); K, sh = self.kernels(beta, asc)
        lA = np.log(A)
        ll = 0.0; gb = np.zeros((S, 3)); ga = np.zeros((S, 3))
        # trip terms
        for m in range(3):
            sel = self.m == m
            la = lA[self.d[sel], m if self.var == "M1" else 0]
            ll += (la + asc[self.s[sel], m] - beta[self.s[sel], m] * self.Cs[m][self.o[sel], self.d[sel]]).sum()
        for s in range(S):
            u = [K[s][m] @ self._Am(A, m) for m in range(3)]; Zs = sum(u)
            ll -= (self.N[s] * (np.log(np.maximum(Zs, 1e-300)) + sh[s])).sum()
            for m in range(3):
                w = (K[s][m] * self.Cs[m]) @ self._Am(A, m)
                gb[s, m] = -self.sumC[s, m] + (self.N[s] * w / Zs).sum()
                ga[s, m] = self.n_sm[s, m] - (self.N[s] * u[m] / Zs).sum()
        g = np.r_[(gb * beta).ravel(), ga[self.free_asc]]
        return -ll / self.ntr, -g / self.ntr

    def fit(self, beta0, asc0=None, outer=300, tol=1e-8, label="", log=print):
        S = self.S; beta = np.array(beta0, float).reshape(S, 3) if np.ndim(beta0) == 2 else np.tile(beta0, (S, 1))
        asc = np.zeros((S, 3)) if asc0 is None else np.array(asc0, float)
        if asc.shape != (S, 3): asc = np.tile(asc, (S, 1))
        asc = np.where(self.free_asc, asc, 0.0)
        nm = 3 if self.var == "M1" else 1
        A = np.tile(self.D, (1, 1)).copy() if self.var == "M1" else self.D.copy()
        K, _ = self.kernels(beta, asc); A = self.fixed_point(K, A, 300)
        prev = np.inf; conv = False
        lo = np.r_[np.full(S * 3, np.log(1e-6)), np.full(int(self.free_asc.sum()), -30.0)]
        hi = np.r_[np.full(S * 3, np.log(10.0)), np.full(int(self.free_asc.sum()), 30.0)]
        x = self.pack(beta, asc)
        for it in range(outer):
            r = minimize(self.ll_grad, x, args=(A,), jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)), options={"maxiter": 200})
            x = r.x; beta, asc = self.unpack(x)
            K, _ = self.kernels(beta, asc); A = self.fixed_point(K, A, 100)
            cur = self.ll_grad(x, A)[0]
            if it % 5 == 0: log(f"  [{label}] outer {it} train ll/trip={-cur:.7f}")
            if abs(prev - cur) < tol: conv = True; break
            prev = cur
        beta, asc = self.unpack(x)
        atb = [(s, m) for s in range(S) for m in range(3) if beta[s, m] < 1.01e-6 or beta[s, m] > 9.99]
        return {"beta": beta, "asc": asc, "A": A, "converged": conv, "outer": it + 1, "ll_train": -cur, "at_bound": atb}

    def logp(self, fit, o, d, m, s):
        """log P_s(d,m|o) for given trips (any set), using fitted params."""
        beta, asc, A = fit["beta"], fit["asc"], fit["A"]
        K, sh = self.kernels(beta, asc)
        Zs = np.stack([sum(K[s_][m_] @ self._Am(A, m_) for m_ in range(3)) for s_ in range(self.S)])
        lZ = np.log(np.maximum(Zs, 1e-300)) + sh
        out = np.empty(len(o))
        for m_ in range(3):
            sel = m == m_
            la = np.log(A[d[sel], m_ if self.var == "M1" else 0])
            out[sel] = la + asc[s[sel], m_] - beta[s[sel], m_] * self.Cs[m_][o[sel], d[sel]] - lZ[s[sel], o[sel]]
        return out


def hh_boot(diff, hh, B=1000, seed=0):
    """paired household bootstrap of mean(diff) over trips; hh = integer household codes of the test trips."""
    u, inv = np.unique(hh, return_inverse=True)
    sd = np.bincount(inv, weights=diff); sn = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed); n = len(u)
    bs = np.empty(B)
    for b in range(B):
        i = rng.integers(0, n, n); bs[b] = sd[i].sum() / sn[i].sum()
    return {"gain": float(diff.mean()), "CI95": [float(x) for x in np.percentile(bs, [2.5, 97.5])]}
