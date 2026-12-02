"""Row-restricted refit of the engine (MNL, mu=1, common A_d): identical objective to run_eod_e2.fit_nested but only the origin rows that appear in the fit subset are
materialised (rows with no trips contribute nothing to the likelihood or to the A_d fixed point). Validated against run_eod_e2.conc_ll at the published theta."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

def prep_rows(Cs, T3):
    Ttot = T3[0] + T3[1] + T3[2]; rows = np.where(Ttot.sum(1) > 0)[0]
    return dict(rows=rows, C=[C[rows] for C in Cs], T=[T[rows] for T in T3], Tt=Ttot[rows], Otot=Ttot[rows].sum(1), Dsum=Ttot.sum(0))

def _V(theta, P):
    asc = (0.0, theta[0], theta[1]); beta = theta[2:5]; V = [asc[k] - beta[k] * P["C"][k] for k in range(3)]; return V, logsumexp(np.stack(V), axis=0)

def _L(S, logA, P):
    L = logA[None, :] + S; L[np.arange(len(P["rows"])), P["rows"]] = -np.inf; return L

def fixed_point(S, P, Dj, A0=None, iters=300):
    L = _L(S, np.zeros(S.shape[1]), P); K = np.exp(L - L.max(1, keepdims=True)); Dj = Dj * P["Otot"].sum() / Dj.sum()
    A = Dj.copy() if A0 is None else A0.copy()
    for _ in range(iters):
        pred = A * (K.T @ (P["Otot"] / np.maximum(K @ A, 1e-300))); A = A * Dj / np.maximum(pred, 1e-300); A /= A.mean()
    return A

def ll_at(theta, P, logA):
    V, S = _V(theta, P); L = _L(S, logA, P); lse = logsumexp(L, axis=1)
    ld = np.where(P["Tt"] > 0, L - lse[:, None], 0.0); ll = (P["Tt"] * ld).sum()
    for k in range(3): ll += (P["T"][k] * (V[k] - S)).sum()
    return ll

def fit(Cs, T3, alpha=0.5, outer=30, tol=1e-7, th0=None):
    P = prep_rows(Cs, T3); Dj = P["Dsum"] + alpha; ntr = P["Otot"].sum(); th = np.array([-2.0, -1.0, 1.0, 1.0, 0.5]) if th0 is None else np.array(th0, float); bnds = [(-30, 30), (-30, 30), (0, 10), (0, 10), (0, 10)]; A = None; prev = -np.inf
    for it in range(outer):
        A = fixed_point(_V(th, P)[1], P, Dj, A); logA = np.log(A)
        th = minimize(lambda x: -ll_at(x, P, logA) / ntr, th, method="L-BFGS-B", bounds=bnds).x
        A = fixed_point(_V(th, P)[1], P, Dj, A); ll1 = ll_at(th, P, np.log(A))
        if abs(ll1 - prev) / ntr < tol: break
        prev = ll1
    return th, A, ll1 / ntr


def fit_theta_fixedA(Cs, T3, logA, outer=1):
    """theta refit on the subset with A_d fixed (e.g. from the whole fit half = the popularity the LLM sees in its prompt)"""
    P = prep_rows(Cs, T3); ntr = P["Otot"].sum(); th = np.array([-2.0, -1.0, 1.0, 1.0, 0.5]); bnds = [(-30, 30), (-30, 30), (0, 10), (0, 10), (0, 10)]
    r = minimize(lambda x: -ll_at(x, P, logA) / ntr, th, method="L-BFGS-B", bounds=bnds); return r.x
