"""e6b_theta_check.py - POST-HOC (Amendment 3): does the green weight survive when theta can go below 1?"""
import json, os, sys
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[v] = '2'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
import numpy as np
import e6b_analyze as A
TH = (0.25, 0.5, 1.0, 2.0)
C = {}
def init():
    A.setup()
    for th in TH: C[th] = A.loadC("pi", th)
def task(a):
    g, th, dr = a
    t = A.TRIPS; m = A.GROUPS[g]; trf = t.foldA.values if dr == "A" else ~t.foldA.values
    f = lambda mm: (t.o.values[mm], t.d.values[mm], np.ones(mm.sum()))
    return a, A.tables(C[th], f(m & trf), f(m & ~trf), A.NC)
if __name__ == "__main__":
    A.setup()
    specs = [(g, th, dr) for g in ("leisure", "work") for th in TH for dr in "AB"]
    with Pool(4, initializer=init) as p: P = dict(p.map(task, specs, chunksize=1))
    out = {}
    for g in ("leisure", "work"):
        grid = {th: {str(l): float(np.mean([P[(g, th, d)][l][1] for d in "AB"])) for l in A.LAMBDAS} for th in TH}
        res = {"test_LL_by_theta_lambda": grid}
        sel = []
        for d in "AB":
            cand = [(th, l) for th in TH for l in A.LAMBDAS]; th, l = max(cand, key=lambda c: P[(g, c[0], d)][c[1]][0])
            cand0 = [(th_, 0.0) for th_ in TH]; th0, _ = max(cand0, key=lambda c: P[(g, c[0], d)][0.0][0])
            sel.append({"dir": d, "theta": th, "lambda": l, "test_LL": P[(g, th, d)][l][1], "theta_at_lambda0": th0, "test_LL_lambda0": P[(g, th0, d)][0.0][1], "n_test": P[(g, th, d)][l][2]})
        res["selected"] = sel
        res["crossfit_gain_free_vs_lambda0"] = sum((s["test_LL"] - s["test_LL_lambda0"]) * s["n_test"] for s in sel) / sum(s["n_test"] for s in sel)
        out[g] = res
    json.dump(out, open(os.path.join(A.HERE, "res_e6b_theta_check.json"), "w"), indent=1)
    for g in out:
        print(g, "gain", round(out[g]["crossfit_gain_free_vs_lambda0"], 4), [(s["theta"], s["lambda"], s["theta_at_lambda0"]) for s in out[g]["selected"]])
        for th in TH: print("  theta", th, {l: round(v, 3) for l, v in out[g]["test_LL_by_theta_lambda"][th].items()})
