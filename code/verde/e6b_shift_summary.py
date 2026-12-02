import json, os, sys
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[v] = '4'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, e6b_analyze as A
A.setup(); out = {}
for th in (2.0, 0.25):
    C = A.loadC("pi", th); P = json.load(open(os.path.join(A.HERE, f"res_e6b_shift_theta{th}.json"))); out[str(th)] = {"n_shifts": len(P)}
    for g in ("leisure", "work"):
        per = {}
        for dr in "AB":
            t = A.TRIPS; m = A.GROUPS[g]; trf = t.foldA.values if dr == "A" else ~t.foldA.values
            f = lambda mm: (t.o.values[mm], t.d.values[mm], np.ones(mm.sum()))
            per[dr] = A.sel(A.tables(C, f(m & trf), f(m & ~trf), A.NC))
        n = sum(per[d][3] for d in "AB"); real = sum((per[d][1] - per[d][2]) * per[d][3] for d in "AB") / n
        pl = np.array([p[g]["gain"] for p in P])
        out[str(th)][g] = {"real_gain": float(real), "real_lambda": float(np.mean([per[d][0] for d in "AB"])), "placebo_mean": float(pl.mean()), "placebo_p95": float(np.percentile(pl, 95)),
                           "placebo_max": float(pl.max()), "share_placebo_ge_real": float((pl >= real).mean()), "placebo_lambda_mean": float(np.mean([p[g]["lambda"] for p in P]))}
json.dump(out, open(os.path.join(A.HERE, "res_e6b_shift_summary.json"), "w"), indent=1); print(json.dumps(out, indent=1))
