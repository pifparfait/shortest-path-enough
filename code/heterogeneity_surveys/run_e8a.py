"""run_e8a.py - E8 part A (see E8_PROTOCOLO.md): pooled vs segment-specific joint MNL, held-out log-lik, household bootstrap.
    python run_e8a.py            # all jobs, pool of workers
    python run_e8a.py conc full PI M2   # one job (city subset impedance variant)
"""
import json, os, pickle, sys, time
import multiprocessing as mp
import numpy as np
import e8_data as D
import e8_lib as L

HERE = D.HERE
JS = {"conc": json.load(open(os.path.join(D.GC, "res_eod_e2_am2.json")))["models"],
      "tc": {**json.load(open(os.path.join(D.TCD, "res_e2b.json")))["models"], **json.load(open(os.path.join(D.TCD, "res_e2b_am1.json")))["models"]}}
# tc: res_e2b_am1 overrides PI/b2, SPpen/b2 (converged) and PI/mnl, SPpen/mnl (same)
def init(city, imp, var):
    mo = JS[city]
    if var == "M1":
        b = mo[f"{imp}/b2"]["betas"]; return np.array([b["walk"], b["bike"], b["car"]]), np.zeros(3)
    th = mo[f"{imp}/mnl"]["theta"]; return np.array(th[2:5]), np.array([0.0, th[0], th[1]])

SCHEMES = {  # subset -> [(scheme name, column, PI only?)]
    "full": [("purpose2", "purpose2", False), ("time", "time", False), ("purpose3", "purpose3", True)],
    "age": [("age", "age_g", False)], "gender": [("gender", "gender_g", True)], "income": [("income", "income_g", True)]}
SUBCOL = {"full": None, "age": "age_g", "gender": "gender_g", "income": "income_g"}


def job(spec):
    city, sub, imp, var = spec; t0 = time.time()
    out_p = os.path.join(HERE, "res", f"e8a_{city}_{sub}_{imp}_{var}.pkl")
    lg = lambda *a: print(f"[{city}/{sub}/{imp}/{var}]", *a, f"({time.time()-t0:.0f}s)", flush=True)
    v, Cs, nc = D.load(city); Cs = Cs[imp]
    if SUBCOL[sub]: v = v[v[SUBCOL[sub]].notna()].reset_index(drop=True)
    tr = v[v.ajuste]; te = v[~v.ajuste]
    b0, a0 = init(city, imp, var)
    res = {"spec": spec, "n_train": len(tr), "n_test": len(te)}
    def run(col, label):
        if col is None: lab = np.zeros(len(v), int); names = ["all"]
        else: names = sorted(v[col].unique()); lab = v[col].map({n: k for k, n in enumerate(names)}).values
        S = len(names); s_tr = lab[v.ajuste.values]; s_te = lab[~v.ajuste.values]
        M = L.Model(Cs, dict(o=tr.o.values, d=tr.d.values, m=tr.m.values, s=s_tr), S, var, nc)
        f = M.fit(b0, a0, label=label, log=lg)
        lp = M.logp(f, te.o.values, te.d.values, te.m.values, s_te)
        n_par = int(S * 3 + M.free_asc.sum())
        lg(f"{label}: test ll/trip {lp.mean():.5f}, train {f['ll_train']:.5f}, converged={f['converged']} outer={f['outer']} at_bound={f['at_bound']}")
        return {"names": names, "beta": f["beta"], "asc": f["asc"], "converged": f["converged"], "outer": f["outer"], "ll_train": f["ll_train"],
                "at_bound": f["at_bound"], "n_params_betaasc": n_par, "logp_test": lp, "seg_test": s_te,
                "n_seg_train": np.bincount(s_tr, minlength=S).tolist(), "n_seg_test": np.bincount(s_te, minlength=S).tolist(),
                "n_seg_mode_test": [np.bincount(te.m.values[s_te == k], minlength=3).tolist() for k in range(S)]}
    res["pooled"] = run(None, "pooled")
    res["test_hh"] = te.hh.values; res["test_idx"] = te.index.values
    res["schemes"] = {}
    for name, col, pi_only in SCHEMES[sub]:
        if pi_only and imp != "PI": continue
        res["schemes"][name] = run(col, name)
    res["seconds"] = time.time() - t0
    pickle.dump(res, open(out_p, "wb")); lg("saved")
    return spec


JOBS = [("conc", "full", i, m) for i in ("PI", "SPpen") for m in ("M1", "M2")] + \
       [("tc", s, i, m) for s in ("full", "age", "gender", "income") for i in ("PI", "SPpen") for m in ("M1", "M2") if not (s in ("gender", "income") and i != "PI")]

if __name__ == "__main__":
    if len(sys.argv) > 1: job(tuple(sys.argv[1:5])); sys.exit()
    todo = [j for j in JOBS if not os.path.exists(os.path.join(HERE, "res", f"e8a_{j[0]}_{j[1]}_{j[2]}_{j[3]}.pkl"))]
    print(len(todo), "jobs", flush=True)
    with mp.get_context("spawn").Pool(int(os.environ.get("PROCS", "12"))) as pool:
        for s in pool.imap_unordered(job, todo): print("DONE", s, flush=True)
