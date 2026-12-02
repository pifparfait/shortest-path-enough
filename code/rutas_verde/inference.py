"""inference.py - cluster (GPX file) bootstrap for Test A, jointly re-estimating gamma and b_len per replicate.
Point estimates are NOT re-estimated: they are read from results/testA.json. Adds to each entry
  ci_trip    : the earlier trip-level bootstrap (copy of boot_trip)
  ci_cluster : percentile CIs from resampling clusters (files), ratio = -gamma/b_len computed per replicate.
    python inference.py   -> updates results/testA.json in place"""
import json, os, sys, time
from multiprocessing import get_context
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import City, fit, prep, resample_rows  # noqa: E402
import testA as TA  # noqa: E402

B = int(os.environ.get("BC", 2000)); SEED = 4242
HERE = os.path.dirname(os.path.abspath(__file__))


def one(args):
    city, mode, sname = args
    cs = City(city, mode); rows, idx, starts, y = prep(cs, cs.sample(sname))
    d0 = {v: TA.design(cs, rows, v) for v in TA.VARIANTS}
    fidt = cs.fid[idx]; files = np.unique(fidt); by = [np.where(fidt == f)[0] for f in files]
    rng = np.random.default_rng(SEED)
    q = {v: {k: [] for k in ("g1", "g2", "b2", "b1")} for v in TA.VARIANTS}
    for _ in range(B):
        draw = np.concatenate([by[k] for k in rng.integers(0, len(files), len(files))])
        rr, st = resample_rows(starts, len(rows), draw); yy = y[rr]
        for v in TA.VARIANTS:
            base, ctrl, e = d0[v]
            f1 = fit(np.hstack([base[rr], e[rr]]), st, yy); f2 = fit(np.hstack([ctrl[rr], e[rr]]), st, yy)
            q[v]["g1"].append(f1["b"][-1]); q[v]["g2"].append(f2["b"][-1]); q[v]["b1"].append(f1["b"][0]); q[v]["b2"].append(f2["b"][0])
    ci = lambda a: [float(x) for x in np.percentile(a, [2.5, 97.5])]
    out = {}
    for v in TA.VARIANTS:
        g1, g2, b1, b2 = (np.array(q[v][k]) for k in ("g1", "g2", "b1", "b2"))
        neg = b2 < 0
        r = 100 * (-g2[neg] / b2[neg])            # metres of route per 100 m of exposure
        out[v] = dict(clusters=int(len(files)), reps=B, gamma_M1_CI=ci(g1), gamma_M2_CI=ci(g2),
                      share_gamma_M2_positive=float(np.mean(g2 > 0)), n_blen_nonneg=int((~neg).sum()),
                      n_blen_small=int((np.abs(b2) < 0.25 * np.abs(np.median(b2))).sum()),
                      ratio_M2_m100_CI=ci(r), ratio_M2_m100_median=float(np.median(r)),
                      ratio_M2_m100_IQR=[float(x) for x in np.percentile(r, [25, 75])],
                      blen_M2_CI=ci(b2),
                      # ratio of the bootstrap-mean-free alternative: quantiles of gamma over fixed |b_len|
                      )
    print(city, mode, sname, len(files), "clusters done", flush=True)
    return (city, mode, sname), out


if __name__ == "__main__":
    P = os.path.join(HERE, "results", "testA.json"); A = json.load(open(P))
    jobs = [(o["city"], o["mode"], o["sample"]) for o in A if "fit" in o]
    with get_context("fork").Pool(min(len(jobs), 12)) as pool:
        res = dict(pool.map(one, jobs, chunksize=1))
    for o in A:
        k = (o["city"], o["mode"], o["sample"])
        if k in res:
            for v in o["fit"]:
                o["fit"][v]["ci_trip"] = o["fit"][v]["boot_trip"]; o["fit"][v]["ci_cluster"] = res[k][v]
    json.dump(A, open(P, "w"), indent=1)
    for o in A:
        if "fit" in o:
            c = o["fit"]["any_50"]["ci_cluster"]
            print(o["city"], o["mode"], o["sample"], "clusters", c["clusters"], "g2", round(o["fit"]["any_50"]["M2"]["gamma"], 2), [round(x, 2) for x in c["gamma_M2_CI"]],
                  "m/100m", round(100 * (o["fit"]["any_50"]["M2"]["ratio"] or np.nan), 1), [round(x, 1) for x in c["ratio_M2_m100_CI"]], "med", round(c["ratio_M2_m100_median"], 1), "b>=0:", c["n_blen_nonneg"], "P(g<=0)", round(1 - c["share_gamma_M2_positive"], 4))
