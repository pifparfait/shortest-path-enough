"""testA.py - conditional logit of route choice with green/blue exposure. Protocol: PROTOCOL.md section 3.
    python testA.py        -> results/testA.json (point estimates, bootstrap by trips and by GPX file, 5-fold CV)"""
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import City, RUNS, CTRL, fit, prep, tripwise_ll, resample_rows  # noqa: E402

B = int(os.environ.get("B", 500))
SEED = 2015
BASE = ["len", "lnps"]
VARIANTS = {          # name -> (layer key, kind)
    "any_50": ("any_50", "km"), "green_50": ("green_50", "km"), "blue_50": ("blue_50", "km"),
    "any_25": ("any_25", "km"), "any_100": ("any_100", "km"), "any_50_share": ("any_50", "share"),
}
SAMPLES = {("boston", "bike"): ["commute", "commute_no_charles", "charles_only", "recreation"],
           ("concepcion", "bike"): ["commute", "recreation"], ("concepcion", "walk"): ["commute"]}
HEAD = "any_50"


def design(cs, rows, v):
    key, kind = VARIANTS[v]
    e = cs.expo(key)
    if kind == "share":
        e = e / np.maximum(cs.len, 1e-9)
    ctrl = cs.design(BASE + CTRL)[rows]
    base = cs.design(BASE)[rows]
    return base, ctrl, e[rows][:, None]


def summarize(f, nb):
    """f: fit with the exposure as last column; nb = column index of b_len (0)."""
    b = f["b"]; g = b[-1]; se = np.sqrt(f["cov"][-1, -1])
    return dict(gamma=float(g), se=float(se), z=float(g / se), b_len=float(b[0]), ratio=float(-g / b[0]) if b[0] < 0 else None)


def run(args):
    (city, mode), sname = args
    t0 = time.time()
    cs = City(city, mode)
    tm = cs.sample(sname)
    rows, idx, starts, y = prep(cs, tm)
    nT = len(idx)
    out = dict(city=city, mode=mode, sample=sname, trips=int(nT), rows=int(len(rows)), files=int(len(np.unique(cs.fid[idx]))),
               mean_choice_set=float(len(rows) / max(nT, 1)))
    if nT < 20:
        out["note"] = "fewer than 20 trips: not estimated"
        return out
    obs_rows = rows[y]
    out["mean_len_obs_km"] = float(cs.len[obs_rows].mean())
    out["mean_detour_obs"] = float((cs.len[obs_rows] / cs.Lsp[idx] - 1).mean())
    out["mean_exposure_share_obs_any50"] = float((cs.expo("any_50")[obs_rows] / cs.len[obs_rows]).mean())
    sp_rows = rows[cs.sp[rows]]
    out["mean_exposure_share_sp_any50"] = float((cs.expo("any_50")[sp_rows] / cs.len[sp_rows]).mean())

    d0 = {v: design(cs, rows, v) for v in VARIANTS}
    base, ctrl, _ = d0[HEAD]
    f0 = fit(base, starts, y); fR = fit(ctrl, starts, y)
    out["M0"] = dict(ll=f0["ll"]); out["R"] = dict(ll=fR["ll"], b=dict(zip(BASE + CTRL, map(float, fR["b"]))))
    res = {}
    for v in VARIANTS:
        base, ctrl, e = d0[v]
        f1 = fit(np.hstack([base, e]), starts, y); f2 = fit(np.hstack([ctrl, e]), starts, y)
        r = dict(M1=summarize(f1, 0), M2=summarize(f2, 0))
        r["M1"]["ll"] = f1["ll"]; r["M2"]["ll"] = f2["ll"]
        r["LR_M2_vs_R"] = 2 * (f2["ll"] - fR["ll"]); r["dLL_per_trip_M2_vs_R"] = (f2["ll"] - fR["ll"]) / nT
        r["dLL_per_trip_R_vs_M0"] = (fR["ll"] - f0["ll"]) / nT
        r["M2"]["b"] = dict(zip(BASE + CTRL + ["expo"], map(float, f2["b"])))
        res[v] = r
    out["fit"] = res

    # bootstrap by trips and by GPX file
    rng = np.random.default_rng(SEED)
    fidt = cs.fid[idx]; files = np.unique(fidt); by_file = [np.where(fidt == f)[0] for f in files]
    bs = {m: {v: {"g1": [], "g2": [], "r1": [], "r2": [], "d": []} for v in VARIANTS} for m in ("trip", "file")}
    for bi in range(B):
        for m in ("trip", "file"):
            if m == "trip":
                draw = rng.integers(0, nT, nT)
            else:
                draw = np.concatenate([by_file[k] for k in rng.integers(0, len(files), len(files))])
            rr, st = resample_rows(starts, len(rows), draw)
            yy = y[rr]
            nd = len(draw)
            fRb = fit(d0[HEAD][1][rr], st, yy)
            for v in VARIANTS:
                base, ctrl, e = d0[v]
                f1 = fit(np.hstack([base[rr], e[rr]]), st, yy); f2 = fit(np.hstack([ctrl[rr], e[rr]]), st, yy)
                s1, s2 = summarize(f1, 0), summarize(f2, 0)
                q = bs[m][v]
                q["g1"].append(s1["gamma"]); q["g2"].append(s2["gamma"]); q["r1"].append(s1["ratio"]); q["r2"].append(s2["ratio"])
                q["d"].append((f2["ll"] - fRb["ll"]) / nd)
    ci = lambda a: [float(x) for x in np.nanpercentile(np.array(a, float), [2.5, 97.5])]
    for v in VARIANTS:
        for m in ("trip", "file"):
            q = bs[m][v]
            res[v][f"boot_{m}"] = dict(gamma_M1_CI=ci(q["g1"]), gamma_M2_CI=ci(q["g2"]), ratio_M1_CI=ci([x if x is not None else np.nan for x in q["r1"]]),
                                       ratio_M2_CI=ci([x if x is not None else np.nan for x in q["r2"]]), dLL_per_trip_CI=ci(q["d"]),
                                       share_gamma_M2_positive=float(np.mean(np.array(q["g2"]) > 0)))
    # 5-fold CV by file (headline), delta LL per trip M2 vs R
    fold_of_file = {f: k for f, k in zip(files, np.random.default_rng(SEED + 1).permutation(len(files)) % 5)}
    fold = np.array([fold_of_file[f] for f in fidt])
    tot = 0.0
    base, ctrl, e = d0[HEAD]
    t_of_row = np.searchsorted(idx, cs.trip[rows])
    for k in range(5):
        trn = np.where(fold != k)[0]; tst = np.where(fold == k)[0]
        rtr, str_ = resample_rows(starts, len(rows), trn); rte, ste = resample_rows(starts, len(rows), tst)
        fa = fit(ctrl[rtr], str_, y[rtr]); fb = fit(np.hstack([ctrl[rtr], e[rtr]]), str_, y[rtr])
        la = tripwise_ll(ctrl[rte], fa["b"], ste, y[rte]); lb = tripwise_ll(np.hstack([ctrl[rte], e[rte]]), fb["b"], ste, y[rte])
        tot += (lb - la).sum()
    out["cv_dLL_per_trip_M2_vs_R"] = float(tot / nT)
    out["seconds"] = round(time.time() - t0)
    print(f"[{city} {mode} {sname}] done {out['seconds']}s  gamma(M2,any50)={res[HEAD]['M2']['gamma']:.3f}", flush=True)
    return out


if __name__ == "__main__":
    jobs = [(r, s) for r in RUNS for s in SAMPLES[r]]
    with get_context("fork").Pool(min(len(jobs), 12)) as pool:
        results = pool.map(run, jobs, chunksize=1)
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"), exist_ok=True)
    json.dump(results, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "testA.json"), "w"), indent=1)
    for o in results:
        if "fit" in o:
            h = o["fit"][HEAD]
            print(f"{o['city']:10s} {o['mode']:5s} {o['sample']:20s} n={o['trips']:5d}  M1 g={h['M1']['gamma']:.3f} {h['boot_trip']['gamma_M1_CI']}  "
                  f"M2 g={h['M2']['gamma']:.3f} {h['boot_trip']['gamma_M2_CI']}  ratio100={100*h['M2']['ratio'] if h['M2']['ratio'] else None}")
