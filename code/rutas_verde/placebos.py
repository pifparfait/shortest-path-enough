"""placebos.py - Protocol section 5. Shifted-layer placebo (A: 200 reps, B: 100 reps) and random same-length-route placebo (A: 200 reps).
    python placebos.py        -> results/placebos.json"""
import json
import os
import sys
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import layers as LY  # noqa: E402
from common import City, RUNS, CACHE, CTRL, fit, prep  # noqa: E402
import testB as TB  # noqa: E402
from testA import SAMPLES, BASE  # noqa: E402

REPS_A, REPS_B, SEED = 200, 100, 2015
CATS_P = ("any_50", "green_50", "blue_50")
_S = {}


def shift_vectors(n, seed):
    rng = np.random.default_rng(seed)
    ang = rng.uniform(0, 2 * np.pi, n); dist = rng.uniform(2.0, 5.0, n)
    return np.column_stack([dist * np.cos(ang), dist * np.sin(ang)])


def setup(run):
    city, mode = run
    cs = City(city, mode)
    z = np.load(os.path.join(CACHE, f"{city}_masks.npz"), allow_pickle=True)
    grid = tuple(z["grid"].tolist())
    masks = {k: z[f"m_{k}"] for k in CATS_P}; z.close()
    samples = {}
    for s in SAMPLES[run]:
        if s == "recreation" or s == "charles_only":
            continue
        rows, idx, starts, y = prep(cs, cs.sample(s))
        samples[s] = (rows, idx, starts, y, np.hstack([cs.design(BASE + CTRL)[rows]]))
    _S.update(cs=cs, grid=grid, masks=masks, samples=samples, net=TB.Net(cs), P=cs.z["P"], eid=cs.z["eid"], run=run)


def frac_shifted(cat, v):
    cs = _S["cs"]
    hit = LY.lookup(_S["masks"][cat], _S["grid"], _S["P"] + v)
    return np.bincount(_S["eid"], weights=hit.astype(float), minlength=len(cs.L)) / np.bincount(_S["eid"], minlength=len(cs.L))


def refit(e_route, s):
    rows, idx, starts, y, ctrl = _S["samples"][s]
    f = fit(np.hstack([ctrl, e_route[rows][:, None]]), starts, y)
    g = f["b"][-1]; se = np.sqrt(f["cov"][-1, -1])
    return float(g), float(g / se), float(f["ll"])


def rep_shift_A(args):
    k, v = args
    out = {}
    cs = _S["cs"]
    for cat in CATS_P:
        e = cs.route_sum(cs.L * frac_shifted(cat, v))
        for s in _S["samples"]:
            out[f"{s}|{cat}"] = refit(e, s)
    return out


def rep_shift_B(args):
    k, v = args
    cs, net = _S["cs"], _S["net"]
    fr = frac_shifted("any_50", v)
    out = {}
    for s in _S["samples"]:
        excl = (cs.charles >= 0.5) if s == "commute_no_charles" else None
        o = TB.analyze(cs, fr, net, exclude=excl)
        if "X10" in o:
            out[s] = {X: (o[X]["b_detour"], o[X]["b_takeup"]) for X in ("X10", "X20")}
    return out


def rep_random_A(k):
    cs = _S["cs"]; rng = np.random.default_rng(SEED + 10000 + k)
    out = {}
    E0 = cs.expo("any_50")
    for s, (rows, idx, starts, y, ctrl) in _S["samples"].items():
        Ls = cs.len[rows]; Es = E0[rows]
        order = np.argsort(Ls); Lsort = Ls[order]
        lo = np.searchsorted(Lsort, Ls * 0.95, "left"); hi = np.searchsorted(Lsort, Ls * 1.05, "right")
        pick = order[np.minimum(lo + (rng.random(len(Ls)) * np.maximum(hi - lo, 1)).astype(int), len(Ls) - 1)]
        e = np.zeros(cs.nR); e[rows] = Es[pick]
        out[s] = refit(e, s)
    return out


def pct_stats(real, pl):
    pl = np.asarray(pl, float)
    return dict(real=float(real), reps=int(len(pl)), pct=float(100 * np.mean(pl < real)), p_upper=float((1 + np.sum(pl >= real)) / (1 + len(pl))),
                rank_above=int(np.sum(pl < real)), placebo_mean=float(pl.mean()), placebo_sd=float(pl.std()), placebo_q95=float(np.quantile(pl, 0.95)),
                placebo_q975=float(np.quantile(pl, 0.975)), placebo_q025=float(np.quantile(pl, 0.025)))


if __name__ == "__main__":
    out = []
    vec = shift_vectors(REPS_A, SEED + 99)
    for run in RUNS:
        setup(run)
        cs = _S["cs"]
        real = {}
        for cat in CATS_P:
            e = cs.expo(cat)
            for s in _S["samples"]:
                real[f"{s}|{cat}"] = refit(e, s)
        ctx = get_context("fork")
        with ctx.Pool(14) as pool:
            sh = pool.map(rep_shift_A, list(enumerate(vec)), chunksize=4)
            rd = pool.map(rep_random_A, range(REPS_A), chunksize=4)
            sb = pool.map(rep_shift_B, list(enumerate(vec[:REPS_B])), chunksize=2)
        res = dict(city=run[0], mode=run[1], shift_A={}, random_A={}, shift_B={},
                   shift_A_raw={k: [r[k][0] for r in sh] for k in sh[0]}, random_A_raw={s: [r[s][0] for r in rd] for s in rd[0]})
        for key, (g, z, ll) in real.items():
            res["shift_A"][key] = dict(gamma=pct_stats(g, [r[key][0] for r in sh]), z=pct_stats(z, [r[key][1] for r in sh]))
        for s in _S["samples"]:
            g, z, ll = real[f"{s}|any_50"]
            res["random_A"][s] = dict(gamma=pct_stats(g, [r[s][0] for r in rd]), z=pct_stats(z, [r[s][1] for r in rd]))
            excl = (cs.charles >= 0.5) if s == "commute_no_charles" else None
            ob = TB.analyze(cs, cs.frac["any_50"], _S["net"], exclude=excl)
            if "X10" not in ob:
                res["shift_B"][s] = {"note": ob["note"]}; continue
            res["shift_B"][s] = {X: {"detour": pct_stats(ob[X]["b_detour"], [r[s][X][0] for r in sb]), "takeup": pct_stats(ob[X]["b_takeup"], [r[s][X][1] for r in sb])} for X in ("X10", "X20")}
        out.append(res)
        print(run, "done", json.dumps({s: (res["shift_A"][f"{s}|any_50"]["gamma"]["pct"], res["random_A"][s]["gamma"]["pct"]) for s in _S["samples"]}), flush=True)
        json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "placebos.json"), "w"), indent=1)
