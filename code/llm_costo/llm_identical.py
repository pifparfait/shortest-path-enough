"""llm_identical.py <conc|tc> : identical-trip comparison from STORED responses only (no API calls, no keys read).
conc must run with cwd = feynman/gran_concepcion (llm_vs_feynman uses os.getcwd())."""
import json, os, re, sys
import numpy as np
city = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
if city == "conc":
    sys.path.insert(0, HERE); import llm_vs_feynman as T
    v, cells, cid, FM, arrivals, MODES = T.load_feynman(); trips = T.build_sets(v, cid, arrivals, 500)
    caches = {"Haiku 4.5 zero-shot": "cache_claude-haiku-4-5.jsonl", "Haiku 4.5 30-shot": "cache_claude-haiku-4-5_fs30.jsonl",
              "Sonnet 5.5 zero-shot": "cache_claude-sonnet-5-5.jsonl", "Sonnet 5.5 30-shot": "cache_claude-sonnet-5-5_fs30.jsonl", "Jev 30-shot": "cache_jev_fs30.jsonl"}
    FEYS = ("PI", "SPpen", "SP")
else:
    sys.path.insert(0, HERE); import llm_vs_feynman_tc as T
    v, nc, FM, arrivals, SP = T.load_feynman(); trips = T.build_sets(v, arrivals, 200)
    caches = {"Sonnet 5.5 30-shot": "cache_tc_claude-sonnet-5-5_fs30.jsonl"}; FEYS = tuple(FM)
K = T.K_DEST * 3; KEYS = [f"D{j+1}|{m}" for j in range(T.K_DEST) for m in ("walk", "bike", "car")]
def raw_probs(r):
    """raw (unfloored) probabilities from a cached response, or None if unparseable"""
    try:
        if "probs" in r: d = r["probs"]
        else: d = json.loads(re.search(r"\{.*\}", r["text"], re.S).group(0))
        p = np.array([float(d[k]) for k in KEYS])
    except Exception: return None
    return p if (np.isfinite(p).all() and p.sum() > 0 and (p >= 0).all()) else None
raw = {}
for name, f in caches.items():
    D = {}
    for ln in open(os.path.join(OUT, f)):
        r = json.loads(ln); D[r["i"]] = r
    raw[name] = {i: raw_probs(r) for i, r in D.items() if ("text" in r or "probs" in r)}
    raw[name] = {i: p for i, p in raw[name].items() if p is not None}
def true_idx(t): return t["true_d"] * 3 + t["true_m"]
def feyn_ll(imp, i):
    t = trips[i]; p = T.softmax(T.feynman_logits(FM[imp], t["o"], t["dests"]).ravel()); return float(np.log(p[true_idx(t)]))
def llm_ll(name, i, floor, alpha=1.0):
    p = raw[name][i].copy()
    if floor is not None: p = np.maximum(p, floor)
    p = p / p.sum()
    if alpha != 1.0: p = p ** alpha; p = p / p.sum()
    with np.errstate(divide="ignore"): return float(np.log(p[true_idx(trips[i])]))
rng = np.random.default_rng(0)
def ci(x, B=2000):
    x = np.asarray(x, float); n = len(x); s = [x[rng.integers(0, n, n)].mean() for _ in range(B)]; return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]
def summ(x): x = np.asarray(x, float); return {"mean": float(x.mean()), "CI95": ci(x)}
def pair(a, b): d = np.asarray(a) - np.asarray(b); return {"gain": float(d.mean()), "CI95": ci(d)}
def analyse(subset_names, label):
    idx = sorted(set.intersection(*[set(raw[n]) for n in subset_names])); n = len(idx)
    R = {"label": label, "methods_required": list(subset_names), "n_identical_trips": n, "trip_indices_range": [idx[0], idx[-1]] if idx else None}
    F = {imp: np.array([feyn_ll(imp, i) for i in idx]) for imp in FEYS}
    R["feynman"] = {imp: summ(F[imp]) for imp in FEYS}
    L = {}
    FL = {1e-4: "floor 1e-4 (as in published runs)", 1e-3: "floor 1e-3", 1e-5: "floor 1e-5", 1e-12: "floor 1e-12 (~none)"}
    R["llm"] = {}
    for name in raw:
        ok = all(i in raw[name] for i in idx); 
        if not ok: continue
        e = {}
        for fl, lab in FL.items():
            x = np.array([llm_ll(name, i, fl) for i in idx]); e[lab] = {**summ(x), "n_true_prob_below_floor": int(sum(raw[name][i][true_idx(trips[i])] < fl for i in idx)),
                                                                          "gain_vs_PI": pair(x, F["PI"]), "gain_vs_SP": pair(x, F["SP"]), "gain_vs_SPpen": pair(x, F["SPpen"])}
            if fl == 1e-4: L[name] = x
        e["n_true_prob_exactly_zero"] = int(sum(raw[name][i][true_idx(trips[i])] == 0 for i in idx))
        h = n // 2; best = max(np.linspace(0.05, 1.5, 59), key=lambda al: np.mean([llm_ll(name, i, 1e-4, al) for i in idx[:h]]))
        xs = np.array([llm_ll(name, i, 1e-4, best) for i in idx[h:]])
        e["calibrated_alpha_first_half"] = {"alpha": float(best), "second_half_n": int(n - h), **summ(xs), "gain_vs_PI_second_half": pair(xs, F["PI"][h:]),
                                            "gain_vs_SP_second_half": pair(xs, F["SP"][h:]), "second_half_feynman": {imp: summ(F[imp][h:]) for imp in FEYS}}
        R["llm"][name] = e
    R["pairwise_feynman"] = {"PI - SP": pair(F["PI"], F["SP"]), "PI - SPpen": pair(F["PI"], F["SPpen"]), "SPpen - SP": pair(F["SPpen"], F["SP"])}
    return R
res = {"city": city, "n_stored_per_method": {n: len(raw[n]) for n in raw}, "analyses": []}
res["analyses"].append(analyse(list(raw), "identical subset: every stored method"))
if city == "conc": res["analyses"].append(analyse([n for n in raw if "30-shot" in n], "identical subset: all 30-shot methods"))
json.dump(res, open(os.path.join(OUT, f"identical_{city}.json"), "w"), indent=1, default=float); print(json.dumps({a["label"]: a["n_identical_trips"] for a in res["analyses"]}), res["n_stored_per_method"])
