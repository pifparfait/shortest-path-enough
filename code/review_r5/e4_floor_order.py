"""E4: probability-floor / smoothing sensitivity and option-order (position) effects, from STORED LLM outputs only (no API, no keys).
   python e4_floor_order.py conc|tc"""
import json, os, re, sys
import numpy as np
city = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__)); FEY = os.path.join(HERE, ".."); LC = os.path.join(FEY, "llm_costo"); OUT = os.path.join(LC, "out")
if city == "conc":
    os.chdir(os.path.join(FEY, "gran_concepcion")); sys.path.insert(0, LC); import llm_vs_feynman as T
    v, cells, cid, FM, arrivals, MODES = T.load_feynman(); trips = T.build_sets(v, cid, arrivals, 500)
    caches = {"Haiku 4.5 zero-shot": "cache_claude-haiku-4-5.jsonl", "Haiku 4.5 30-shot": "cache_claude-haiku-4-5_fs30.jsonl", "Sonnet 5.5 zero-shot": "cache_claude-sonnet-5-5.jsonl",
              "Sonnet 5.5 30-shot": "cache_claude-sonnet-5-5_fs30.jsonl", "Jev 30-shot": "cache_jev_fs30.jsonl"}
else:
    sys.path.insert(0, LC); import llm_vs_feynman_tc as T
    v, nc, FM, arrivals, SP = T.load_feynman(); trips = T.build_sets(v, arrivals, 200); caches = {"Sonnet 5.5 30-shot": "cache_tc_claude-sonnet-5-5_fs30.jsonl"}
KEYS = [f"D{j+1}|{m}" for j in range(T.K_DEST) for m in ("walk", "bike", "car")]
def raw_probs(r):
    try:
        d = r["probs"] if "probs" in r else json.loads(re.search(r"\{.*\}", r["text"], re.S).group(0)); p = np.array([float(d[k]) for k in KEYS])
    except Exception: return None
    return p if (np.isfinite(p).all() and p.sum() > 0 and (p >= 0).all()) else None
raw = {}
for name, f in caches.items():
    D = {}
    for ln in open(os.path.join(OUT, f)):
        r = json.loads(ln)
        if "text" in r or "probs" in r:
            p = raw_probs(r)
            if p is not None: D[r["i"]] = p
    raw[name] = D
idx = sorted(set.intersection(*[set(d) for d in raw.values()])); n = len(idx); print("identical trips", n)
tidx = lambda t: t["true_d"] * 3 + t["true_m"]
def score(p, t, kind, w):
    p = p / p.sum()
    if kind == "floor": p = np.maximum(p, w); p = p / p.sum()
    elif kind == "mix": p = (1 - w) * p + w / len(p)
    return float(np.log(p[tidx(t)]))
SET = [("floor", 1e-6), ("floor", 1e-5), ("floor", 1e-4), ("floor", 1e-3), ("floor", 1e-2), ("mix", 0.01), ("mix", 0.05)]
eng = {imp: np.array([np.log(T.softmax(T.feynman_logits(FM[imp], trips[i]["o"], trips[i]["dests"]).ravel())[tidx(trips[i])]) for i in idx]) for imp in ("PI", "SPpen", "SP")}
res = {"city": city, "n_identical_trips": n, "engine_mean_ll": {k: float(x.mean()) for k, x in eng.items()}, "settings": []}
for kind, w in SET:
    row = {"setting": f"{kind} {w:g}", "mean_ll": {}}
    for name in raw: row["mean_ll"][name] = float(np.mean([score(raw[name][i].copy(), trips[i], kind, w) for i in idx]))
    for k, x in eng.items(): row["mean_ll"]["Engine " + k] = float(x.mean())
    allm = row["mean_ll"]; order = sorted(allm, key=lambda k: -allm[k]); row["ranking"] = order
    row["engine_PI_rank"] = order.index("Engine PI") + 1
    res["settings"].append(row)
# zero / tiny probabilities on the true option
res["true_option_prob_below"] = {name: {str(f): int(sum(raw[name][i][tidx(trips[i])] < f for i in idx)) for f in (1e-6, 1e-4, 1e-3, 1e-2)} for name in raw}
res["true_option_prob_exact_zero"] = {name: int(sum(raw[name][i][tidx(trips[i])] == 0 for i in idx)) for name in raw}
# ---- option order: options were presented as D1..D10 in a random shuffle (true destination position is stored), 3 modes inside each
K = T.K_DEST; pos_true = np.array([trips[i]["true_d"] for i in idx]); res["order"] = {"true_position_counts_D1_to_D10": np.bincount(pos_true, minlength=K).tolist(), "expected_if_uniform": n / K}
from scipy.stats import chi2, spearmanr
for name in raw:
    P = np.array([raw[name][i] / raw[name][i].sum() for i in idx]).reshape(n, K, 3); pd_ = P.sum(2)           # prob mass per destination position
    mass = pd_.mean(0); firstlast = float(mass[0] + mass[-1]); 
    # does the model put more mass on early positions regardless of the truth? compare to share of times the true destination is there
    freq = np.bincount(pos_true, minlength=K) / n
    ll_by_pos = [float(np.mean([np.log(max(raw[name][i][tidx(trips[i])], 1e-4) / np.maximum(raw[name][i], 1e-4).sum()) for i in idx if trips[i]["true_d"] == j])) if (pos_true == j).any() else None for j in range(K)]
    rho = spearmanr(np.arange(K), mass); chi = float(((np.bincount(pos_true, minlength=K) - n / K) ** 2 / (n / K)).sum())
    res["order"][name] = {"mean_prob_mass_by_position": mass.tolist(), "true_freq_by_position": freq.tolist(), "spearman_position_vs_mass": [float(rho[0]), float(rho[1])],
                          "mean_ll_by_true_position_floor1e-4": ll_by_pos, "top1_dest_position_hist": np.bincount(pd_.argmax(1), minlength=K).tolist()}
    # regression of per-trip LL on true position (linear trend)
    ll = np.array([score(raw[name][i].copy(), trips[i], "floor", 1e-4) for i in idx]); sl = np.polyfit(pos_true, ll, 1)[0]; res["order"][name]["ll_slope_per_position_floor1e-4"] = float(sl)
res["order"]["chi2_true_position_uniform"] = chi; res["order"]["chi2_p"] = float(1 - chi2.cdf(chi, K - 1))
res["order"]["note"] = "Order is randomised once per trip (build_sets seed 0, rng.shuffle); each trip was shown to the LLM in ONE order only, so a counterfactual permutation effect (same trip, different order) is NOT recoverable; only position-vs-mass associations are."
json.dump(res, open(os.path.join(HERE, f"e4_{city}.json"), "w"), indent=1)
for r in res["settings"]: print(r["setting"], {k: round(x, 3) for k, x in r["mean_ll"].items()}, "| engine PI rank", r["engine_PI_rank"])
for name in raw: print(name, "slope", round(res["order"][name]["ll_slope_per_position_floor1e-4"], 3), "spearman", res["order"][name]["spearman_position_vs_mass"], [round(x, 3) for x in res["order"][name]["mean_prob_mass_by_position"]])
print(res["order"]["true_position_counts_D1_to_D10"], res["order"]["chi2_p"])
