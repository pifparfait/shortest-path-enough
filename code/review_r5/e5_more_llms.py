"""E5: Haiku 5.5 / Opus 5.5 (and Fable 5.2 if present) 30-shot vs engine (PI) and Sonnet 5.5 30-shot, same trips/shots/prompt/original option order as the Sonnet extension.
   Reads stored caches only: llm_costo/out/cache_<city>_<model>_fs30.jsonl (made by llm_costo/models_batch.py). python e5_more_llms.py  -> e5_more_llms.json
   Per model and city: LL per decision (floor 1e-4), top-1 option accuracy, parse failures, tokens/cost (batch price = 50% of list), latency not available for batch runs.
   Paired differences vs engine and vs Sonnet on the trips answered by both, household-clustered bootstrap (B=10,000)."""
import json, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); FEY = os.path.join(HERE, ".."); LC = os.path.join(FEY, "llm_costo"); OUT = os.path.join(LC, "out")
PRICE = {"claude-haiku-5-5": (0.10, 0.50), "claude-opus-5-5": (4.0, 20.0), "claude-fable-5-2": (8.0, 40.0), "claude-sonnet-5-5": (2.0, 10.0)}   # USD per MTok list; batch = x0.5
MODELS = ["claude-haiku-5-5", "claude-opus-5-5", "claude-fable-5-2"]
def run(city):
    if city == "conc":
        os.chdir(os.path.join(FEY, "gran_concepcion")); sys.path.insert(0, LC); import llm_vs_feynman as T
        v, cells, cid, FM, arrivals, MODES = T.load_feynman(); trips = T.build_sets(v, cid, arrivals, 300)
        te = v[~v.ajuste].reset_index(drop=True); te = te.iloc[np.random.default_rng(0).permutation(len(te))[:300]]; hh = te.hogar.values
        sonnet_files = ["cache_claude-sonnet-5-5_fs30.jsonl", "cache_claude-sonnet-5-5_fs30_ext_anthropic.jsonl"]
    else:
        sys.path.insert(0, LC); import llm_vs_feynman_tc as T
        v, nc, FM, arrivals, SP = T.load_feynman(); trips = T.build_sets(v, arrivals, 300); hh = np.array([t["hh"] for t in trips]); sonnet_files = ["cache_tc_claude-sonnet-5-5_fs30.jsonl"]
    K = T.K_DEST; KEYS = [f"D{j+1}|{m}" for j in range(K) for m in ("walk", "bike", "car")]
    def load(files):
        D, tin, tout, bad = {}, [], [], 0
        for f in files:
            if not os.path.exists(os.path.join(OUT, f)): continue
            for ln in open(os.path.join(OUT, f)):
                r = json.loads(ln)
                if "text" not in r: continue
                tin.append(r.get("tin") or 0); tout.append(r.get("tout") or 0)
                try:
                    d = json.loads(re.search(r"\{.*\}", r["text"], re.S).group(0)); p = np.array([float(d[k]) for k in KEYS])
                    if not (np.isfinite(p).all() and p.sum() > 0 and (p >= 0).all()): raise ValueError
                    D.setdefault(r["i"], p / p.sum())
                except Exception: bad += 1
        return D, tin, tout, bad
    tidx = lambda t: t["true_d"] * 3 + t["true_m"]
    def ll(p, i, floor=1e-4): p = np.maximum(p, floor); p = p / p.sum(); return float(np.log(p[tidx(trips[i])]))
    def top1(p, i): return bool(p.argmax() == tidx(trips[i]))
    eng = {i: float(np.log(T.softmax(T.feynman_logits(FM["PI"], trips[i]["o"], trips[i]["dests"]).ravel())[tidx(trips[i])])) for i in range(300)}
    def cboot(x, g, B=10000, seed=1):
        rng = np.random.default_rng(seed); u, inv = np.unique(g, return_inverse=True); k = len(u); sx = np.bincount(inv, weights=x, minlength=k); sn = np.bincount(inv, minlength=k).astype(float)
        ids = rng.integers(0, k, (B, k)); return sx[ids].sum(1) / sn[ids].sum(1)
    def summ(x, g): m = cboot(np.asarray(x, float), g); return [float(np.mean(x)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
    S, _, _, _ = load(sonnet_files); res = {"city": city, "models": {}}
    for model in MODELS:
        D, tin, tout, bad = load([f"cache_{city}_{model}_fs30.jsonl"])
        if not D and not tin: continue
        idx = sorted(D); idx_s = [i for i in idx if i in S]; g = hh[idx]; pin, pout = PRICE[model]
        r = {"n_answered": len(idx), "parse_failures": bad, "mean_tokens_in": float(np.mean(tin)), "mean_tokens_out": float(np.mean(tout)),
             "usd_per_decision_list": float((np.mean(tin) * pin + np.mean(tout) * pout) / 1e6), "usd_per_decision_batch": float((np.mean(tin) * pin + np.mean(tout) * pout) / 2e6),
             "ll": summ([ll(D[i], i) for i in idx], g), "top1": float(np.mean([top1(D[i], i) for i in idx])), "engine_ll_same_trips": float(np.mean([eng[i] for i in idx])),
             "model_minus_engine": summ([ll(D[i], i) - eng[i] for i in idx], g), "latency_note": "batch runs: per-call latency not observed"}
        if idx_s: r["n_with_sonnet"] = len(idx_s); r["model_minus_sonnet"] = summ([ll(D[i], i) - ll(S[i], i) for i in idx_s], hh[idx_s]); r["sonnet_ll_same_trips"] = float(np.mean([ll(S[i], i) for i in idx_s]))
        res["models"][model] = r
    res["sonnet_ll_all"] = summ([ll(S[i], i) for i in sorted(S)], hh[sorted(S)]) if S else None
    return res
out = {c: run(c) for c in ("conc", "tc")}
json.dump(out, open(os.path.join(HERE, "e5_more_llms.json"), "w"), indent=1); print(json.dumps(out, indent=1)[:3000])
