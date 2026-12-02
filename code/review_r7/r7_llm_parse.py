"""r7_p18.py <conc|tc>: R7 P1.8. Stored LLM caches only (no API call): share of unparseable responses, LL on all requested trips with uniform fallback ln(1/30)
vs LL on parsed trips only; probabilities floored at 1e-4 as in the published scripts. Run from feynman/ (FEYNMAN_DIR)."""
import json, os, sys
import numpy as np
FEY = os.environ["FEYNMAN_DIR"]; LC = os.path.join(FEY, "llm_costo"); OUT = os.path.join(LC, "out"); city = sys.argv[1]; sys.path.insert(0, LC)
if city == "conc":
    os.chdir(os.path.join(FEY, "gran_concepcion")); import llm_vs_feynman as T
    v, cells, cid, FM, arrivals, MODES = T.load_feynman(); mk = lambda n: T.build_sets(v, cid, arrivals, n)
    files = {"Haiku 4.5, zero-shot": ["cache_claude-haiku-4-5.jsonl"], "Haiku 4.5, 30-shot": ["cache_claude-haiku-4-5_fs30.jsonl"], "Sonnet 5.5, zero-shot": ["cache_claude-sonnet-5-5.jsonl"],
             "Sonnet 5.5, 30-shot (first 200)": ["cache_claude-sonnet-5-5_fs30.jsonl"], "Sonnet 5.5, 30-shot (extension)": ["cache_claude-sonnet-5-5_fs30_ext_anthropic.jsonl"],
             "Haiku 5.5, 30-shot": ["cache_conc_claude-haiku-5-5_fs30.jsonl"], "Opus 5.5, 30-shot": ["cache_conc_claude-opus-5-5_fs30.jsonl"]}
    other = {"Sonnet 5.5, permuted option order": "cache_conc_perm3.jsonl", "Sonnet 5.5, first attempt max_tokens=900 (discarded, rerun)": "cache_sonnet55_failed_max900.jsonl"}
else:
    import llm_vs_feynman_tc as T
    v, nc, FM, arrivals, SP = T.load_feynman(); mk = lambda n: T.build_sets(v, arrivals, n)
    files = {"Sonnet 5.5, 30-shot": ["cache_tc_claude-sonnet-5-5_fs30.jsonl"], "Haiku 5.5, 30-shot": ["cache_tc_claude-haiku-5-5_fs30.jsonl"], "Opus 5.5, 30-shot": ["cache_tc_claude-opus-5-5_fs30.jsonl"]}
    other = {"Sonnet 5.5, reversed option order": "cache_tc_claude-sonnet-5-5_fs30_reversed.jsonl", "Sonnet 5.5, permuted option order": "cache_tc_perm3.jsonl"}
read = lambda f: [json.loads(l) for l in open(os.path.join(OUT, f))]
U = float(np.log(1 / (T.K_DEST * 3))); res = {"city": city, "uniform_ll": U, "models": {}, "parse_only": {}}
allf = [read(f) for fl in files.values() for f in fl]; nmax = max(r["i"] for L in allf for r in L) + 1; trips = mk(nmax); small = mk(150)
assert all(small[i]["true_d"] == trips[i]["true_d"] and list(small[i]["dests"]) == list(trips[i]["dests"]) for i in range(150)), "trip sets are not nested"
for name, fl in files.items():
    R = [r for f in fl for r in read(f)]; ok, lla, llv = 0, [], []
    for r in R:
        t = trips[r["i"]]; p = T.parse(r.get("text") or "")
        if p is None: lla.append(U)
        else: x = float(np.log(p[t["true_d"] * 3 + t["true_m"]])); ok += 1; lla.append(x); llv.append(x)
    res["models"][name] = {"requested": len(R), "unparseable": len(R) - ok, "pct_unparseable": 100 * (len(R) - ok) / len(R), "LL_all_uniform_fallback": float(np.mean(lla)), "LL_valid": float(np.mean(llv)) if llv else None,
                           "stop_max_tokens": sum(r.get("stop") == "max_tokens" for r in R)}
    print(city, name, res["models"][name], flush=True)
for name, f in other.items():
    R = read(f); bad = sum(T.parse(r.get("text") or "") is None for r in R)
    res["parse_only"][name] = {"requested": len(R), "unparseable": bad, "pct_unparseable": 100 * bad / len(R)}; print(city, name, res["parse_only"][name], flush=True)
json.dump(res, open(os.environ["OUTJ"], "w"), indent=1)
