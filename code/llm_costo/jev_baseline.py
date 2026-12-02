"""
jev_baseline.py -- Jev (TypeSafe decision model, via OpenRouter alpha Decisions endpoint) on the same 30-option
destination+mode task as llm_vs_feynman.py.  Jev returns a probability per option, so log-lik is comparable.
Same trips (seed 0) and same solved local examples (seed 123) as the LLM runs.

Run from feynman/gran_concepcion (venv with h3, pyarrow, scipy), with OPENROUTER_API_KEY in the environment:
    python ../llm_costo/jev_baseline.py --n 20 --fewshot 30 --max-usd 0.5
    python ../llm_costo/jev_baseline.py --n 500 --fewshot 30 --max-usd 2
"""
import argparse, json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm_vs_feynman as L

URL = "https://openrouter.ai/api/alpha/decisions"
MODEL = "typesafe/jev-1.13"
MODES = ("walk", "bike", "car")
KEYS = [f"D{j+1}|{m}" for j in range(L.K_DEST) for m in MODES]


def ask(t, SP, arrivals, shots, key):
    state = (L.examples_block(shots, SP, arrivals) if shots else "") + \
        "Trip to predict. Candidate destinations with network distances per mode:\n" + "\n".join(L.rows_of(t, SP, arrivals))
    body = {"model": MODEL, "state": state, "questions": {"trip": {
        "type": "choice",
        "instructions": "Which destination and travel mode did this resident actually choose for this trip?",
        "criteria": {k: f"Destination {k.split('|')[0]} reached by {k.split('|')[1]}" for k in KEYS}}}}
    req = urllib.request.Request(URL, json.dumps(body).encode(),
                                 {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    t0 = time.time()
    for att in range(4):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=120)); break
        except Exception as e:
            if att == 3: return dict(error=str(e), sec=time.time() - t0)
            time.sleep(2 ** (att + 1))
    u = r.get("usage", {}); a = r.get("answers", {}).get("trip", {})
    return dict(probs=a.get("probabilities"), choice=a.get("choice"), tin=u.get("input_tokens"),
                tout=u.get("output_tokens"), cost=u.get("cost"), sec=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500); ap.add_argument("--fewshot", type=int, default=0)
    ap.add_argument("--max-usd", type=float, default=2.0); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    key = os.environ.get("OPENROUTER_API_KEY"); assert key, "set OPENROUTER_API_KEY"
    v, cells, cid, FM, arrivals, _ = L.load_feynman()
    trips = L.build_sets(v, cid, arrivals, a.n)
    SP = FM["SP"]["Cs"]
    shots = L.build_sets(v, cid, arrivals, a.fewshot, seed=123, fit=True) if a.fewshot else None
    tag = f"_fs{a.fewshot}" if a.fewshot else ""
    cache = os.path.join(L.OUT, f"cache_jev{tag}.jsonl"); done = {}
    if os.path.exists(cache):
        for ln in open(cache):
            r = json.loads(ln); done[r["i"]] = r
    todo = [i for i in range(len(trips)) if i not in done]
    spent = sum(r.get("cost") or 0 for r in done.values())
    print(f"[jev] {len(done)} cached, {len(todo)} to call, spent so far ${spent:.4f}")

    def work(i): return i, ask(trips[i], SP, arrivals, shots, key)
    with ThreadPoolExecutor(a.workers) as ex, open(cache, "a") as fh:
        for i, r in ex.map(work, todo):
            r["i"] = i; fh.write(json.dumps(r) + "\n"); fh.flush(); done[i] = r
            spent += r.get("cost") or 0
            if spent > a.max_usd: print("budget cap reached"); ex.shutdown(cancel_futures=True); break
    idx = sorted(i for i in done if i < len(trips) and done[i].get("probs"))
    P = []
    for i in idx:
        p = np.array([float(done[i]["probs"].get(k, 0.0)) for k in KEYS]); p = np.maximum(p, 1e-4); P.append(p / p.sum())
    sub = [trips[i] for i in idx]
    ll, m = L.metrics(P, sub)
    m.update(n=len(idx), failed=len(done) - len(idx), sec_per_decision=float(np.mean([done[i]["sec"] for i in idx])),
             tokens_in=float(np.mean([done[i]["tin"] or 0 for i in idx])),
             tokens_out=float(np.mean([done[i]["tout"] or 0 for i in idx])),
             usd_per_decision=float(np.mean([done[i].get("cost") or 0 for i in idx])))
    for imp in ("PI", "SPpen", "SP"):
        Fp = [L.softmax(L.feynman_logits(FM[imp], t["o"], t["dests"]).ravel()) for t in sub]
        lf, mf = L.metrics(Fp, sub)
        m[f"feynman_{imp}"] = mf; m[f"gain_vs_{imp}"] = L.boot(ll - lf)
    print(json.dumps(m, indent=1))
    json.dump(m, open(os.path.join(L.OUT, f"results_jev{tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
