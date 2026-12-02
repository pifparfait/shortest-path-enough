"""
llm_vs_feynman_tc.py -- E10: replicate llm_vs_feynman.py (few-shot 30) on Twin Cities (TBI 2023, E2B split) with the Anthropic API directly.
Same design as the Concepcion version: test trips from held-out households, choice set = true destination + 9 drawn by popularity (fit-set
arrivals) x 3 modes = 30 options, LLM sees plain shortest-path km per mode + popularity, Feynman models (E2B PI / SP-penalised / SP, MNL mu=1,
common A_d, as in the original) scored on the same 30 options.  Extra rows (flagged): E2B per-mode-attractiveness model (b2 / M1 of E8).
The API key is read from ../../.env (ANTHROPIC_API_KEY), never printed or logged.

    python llm_vs_feynman_tc.py --dry-run
    python llm_vs_feynman_tc.py --n 200 --max-usd 6
"""
import argparse, json, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); FEY = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(FEY, "heterogeneity_surveys"))
import e8_data as D, e8_lib as LB          # sets sys.path for gran_concepcion code
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
MODEL = "claude-sonnet-5-5"; PRICE = (3.0, 15.0)      # USD per 1M tokens (input, output): reference list prices
K_DEST = 10; MODES = ("a pie", "bici", "auto")


def load_feynman():
    import run_eod_e2 as X
    v, Cs_all, nc = D.load("tc")
    fit = v[v.ajuste]
    Ttr = [np.zeros((nc, nc)) for _ in range(3)]
    for m in range(3):
        f = fit[fit.m == m]; np.add.at(Ttr[m], (f.o.values, f.d.values), 1)
    Ttot = sum(Ttr); Dj = Ttot.sum(0) + 0.5
    sp = [np.load(os.path.join(D.TCD, "data", n + ".npy")).astype(float) for n in ("e2b_a_pie_sp_None", "e2b_bici_sp_None", "e2b_auto_sp_None")]
    Cs_all["SP"] = [np.where(np.isfinite(C), C, 1e3) for C in sp]
    r1 = json.load(open(os.path.join(D.TCD, "res_e2b.json")))["models"]; r2 = json.load(open(os.path.join(D.TCD, "res_e2b_am1.json")))["models"]
    models = {}
    for imp in ("PI", "SPpen", "SP"):
        theta = np.array(r1[f"{imp}/mnl"]["theta"]); _, A = X.conc_ll(theta, Cs_all[imp], [Ttr[0], Ttr[1], Ttr[2]], Dj, 1.0)
        models[imp] = dict(kind="mnl", Cs=Cs_all[imp], theta=theta, logA=np.log(A))
    for imp in ("PI", "SPpen"):                       # extra: per-mode attractiveness (b2 = M1)
        b = r2[f"{imp}/b2"]["betas"]; M = LB.Model(Cs_all[imp], dict(o=fit.o.values, d=fit.d.values, m=fit.m.values, s=np.zeros(len(fit), int)), 1, "M1", nc)
        f = M.fit(np.array([b["walk"], b["bike"], b["car"]]), np.zeros(3), log=lambda *a: None)
        models[imp + "-b2"] = dict(kind="b2", Cs=Cs_all[imp], beta=f["beta"][0], logA=np.log(f["A"]))
    return v, nc, models, Ttot.sum(0), Cs_all["SP"]


def feynman_logits(M, o, dests):
    if M["kind"] == "mnl":
        th = M["theta"]; asc = (0.0, th[0], th[1]); beta = th[2:5]
        return np.stack([asc[k] - beta[k] * M["Cs"][k][o, dests] for k in range(3)], 1) + M["logA"][dests][:, None]
    return np.stack([M["logA"][dests, k] - M["beta"][k] * M["Cs"][k][o, dests] for k in range(3)], 1)


def softmax(x): x = x - x.max(); e = np.exp(x); return e / e.sum()


def build_sets(v, arrivals, n, seed=0, fit=False):
    rng = np.random.default_rng(seed)
    te = (v[v.ajuste] if fit else v[~v.ajuste]).reset_index(drop=True); te = te.iloc[rng.permutation(len(te))[:n]]
    pop = arrivals / arrivals.sum(); trips = []
    for _, r in te.iterrows():
        o, d = int(r.o), int(r.d); cand = {d}
        while len(cand) < K_DEST:
            x = int(rng.choice(len(pop), p=pop))
            if x != o: cand.add(x)
        cand = list(cand); rng.shuffle(cand)
        trips.append(dict(o=o, dests=cand, true_d=cand.index(d), true_m=int(r.m), hh=int(r.hh)))
    return trips


def rows_of(t, SP, arrivals):
    return [f"D{j+1}: walk {min(SP[0][t['o'], d], 999):.2f} km | bike {min(SP[1][t['o'], d], 999):.2f} km | "
            f"car {min(SP[2][t['o'], d], 999):.2f} km | popularity {int(arrivals[d])} observed arrivals" for j, d in enumerate(t["dests"])]


def examples_block(shots, SP, arrivals):
    out = ["Here are real trips made by other residents of the Minneapolis-Saint Paul area, with the option each one actually chose:\n"]
    for i, t in enumerate(shots, 1):
        out.append(f"Example {i}:\n" + "\n".join(rows_of(t, SP, arrivals)) + f"\nActual choice: D{t['true_d']+1}|{('walk','bike','car')[t['true_m']]}\n")
    return "\n".join(out) + "\nNow the new trip.\n\n"


def make_prompt(t, SP, arrivals, shots=None):
    pre = examples_block(shots, SP, arrivals) if shots else ""
    opts = ", ".join(f'"D{j+1}|{m}"' for j in range(K_DEST) for m in ("walk", "bike", "car"))
    return pre + ("A person living in the Minneapolis-Saint Paul area (Hennepin and Ramsey counties, Minnesota), makes one trip. They can go to one of ten "
            "candidate places (census block groups) by walking, cycling or driving. Network distances along the road network from their origin, "
            "and how popular each place is as a trip destination in a survey sample, are:\n\n" + "\n".join(rows_of(t, SP, arrivals)) +
            "\n\nGive the probability that this person's actual trip is each of the 30 destination-mode options. "
            f"Probabilities must sum to 1. Answer with a single JSON object with exactly these keys: {opts}. No other text.")


def read_key():
    p = os.path.join(FEY, "..", ".env")
    for ln in open(p):
        if ln.startswith("ANTHROPIC_API_KEY="):
            k = ln.split("=", 1)[1].strip().strip('"').strip("'")
            return k or None
    return None


def parse(text):
    p = np.full(K_DEST * 3, np.nan)
    try:
        d = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
        for j in range(K_DEST):
            for k, m in enumerate(("walk", "bike", "car")): p[j * 3 + k] = float(d[f"D{j+1}|{m}"])
    except Exception: return None
    if np.isnan(p).any() or p.sum() <= 0: return None
    p = np.maximum(p, 1e-4); return p / p.sum()


def metrics(P, trips):
    ll, top1, dtop, mtop = [], [], [], []
    for p, t in zip(P, trips):
        p = np.asarray(p).reshape(K_DEST, 3); ll.append(np.log(p[t["true_d"], t["true_m"]]))
        top1.append(np.unravel_index(p.argmax(), p.shape) == (t["true_d"], t["true_m"])); dtop.append(p.sum(1).argmax() == t["true_d"]); mtop.append(p.sum(0).argmax() == t["true_m"])
    return np.array(ll), dict(ll=float(np.mean(ll)), top1=float(np.mean(top1)), dest_top1=float(np.mean(dtop)), mode_acc=float(np.mean(mtop)))


def boot(diff, B=2000, seed=0):
    rng = np.random.default_rng(seed); n = len(diff); s = [diff[rng.integers(0, n, n)].mean() for _ in range(B)]
    return float(diff.mean()), [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=200); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-usd", type=float, default=6.0); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--fewshot", type=int, default=30)
    a = ap.parse_args()
    v, nc, FM, arrivals, SP = load_feynman()
    trips = build_sets(v, arrivals, a.n); shots = build_sets(v, arrivals, a.fewshot, seed=123, fit=True)
    F, ftime = {}, {}
    for imp, M in FM.items():
        t0 = time.time(); F[imp] = [softmax(feynman_logits(M, t["o"], t["dests"]).ravel()) for t in trips]; ftime[imp] = (time.time() - t0) / len(trips)
    results = {"n": len(trips), "uniform_ll": float(-np.log(K_DEST * 3)), "feynman": {}, "llm": {}}; lls = {}
    for imp in F:
        lls[imp], m = metrics(F[imp], trips); m["sec_per_decision"] = ftime[imp]; m["usd_per_decision"] = 0.0; results["feynman"][imp] = m; print("Feynman", imp, {k: round(x, 4) for k, x in m.items()})
    prompt0 = make_prompt(trips[0], SP, arrivals, shots)
    if a.dry_run:
        print(prompt0[-1800:]); print("chars", len(prompt0), "~tokens", len(prompt0) // 4); return
    key = read_key()
    if not key: print("ANTHROPIC_API_KEY missing or empty in .env: stopping E10."); sys.exit(2)
    import anthropic
    client = anthropic.Anthropic(api_key=key, max_retries=3, timeout=180)
    cache = os.path.join(OUT, f"cache_tc_{MODEL}_fs{a.fewshot}.jsonl"); done = {}
    if os.path.exists(cache):
        for ln in open(cache): r = json.loads(ln); done[r["i"]] = r
    cost = lambda r: ((r.get("tin") or 0) * PRICE[0] + (r.get("tout") or 0) * PRICE[1]) / 1e6
    spent = sum(cost(r) for r in done.values())
    def call(i):
        t0 = time.time()
        try:
            r = client.messages.create(model=MODEL, max_tokens=4000, messages=[{"role": "user", "content": make_prompt(trips[i], SP, arrivals, shots)}])
            txt = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
            return dict(i=i, text=txt, tin=r.usage.input_tokens, tout=r.usage.output_tokens, stop=r.stop_reason, sec=time.time() - t0)
        except Exception as e:
            return dict(i=i, error=type(e).__name__ + ": " + str(e)[:200].replace(key, "***"), sec=time.time() - t0)
    todo = [i for i in range(len(trips)) if i not in done]; print(f"{len(done)} cached, {len(todo)} to call, spent ${spent:.3f}", flush=True)
    fh = open(cache, "a"); aborted = False
    def record(r):
        nonlocal spent
        fh.write(json.dumps(r) + "\n"); fh.flush(); done[r["i"]] = r; spent += cost(r)
    first = todo[:10] if len(done) < 10 else []
    for i in first:
        r = call(i); record(r)
        if "error" in r: print("API error:", r["error"]); sys.exit(3)
    if first:
        per = np.mean([cost(done[i]) for i in first]); proj = per * len(trips)
        print(f"after {len(first)} calls: ${per:.4f}/call, projected ${proj:.2f} for n={len(trips)} (cap ${a.max_usd})", flush=True)
        if proj > a.max_usd: print("projection exceeds the cap: abort (reduce n)"); sys.exit(4)
    todo = [i for i in todo if i not in done]
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {}
        for i in todo: futs[i] = ex.submit(call, i)
        for i, f in futs.items():
            r = f.result(); record(r)
            if spent > a.max_usd: print("budget cap reached"); aborted = True; [g.cancel() for g in futs.values()]; break
    fh.close()
    idx = sorted(i for i in done if "text" in done[i]); P, bad = [], 0
    for i in idx:
        p = parse(done[i]["text"]); bad += p is None; P.append(p if p is not None else np.full(K_DEST * 3, 1 / (K_DEST * 3)))
    sub = [trips[i] for i in idx]; ll, m = metrics(P, sub)
    m.update(n=len(idx), parse_fail=int(bad), errors=int(sum("error" in r for r in done.values())), truncated=int(sum(r.get("stop") == "max_tokens" for r in done.values())),
             sec_per_decision=float(np.mean([done[i]["sec"] for i in idx])), tokens_in=float(np.mean([done[i]["tin"] for i in idx])), tokens_out=float(np.mean([done[i]["tout"] for i in idx])))
    m["usd_per_decision"] = (m["tokens_in"] * PRICE[0] + m["tokens_out"] * PRICE[1]) / 1e6; m["usd_total"] = float(spent)
    h = len(P) // 2; Pm = np.array(P); tmp = lambda al: (lambda Q: Q / Q.sum(1, keepdims=True))(Pm ** al)
    best = max(np.linspace(0.05, 1.5, 59), key=lambda al: metrics(tmp(al)[:h], sub[:h])[1]["ll"])
    m["calibrated"] = dict(alpha=float(best), ll_second_half=metrics(tmp(best)[h:], sub[h:])[1]["ll"], feynman_second_half={imp: metrics([F[imp][i] for i in idx[h:]], sub[h:])[1]["ll"] for imp in F})
    hh = np.array([t["hh"] for t in sub])
    for imp in F:
        d = ll - lls[imp][idx]; m[f"gain_vs_{imp}"] = boot(d)
        u, inv = np.unique(hh, return_inverse=True); sd = np.bincount(inv, weights=d); sn = np.bincount(inv).astype(float); rng = np.random.default_rng(0)
        bs = [sd[j].sum() / sn[j].sum() for j in (rng.integers(0, len(u), len(u)) for _ in range(2000))]
        m[f"gain_vs_{imp}_household_boot"] = [float(d.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]]
    m["feynman_on_same_trips"] = {imp: metrics([F[imp][i] for i in idx], sub)[1] for imp in F}; m["aborted_on_budget"] = aborted
    results["llm"][MODEL] = m; print(json.dumps(m, indent=1))
    json.dump(results, open(os.path.join(OUT, f"results_tc_{MODEL}_fs{a.fewshot}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
