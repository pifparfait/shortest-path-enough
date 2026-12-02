"""
llm_vs_feynman.py -- cost and accuracy of Feynman (path-integral joint destination+mode model) vs. an LLM
as the decision engine of an agent.  Decision: joint destination + mode choice, Gran Concepcion EOD 2015.

Run from feynman/gran_concepcion (needs the project venv: h3, pyarrow, scipy, matplotlib):

    python ../llm_costo/llm_vs_feynman.py --dry-run                      # prompts + token estimate, NO API calls
    export PARLEY_API_KEY=...                                            # in ~/.zshrc, never in a file
    python ../llm_costo/llm_vs_feynman.py --n 500 --models claude-haiku-4-5 --max-usd 5
    python ../llm_costo/llm_vs_feynman.py --n 150 --models claude-sonnet-5-5 --max-usd 10

Design (fixed before looking at any LLM output):
  * Test trips = held-out households (same split as E2).  Each trip is turned into a choice set of
    K=10 destination cells (the true one + 9 distractors drawn proportionally to fit-set arrivals,
    independent of any impedance) x 3 modes = 30 options.  All models are scored on the SAME 30 options.
  * Feynman models: nested/MNL joint model of E2 (mu=1) with the stored parameters; A_d refitted by fixed
    point on fit trips.  PI = path integral (free energy), SPpen = penalised shortest path, SP = shortest path.
  * LLM: sees origin->candidate network distances per mode (plain shortest path, no Feynman quantity) and the
    number of fit-sample arrivals at each candidate; returns a probability for each of the 30 options.
  * Metrics: mean log-lik of the true option (uniform = -ln 30), top-1 option accuracy, destination top-1,
    mode accuracy; paired bootstrap CI vs PI.  Cost: seconds, tokens and USD per decision.
"""
import argparse, json, os, re, sys, time, pickle, urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GC = os.getcwd()
sys.path.insert(0, GC)
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)

BASE = os.environ.get("LLM_BASE_URL", "")  # OpenAI-compatible endpoint used for the Concepción runs
# USD per 1M tokens (input, output).  REFERENCE list prices -- edit if Parley bills differently or not at all.
PRICES = {"claude-haiku-4-5": (1.0, 5.0), "claude-sonnet-5-5": (3.0, 15.0)}
MODE_EN = {"a pie": "walk", "bici": "bike", "auto": "car"}
K_DEST = 10


# ------------------------------------------------------------------ Feynman side
def load_feynman():
    import run_eod_e2 as X, run_eod as E
    v, cells, _ = X.prep()
    cid = {c: k for k, c in enumerate(cells)}; nc = len(cells)
    tr, te, chosen, _ = pickle.load(open(os.path.join(GC, "e2_stage1.pkl"), "rb"))
    res = json.load(open(os.path.join(GC, "res_eod_e2_am1.json")))["models"]

    def Cs_for(imp):
        out = []
        for m in X.MODES:
            c = chosen[m][imp]; p = c["path"]
            if imp == "SPpen" and m == "a pie":  # amendment 1: walk SPpen uses logdeg lambda=2
                p = os.path.join(GC, "data", "e2am1_a_pie_sp_logdeg_2.0.npy")
            if not os.path.exists(p):
                p = os.path.join(GC, "data", f"e2_{m.replace(' ', '_')}_{c['kind']}_{c['param']}.npy")
                if not os.path.exists(p):  # SP / PI naming used in data/: pi_1.0 etc.
                    p = os.path.join(GC, "data", f"e2_{m.replace(' ', '_')}_{c['kind']}_{c['param']}.npy")
            C = np.load(p).astype(float); out.append(np.where(np.isfinite(C), C, 1e3))
        return out

    models = {}
    Ttr = [tr[m] for m in X.MODES]; Ttot = sum(Ttr); Dj = Ttot.sum(0) + E.ALPHA
    for imp in ("PI", "SPpen", "SP"):
        Cs = Cs_for(imp); theta = np.array(res[f"{imp}/mnl"]["theta"])
        _, A = X.conc_ll(theta, Cs, Ttr, Dj, 1.0)
        models[imp] = dict(Cs=Cs, theta=theta, logA=np.log(A))
    return v, cells, cid, models, Ttot.sum(0), X.MODES


def feynman_logits(M, o, dests):
    """(len(dests), 3) joint log-weights logA_d + V_m(o,d), mu=1."""
    th = M["theta"]; asc = (0.0, th[0], th[1]); beta = th[2:5]
    return np.stack([asc[k] - beta[k] * M["Cs"][k][o, dests] for k in range(3)], 1) + M["logA"][dests][:, None]


def softmax(x):
    x = x - x.max(); e = np.exp(x); return e / e.sum()


# ------------------------------------------------------------------ choice sets
def build_sets(v, cid, arrivals, n, seed=0, fit=False):
    rng = np.random.default_rng(seed)
    te = (v[v.ajuste] if fit else v[~v.ajuste]).reset_index(drop=True)
    te = te.iloc[rng.permutation(len(te))[:n]]
    pop = arrivals / arrivals.sum(); trips = []
    for _, r in te.iterrows():
        o, d = cid[r.oc], cid[r.dc]
        cand = {d}
        while len(cand) < K_DEST:
            x = int(rng.choice(len(pop), p=pop))
            if x != o: cand.add(x)
        cand = list(cand); rng.shuffle(cand)
        trips.append(dict(o=o, dests=cand, true_d=cand.index(d), true_m=["a pie", "bici", "auto"].index(r.modo)))
    return trips


# ------------------------------------------------------------------ LLM side
def rows_of(t, SP, arrivals):
    return [f"D{j+1}: walk {SP[0][t['o'], d]:.2f} km | bike {SP[1][t['o'], d]:.2f} km | "
            f"car {SP[2][t['o'], d]:.2f} km | popularity {int(arrivals[d])} observed arrivals"
            for j, d in enumerate(t["dests"])]


def examples_block(shots, SP, arrivals):
    out = ["Here are real trips made by other residents of Greater Concepcion, with the option each one actually chose:\n"]
    for i, t in enumerate(shots, 1):
        out.append(f"Example {i}:\n" + "\n".join(rows_of(t, SP, arrivals)) +
                   f"\nActual choice: D{t['true_d']+1}|{('walk','bike','car')[t['true_m']]}\n")
    return "\n".join(out) + "\nNow the new trip.\n\n"


def make_prompt(t, SP, arrivals, shots=None):
    pre = examples_block(shots, SP, arrivals) if shots else ""
    rows = []
    for j, d in enumerate(t["dests"]):
        rows.append(f"D{j+1}: walk {SP[0][t['o'], d]:.2f} km | bike {SP[1][t['o'], d]:.2f} km | "
                    f"car {SP[2][t['o'], d]:.2f} km | popularity {int(arrivals[d])} observed arrivals")
    opts = ", ".join(f'"D{j+1}|{m}"' for j in range(K_DEST) for m in ("walk", "bike", "car"))
    return pre + ("A person living in Greater Concepcion, Chile, makes one trip. They can go to one of ten candidate "
            "places by walking, cycling or driving. Network distances along the road network from their origin, "
            "and how popular each place is as a trip destination in a survey sample, are:\n\n" + "\n".join(rows) +
            "\n\nGive the probability that this person's actual trip is each of the 30 destination-mode options. "
            f"Probabilities must sum to 1. Answer with a single JSON object with exactly these keys: {opts}. "
            "No other text.")


def call(model, prompt, key):
    body = json.dumps({"model": model, "temperature": 0, "max_tokens": 6000,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(BASE + "/chat/completions", body, {"Authorization": f"Bearer {key}",
                                                                      "Content-Type": "application/json"})
    t0 = time.time()
    for att in range(4):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=120)); break
        except Exception as e:
            if att == 3: return dict(error=str(e), sec=time.time() - t0)
            time.sleep(2 ** (att + 1))
    u = r.get("usage", {})
    tin = u.get("prompt_tokens")
    if not tin or tin < len(prompt) / 16:  # Parley under-reports (cached tokens): estimate 4 chars/token
        tin = len(prompt) // 4
    return dict(text=r["choices"][0]["message"]["content"], tin=tin, tout=u.get("completion_tokens"),
                sec=time.time() - t0)


def parse(text):
    p = np.full(K_DEST * 3, np.nan)
    try:
        d = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
        for j in range(K_DEST):
            for k, m in enumerate(("walk", "bike", "car")):
                p[j * 3 + k] = float(d[f"D{j+1}|{m}"])
    except Exception:
        return None
    if np.isnan(p).any() or p.sum() <= 0: return None
    p = np.maximum(p, 1e-4); return p / p.sum()


# ------------------------------------------------------------------ metrics
def metrics(P, trips):
    ll, top1, dtop, mtop = [], [], [], []
    for p, t in zip(P, trips):
        p = np.asarray(p).reshape(K_DEST, 3); ll.append(np.log(p[t["true_d"], t["true_m"]]))
        top1.append(np.unravel_index(p.argmax(), p.shape) == (t["true_d"], t["true_m"]))
        dtop.append(p.sum(1).argmax() == t["true_d"]); mtop.append(p.sum(0).argmax() == t["true_m"])
    return np.array(ll), dict(ll=float(np.mean(ll)), top1=float(np.mean(top1)), dest_top1=float(np.mean(dtop)),
                              mode_acc=float(np.mean(mtop)))


def boot(diff, B=2000, seed=0):
    rng = np.random.default_rng(seed); n = len(diff)
    s = [diff[rng.integers(0, n, n)].mean() for _ in range(B)]
    return float(diff.mean()), [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500); ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--max-usd", type=float, default=5.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--fewshot", type=int, default=0, help="number of solved local trips in the prompt")
    a = ap.parse_args()

    v, cells, cid, FM, arrivals, MODES = load_feynman()
    trips = build_sets(v, cid, arrivals, a.n)
    SP = FM["SP"]["Cs"]
    shots = build_sets(v, cid, arrivals, a.fewshot, seed=123, fit=True) if a.fewshot else None
    tag = f"_fs{a.fewshot}" if a.fewshot else ""
    # ---- Feynman: score + time
    F, ftime = {}, {}
    for imp, M in FM.items():
        t0 = time.time()
        F[imp] = [softmax(feynman_logits(M, t["o"], t["dests"]).ravel()) for t in trips]
        ftime[imp] = (time.time() - t0) / len(trips)
    results = {"n": len(trips), "uniform_ll": float(-np.log(K_DEST * 3)), "feynman": {}, "llm": {}}
    lls = {}
    for imp in F:
        lls[imp], m = metrics(F[imp], trips); m["sec_per_decision"] = ftime[imp]; m["usd_per_decision"] = 0.0
        results["feynman"][imp] = m; print("Feynman", imp, m)

    if a.dry_run or not a.models:
        print("\nEXAMPLE PROMPT:\n" + make_prompt(trips[0], SP, arrivals, shots))
        print(f"\nprompt chars ~{len(make_prompt(trips[0], SP, arrivals, shots))} (~{len(make_prompt(trips[0], SP, arrivals, shots))//4} tokens in, ~600 out)")
        json.dump(results, open(os.path.join(OUT, "results_dry.json"), "w"), indent=1); return

    key = os.environ.get("PARLEY_API_KEY"); assert key, "set PARLEY_API_KEY"
    for model in a.models:
        cache = os.path.join(OUT, f"cache_{model}{tag}.jsonl"); done = {}
        if os.path.exists(cache):
            for ln in open(cache):
                r = json.loads(ln); done[r["i"]] = r
        pin, pout = PRICES.get(model, (0, 0)); spent = sum((r.get("tin") or 0) * pin + (r.get("tout") or 0) * pout
                                                         for r in done.values()) / 1e6
        todo = [i for i in range(len(trips)) if i not in done]
        print(f"[{model}] {len(done)} cached, {len(todo)} to call, spent so far ${spent:.3f}")

        def work(i):
            return i, call(model, make_prompt(trips[i], SP, arrivals, shots), key)
        with ThreadPoolExecutor(a.workers) as ex, open(cache, "a") as fh:
            for i, r in ex.map(work, todo):
                r["i"] = i; fh.write(json.dumps(r) + "\n"); fh.flush(); done[i] = r
                spent += ((r.get("tin") or 0) * pin + (r.get("tout") or 0) * pout) / 1e6
                if spent > a.max_usd: print("budget cap reached"); ex.shutdown(cancel_futures=True); break
        idx = sorted(i for i in done if "text" in done[i])
        P, bad = [], 0
        for i in idx:
            p = parse(done[i]["text"]); bad += p is None
            P.append(p if p is not None else np.full(K_DEST * 3, 1 / (K_DEST * 3)))
        sub = [trips[i] for i in idx]
        ll, m = metrics(P, sub)
        m.update(n=len(idx), parse_fail=bad,
                 sec_per_decision=float(np.mean([done[i]["sec"] for i in idx])),
                 tokens_in=float(np.mean([done[i]["tin"] or 0 for i in idx])),
                 tokens_out=float(np.mean([done[i]["tout"] or 0 for i in idx])))
        m["usd_per_decision"] = (m["tokens_in"] * pin + m["tokens_out"] * pout) / 1e6
        # calibrated variant: p**alpha renormalised; alpha fitted on the first half of the trips, scored on the second
        h = len(P) // 2; Pm = np.array(P)
        tmp = lambda a: (lambda Q: Q / Q.sum(1, keepdims=True))(Pm ** a)
        best = max(np.linspace(0.05, 1.5, 59), key=lambda a: metrics(tmp(a)[:h], sub[:h])[1]["ll"])
        m["calibrated"] = dict(alpha=float(best), ll_second_half=metrics(tmp(best)[h:], sub[h:])[1]["ll"],
                               feynman_second_half={imp: metrics([F[imp][i] for i in idx[h:]], sub[h:])[1]["ll"] for imp in F})
        for imp in F:  # paired comparison on the same trips
            m[f"gain_vs_{imp}"] = boot(ll - lls[imp][idx])
        m["feynman_on_same_trips"] = {imp: metrics([F[imp][i] for i in idx], sub)[1] for imp in F}
        results["llm"][model] = m; print(model, json.dumps(m, indent=1))
    json.dump(results, open(os.path.join(OUT, "results_" + "_".join(a.models) + tag + ".json"), "w"), indent=1)
    figure(results, "_".join(a.models) + tag)


def figure(R, tag="all"):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    names = [f"Feynman {k}" for k in R["feynman"]] + list(R["llm"])
    rows = list(R["feynman"].values()) + list(R["llm"].values())
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ax[0].barh(names, [r["ll"] for r in rows]); ax[0].axvline(R["uniform_ll"], color="k", ls="--", lw=1)
    ax[0].set_xlabel("Mean log-likelihood of the chosen option (30 options)"); ax[0].set_title("Accuracy")
    ax[1].barh(names, [max(r["sec_per_decision"], 1e-6) for r in rows]); ax[1].set_xscale("log")
    ax[1].set_xlabel("Seconds per decision"); ax[1].set_title("Time"); ax[1].set_yticklabels([])
    ax[2].barh(names, [r["usd_per_decision"] * 1e3 for r in rows]); ax[2].set_xlabel("USD per 1,000 decisions")
    ax[2].set_title("Money (reference list prices)"); ax[2].set_yticklabels([])
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"llm_vs_feynman_{tag}.png"), dpi=200)


if __name__ == "__main__":
    main()
