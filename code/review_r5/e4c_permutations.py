"""E4c: Sonnet 5.5 30-shot averaged over several random option orders, Concepcion and Twin Cities (300 trips each). python e4c_permutations.py conc|tc
Orders per trip: original (+ reversed, Twin Cities only) + 3 random permutations (batch runs). Scores: per-order log-lik, mean over orders, and log-lik of the order-averaged probabilities; vs the engine (PI), household-clustered bootstrap."""
import json, os, re, sys
import numpy as np
city = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__)); FEY = os.path.join(HERE, ".."); LC = os.path.join(FEY, "llm_costo"); OUT = os.path.join(LC, "out")
if city == "conc":
    os.chdir(os.path.join(FEY, "gran_concepcion")); sys.path.insert(0, LC); import llm_vs_feynman as T
    v, cells, cid, FM, arrivals, MODES = T.load_feynman(); trips = T.build_sets(v, cid, arrivals, 300)
    te = v[~v.ajuste].reset_index(drop=True); te = te.iloc[np.random.default_rng(0).permutation(len(te))[:300]]; hh = te.hogar.values
    orig_files = ["cache_claude-sonnet-5-5_fs30.jsonl", "cache_claude-sonnet-5-5_fs30_ext_anthropic.jsonl"]
else:
    sys.path.insert(0, LC); import llm_vs_feynman_tc as T
    v, nc, FM, arrivals, SP = T.load_feynman(); trips = T.build_sets(v, arrivals, 300); hh = np.array([t["hh"] for t in trips]); orig_files = ["cache_tc_claude-sonnet-5-5_fs30.jsonl"]
K = T.K_DEST; KEYS = [f"D{j+1}|{m}" for j in range(K) for m in ("walk", "bike", "car")]
def parse(text):
    try:
        d = json.loads(re.search(r"\{.*\}", text, re.S).group(0)); p = np.array([float(d[k]) for k in KEYS])
        return p / p.sum() if (np.isfinite(p).all() and p.sum() > 0 and (p >= 0).all()) else None
    except Exception: return None
orders = {}          # name -> {trip: probs in ORIGINAL destination labels}
D = {}
for f in orig_files:
    for ln in open(os.path.join(OUT, f)):
        r = json.loads(ln)
        if "text" in r:
            p = parse(r["text"])
            if p is not None: D.setdefault(r["i"], p)
orders["original"] = D
if city == "tc":
    D = {}
    for ln in open(os.path.join(OUT, "cache_tc_claude-sonnet-5-5_fs30_reversed.jsonl")):
        r = json.loads(ln); p = parse(r["text"])
        if p is not None: D[r["i"]] = p.reshape(K, 3)[::-1].reshape(-1)
    orders["reversed"] = D
st = json.load(open(os.path.join(OUT, f"{city}_perm3_state.json"))); perms = st["perms"]
for k in range(3):
    D = {}
    for ln in open(os.path.join(OUT, f"cache_{city}_perm3.jsonl")):
        r = json.loads(ln)
        if r["k"] != k: continue
        p = parse(r["text"])
        if p is None: continue
        perm = perms[f"{r['i']}_{k}"]; q = p.reshape(K, 3); back = np.zeros_like(q)
        for pos, dest in enumerate(perm): back[dest] = q[pos]
        D[r["i"]] = back.reshape(-1)
    orders[f"random{k+1}"] = D
idx = sorted(set.intersection(*[set(d) for d in orders.values()])); n = len(idx); names = list(orders); print("trips parsed in all orders:", n, {k: len(v_) for k, v_ in orders.items()})
tidx = lambda t: t["true_d"] * 3 + t["true_m"]
def ll(p, i, floor=1e-4): p = np.maximum(p, floor); p = p / p.sum(); return float(np.log(p[tidx(trips[i])]))
LL = np.array([[ll(orders[o][i], i) for i in idx] for o in names]); g = hh[idx]
ens = np.array([ll(np.mean([orders[o][i] for o in names], 0), i) for i in idx])
eng = np.array([np.log(T.softmax(T.feynman_logits(FM["PI"], trips[i]["o"], trips[i]["dests"]).ravel())[tidx(trips[i])]) for i in idx])
def cboot(x, B=10000, seed=1):
    rng = np.random.default_rng(seed); u, inv = np.unique(g, return_inverse=True); k = len(u); sx = np.bincount(inv, weights=x, minlength=k); sn = np.bincount(inv, minlength=k).astype(float)
    ids = rng.integers(0, k, (B, k)); return sx[ids].sum(1) / sn[ids].sum(1)
def summ(x): m = cboot(np.asarray(x, float)); return [float(np.mean(x)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
mean_orders = LL.mean(0)
res = {"city": city, "n_trips": n, "n_households": int(len(np.unique(g))), "orders": names, "ll_by_order": {o: summ(LL[j]) for j, o in enumerate(names)},
       "ll_mean_over_orders": summ(mean_orders), "ll_order_averaged_probabilities": summ(ens), "engine_PI": summ(eng),
       "engine_minus_sonnet_by_order": {o: summ(eng - LL[j]) for j, o in enumerate(names)}, "engine_minus_sonnet_mean_over_orders": summ(eng - mean_orders), "engine_minus_sonnet_averaged_probs": summ(eng - ens),
       "sd_over_orders_of_trip_ll_mean": float(LL.std(0, ddof=1).mean()), "sd_over_orders_of_mean_ll": float(LL.mean(1).std(ddof=1)),
       "mass_last_position_by_order": {}}
Ptrue = {}
for o in names:
    pass
# position bias in the random runs: mass on the LAST presented position (needs the permutation)
for k in range(3):
    pos_mass = []; top_last = 0; m_ = 0
    for ln in open(os.path.join(OUT, f"cache_{city}_perm3.jsonl")):
        r = json.loads(ln)
        if r["k"] != k: continue
        p = parse(r["text"])
        if p is None: continue
        q = p.reshape(K, 3).sum(1); pos_mass.append(q); top_last += int(q.argmax() == K - 1); m_ += 1
    res["mass_last_position_by_order"][f"random{k+1}"] = dict(mass_last=float(np.mean(pos_mass, 0)[-1]), mass_first=float(np.mean(pos_mass, 0)[0]), top1_at_last_share=top_last / m_)
json.dump(res, open(os.path.join(HERE, f"e4c_{city}.json"), "w"), indent=1)
print(json.dumps({k: (np.round(x, 3).tolist() if isinstance(x, list) else x) for k, x in res.items() if k != "engine_minus_sonnet_by_order"}, indent=1, default=lambda z: {a: np.round(b, 3).tolist() for a, b in z.items()}))
