"""E4b: option-order test, Twin Cities Sonnet 5.5 30-shot, same trips shown with destinations in original vs reversed order (stored responses only here; the reversed run was made by llm_costo/tc_batch_reversed.py)."""
import json, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); LC = os.path.join(HERE, "..", "llm_costo"); sys.path.insert(0, LC)
import llm_vs_feynman_tc as T
v, nc, FM, arrivals, SP = T.load_feynman(); trips = T.build_sets(v, arrivals, 300); hh = np.array([t["hh"] for t in trips]); K = T.K_DEST
KEYS = [f"D{j+1}|{m}" for j in range(K) for m in ("walk", "bike", "car")]
def load(f):
    D = {}
    for ln in open(os.path.join(T.OUT, f)):
        r = json.loads(ln)
        try:
            d = json.loads(re.search(r"\{.*\}", r["text"], re.S).group(0)); p = np.array([float(d[k]) for k in KEYS])
            if np.isfinite(p).all() and p.sum() > 0 and (p >= 0).all(): D[r["i"]] = p / p.sum()
        except Exception: pass
    return D
A = load("cache_tc_claude-sonnet-5-5_fs30.jsonl"); R = load("cache_tc_claude-sonnet-5-5_fs30_reversed.jsonl")
idx = sorted(set(A) & set(R)); n = len(idx); print("trips parsed in both orders:", n, "orig", len(A), "rev", len(R))
def tidx(t): return t["true_d"] * 3 + t["true_m"]
def ll(p, i, floor=1e-4):
    p = np.maximum(p, floor); p = p / p.sum(); return float(np.log(p[tidx(trips[i])]))
def back(pr): return pr.reshape(K, 3)[::-1].reshape(-1)          # reversed-order probabilities mapped back to the original destination labels
la = np.array([ll(A[i], i) for i in idx]); lr = np.array([ll(back(R[i]), i) for i in idx]); d = lr - la; g = hh[idx]
def cboot(x, g, B=10000, seed=1):
    rng = np.random.default_rng(seed); u, inv = np.unique(g, return_inverse=True); k = len(u); sx = np.bincount(inv, weights=x, minlength=k); sn = np.bincount(inv, minlength=k).astype(float)
    ids = rng.integers(0, k, (B, k)); return sx[ids].sum(1) / sn[ids].sum(1)
def summ(x): m = cboot(np.asarray(x, float), g); return [float(np.mean(x)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
Pa = np.array([A[i] for i in idx]).reshape(n, K, 3).sum(2); Pr = np.array([R[i] for i in idx]).reshape(n, K, 3).sum(2)       # destination probabilities by presented position
Pr_o = Pr[:, ::-1]                                                                                                           # reversed run, in original destination labels
top_same = float(np.mean(Pa.argmax(1) == Pr_o.argmax(1))); corr = float(np.mean([np.corrcoef(Pa[i], Pr_o[i])[0, 1] for i in range(n)]))
tv = float(np.mean(0.5 * np.abs(Pa - Pr_o).sum(1)))
mass_a = Pa.mean(0); mass_r_pos = Pr.mean(0)                                                                                 # mass by PRESENTED position (1..10) in each run
top_pos_a = np.bincount(Pa.argmax(1), minlength=K); top_pos_r = np.bincount(Pr.argmax(1), minlength=K)
from scipy.stats import binom
res = {"n_trips_both": n, "ll_original": summ(la), "ll_reversed": summ(lr), "ll_reversed_minus_original": summ(d),
       "share_trips_better_reversed": float((d > 0).mean()), "top1_destination_unchanged": top_same, "mean_corr_dest_probs": corr, "mean_total_variation_dest_probs": tv,
       "mass_by_presented_position_original": mass_a.tolist(), "mass_by_presented_position_reversed": mass_r_pos.tolist(),
       "top1_position_hist_original": top_pos_a.tolist(), "top1_position_hist_reversed": top_pos_r.tolist(),
       "p_top1_at_last_position_original": float(binom.sf(top_pos_a[-1] - 1, n, 0.1)), "p_top1_at_last_position_reversed": float(binom.sf(top_pos_r[-1] - 1, n, 0.1)),
       "engine_PI_ll_same_trips": float(np.mean([np.log(T.softmax(T.feynman_logits(FM["PI"], trips[i]["o"], trips[i]["dests"]).ravel())[tidx(trips[i])]) for i in idx]))}
# position bias vs content: average over both runs of the mass on presented position k, and the mass a given destination gets when it moves from first to last
res["mass_last_position_avg_two_runs"] = float((mass_a[-1] + mass_r_pos[-1]) / 2); res["mass_first_position_avg_two_runs"] = float((mass_a[0] + mass_r_pos[0]) / 2)
json.dump(res, open(os.path.join(HERE, "e4b_reversed.json"), "w"), indent=1)
print(json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, list) else v) for k, v in res.items()}, indent=1))
