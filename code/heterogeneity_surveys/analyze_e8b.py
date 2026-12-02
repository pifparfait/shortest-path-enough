"""analyze_e8b.py - theta profiles by purpose (res/e8b_*.pkl) -> res_e8b.json and fig_e8_theta_purpose.png.   (run with the census python: needs h3 for hh counts)"""
import glob, json, os, pickle, sys
import numpy as np
import e8_data as D
HERE = D.HERE
SEG = ("work/study", "other")


def hh_counts(city, modo):
    if city == "conc":
        import run_eod as E
        v, _, _ = E.preparar(modo); te = v[~v.ajuste]; return np.bincount(np.unique(te.hogar.values, return_inverse=True)[1])
    v = D.load("tc")[0]; te = v[(v.modo == modo) & ~v.ajuste]; return np.bincount(np.unique(te.hogar.values, return_inverse=True)[1])


def boot(num, cnt, B=1000, seed=0):
    rng = np.random.default_rng(seed); n = len(num); bs = np.empty(B)
    for b in range(B):
        i = rng.integers(0, n, n); bs[b] = num[i].sum() / cnt[i].sum()
    return [float(x) for x in np.percentile(bs, [2.5, 97.5])]


def analyse(f):
    r = pickle.load(open(f, "rb")); TH, BE, A, meta = r["theta"], r["beta"], r["arrays"], r["meta"]
    city, modo = os.path.basename(f)[4:-4].split("_", 1); modo = modo.replace("_", " ")
    cnt = meta.get("hh_counts", None)
    if cnt is None: cnt = hh_counts(city, modo)
    cnt = cnt.astype(float); out = {"city": city, "mode": modo, "n_train": meta["n_train"], "n_test": meta["n_test"], "theta_grid": TH.tolist(), "flags": []}
    prof = {}
    for ds in ("pool",) + SEG:
        tr, te = A[f"train_{ds}"], A[f"test_{ds}"]; ib = np.nanargmax(tr, axis=1)          # beta profiled on train, per theta
        ptr = tr[np.arange(len(TH)), ib]; pte = te[np.arange(len(TH)), ib]; it = int(np.nanargmax(ptr))
        n = meta["n_train"][ds]; flat = np.where(n * (ptr[it] - ptr) <= 1.92)[0]
        # also test-optimal theta
        itt = int(np.nanargmax(pte))
        prof[ds] = dict(ib=ib, ptr=ptr, pte=pte, it=it)
        out[ds] = {"theta_best_train": float(TH[it]), "beta_at_best": float(BE[ib[it]]), "flat_range_LR95": [float(TH[flat].min()), float(TH[flat].max())],
                   "theta_best_test": float(TH[itt]), "ll_train_best": float(ptr[it]), "ll_test_at_train_best": float(pte[it]), "ll_test_max_over_theta": float(pte[itt]),
                   "profile_train": ptr.tolist(), "profile_test": pte.tolist(), "beta_profile": BE[ib].tolist()}
        if it in (0, len(TH) - 1): out["flags"].append(f"{ds}: best theta {TH[it]:.4g} on the theta-grid edge")
        if ib[it] in (0, len(BE) - 1): out["flags"].append(f"{ds}: best beta {BE[ib[it]]:.4g} on the beta-grid edge")
    ntot = meta["n_test"]["pool"]
    hh = lambda ds, ith, ibt: A[f"hh_{ds}"][ith, ibt]
    P = prof
    # (i) pooled; (ii) common theta, segment beta/A; (iii) segment theta
    h_i = hh("pool", P["pool"]["it"], P["pool"]["ib"][P["pool"]["it"]])
    tot = sum(meta["n_train"][s] * P[s]["ptr"] for s in SEG)
    ic = int(np.argmax(tot)); h_ii = sum(hh(s, ic, P[s]["ib"][ic]) for s in SEG)
    h_iii = sum(hh(s, P[s]["it"], P[s]["ib"][P[s]["it"]]) for s in SEG)
    comp = {"common_theta": float(TH[ic]), "ll_test_pooled": float(h_i.sum() / ntot), "ll_test_common_theta_seg_beta_A": float(h_ii.sum() / ntot), "ll_test_segment_theta": float(h_iii.sum() / ntot)}
    for k, (a, b) in {"segment_theta_minus_common_theta": (h_iii, h_ii), "segment_theta_minus_pooled": (h_iii, h_i), "common_theta_seg_beta_A_minus_pooled": (h_ii, h_i)}.items():
        comp[k] = {"gain": float((a - b).sum() / ntot), "CI95": boot(a - b, cnt)}
    out["comparison"] = comp
    # theta difference: bootstrap not available (profiles fixed); report LR intervals overlap
    ws, ot = out["work/study"], out["other"]
    out["intervals_overlap"] = bool(ws["flat_range_LR95"][0] <= ot["flat_range_LR95"][1] and ot["flat_range_LR95"][0] <= ws["flat_range_LR95"][1])
    return out, prof, TH


if __name__ == "__main__":
    res = {}; import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    files = sorted(glob.glob(os.path.join(HERE, "res", "e8b_*.pkl")))
    fig, axs = plt.subplots(len(files), 2, figsize=(12, 4.2 * len(files)), squeeze=False)
    names = {"conc_a_pie": "Concepción, walking", "conc_auto": "Concepción, car", "tc_a_pie": "Twin Cities, walking", "tc_auto": "Twin Cities, car"}
    for row, f in enumerate(files):
        o, prof, TH = analyse(f); key = os.path.basename(f)[4:-4]; res[key] = o
        col = {"pool": "k", "work/study": "#1f6f8b", "other": "#d98e04"}
        for ds in ("pool",) + SEG:
            n = o["n_train"][ds]; p = np.array(o[ds]["profile_train"])
            axs[row, 0].plot(np.log2(TH), n * (p - p.max()), color=col[ds], marker="o", ms=3, label=f"{ds} (n={n}); best θ={o[ds]['theta_best_train']:.3g}")
            axs[row, 1].plot(np.log2(TH), np.array(o[ds]["profile_test"]), color=col[ds], marker="o", ms=3, label=ds)
        axs[row, 0].axhline(-1.92, color="gray", ls="--", lw=0.9); axs[row, 0].set_ylim(-25, 1)
        axs[row, 0].set_title(f"{names.get(key, key)}: training profile (β profiled)"); axs[row, 0].set_ylabel("log-lik relative to maximum (total)")
        axs[row, 1].set_title("held-out log-lik per trip at the profiled β"); axs[row, 1].set_ylabel("test log-lik per trip")
        for a in axs[row]: a.set_xlabel("log2 θ"); a.legend(fontsize=8)
    fig.suptitle("θ by trip purpose, destination choice with the path-integral impedance (dashed line: 95% likelihood-ratio band)", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_e8_theta_purpose.png"), dpi=160)
    json.dump(res, open(os.path.join(HERE, "res_e8b.json"), "w"), indent=1)
    for k, o in res.items():
        print(k, {s: (o[s]["theta_best_train"], o[s]["flat_range_LR95"]) for s in ("pool",) + SEG}, o["comparison"], o["flags"])
