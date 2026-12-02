import json, os, pickle, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); gc = os.path.join(HERE, "..", "gran_concepcion")
v = pd.read_pickle(os.path.join(HERE, "audit_v.pkl")); Z = np.load(os.path.join(HERE, "audit_cache.npz"))
tr, te, chosen, prof = pickle.load(open(os.path.join(gc, "e2_stage1.pkl"), "rb"))
Csp = np.load(chosen["a pie"]["SP"]["path"]).astype(float)
raw = pd.read_parquet(os.path.join(gc, "data", "eod_viajes.parquet"))
w = v[(v.modo == "a pie") & ~v.ajuste].copy()
o, d = w.o.values, w.d.values
w["ll_PI"] = Z["PI_d"][o, d] + Z["PI_m0"][o, d]; w["ll_SP"] = Z["SPpen_d"][o, d] + Z["SPpen_m0"][o, d]; w["diff"] = w.ll_PI - w.ll_SP
w["km_sp"] = Csp[o, d]; w["km_eod"] = w.distancia_eod_m / 1000
w["v_sp"] = w.km_sp / (w.minutos / 60); w["v_eod"] = w.km_eod / (w.minutos / 60)
w.loc[~(w.minutos > 0), ["v_sp", "v_eod"]] = np.nan
w["hora"] = w.salida * 24
bins = [0, 1, 2, 3, 5, np.inf]; lab = ["0-1", "1-2", "2-3", "3-5", ">5"]
w["band"] = pd.cut(w.km_sp, bins, labels=lab, right=False)
N = len(w); nc = len(np.unique(np.r_[v.o, v.d])); ncell = max(v.o.max(), v.d.max()) + 1
rng = np.random.default_rng(0); idx = [rng.integers(0, ncell, ncell) for _ in range(1000)]
def boot(sub):
    a = np.bincount(sub.o, weights=sub["diff"], minlength=ncell); n = np.bincount(sub.o, minlength=ncell).astype(float)
    bs = [a[i].sum() / max(n[i].sum(), 1) for i in idx]
    return float(a.sum() / n.sum()), [float(x) for x in np.percentile(bs, [2.5, 97.5])], int(len(sub))
imp = (w.v_sp > 7) | (w.v_sp < 1)
subsets = {"all test walking trips": w, "excl. implausible speed (>7 or <1 km/h by SP km; missing duration kept)": w[~imp.fillna(False)],
           "excl. implausible speed and missing duration": w[~imp.fillna(False) & w.v_sp.notna()], "<=3 km only": w[w.km_sp <= 3]}
out = {"N_test_walk": N, "subsets": {k: dict(zip(("K1", "CI95", "n"), boot(s))) for k, s in subsets.items()}}
bt = []
for b in lab:
    s = w[w.band == b]; K = boot(s) if len(s) > 1 else (float(s["diff"].mean()), [np.nan, np.nan], len(s))
    bt.append(dict(band=b, n=int(len(s)), mean_PI=float(s.ll_PI.mean()), mean_SP=float(s.ll_SP.mean()), K1_in_band=K[0], CI95=K[1], share_of_total_K1=float(s["diff"].sum() / w["diff"].sum())))
out["bands"] = bt
# other legs same person-day
key = ["hogar", "persona", "dia"]; cnt = raw.groupby(key).size().rename("legs_day").reset_index()
w = w.merge(cnt, on=key, how="left"); w["otras_patas"] = w.legs_day - 1
long = w[w.km_sp > 3].copy()
cols = ["band", "km_sp", "km_eod", "minutos", "v_sp", "v_eod", "proposito", "hora", "otras_patas", "diff"]
out["long"] = {}
for nm, s in (("gt3", long), ("gt5", w[w.km_sp > 5])):
    out["long"][nm] = dict(n=len(s), missing_minutes=int((~(s.minutos > 0)).sum()), v_gt7=int((s.v_sp > 7).sum()), v_lt1=int((s.v_sp < 1).sum()),
        v_eod_gt7=int((s.v_eod > 7).sum()), v_eod_lt1=int((s.v_eod < 1).sum()), speed_sp_quantiles=s.v_sp.quantile([.05, .25, .5, .75, .95]).round(2).tolist(),
        km_ratio_sp_over_eod_median=float((s.km_sp / s.km_eod).median()), share_K1_of_total=float(s["diff"].sum() / w["diff"].sum()),
        purposes=s.proposito.value_counts().head(8).to_dict(), hour_quantiles=s.hora.quantile([.1, .5, .9]).round(1).tolist(), with_other_legs=int((s.otras_patas > 0).sum()), only_leg=int((s.otras_patas == 0).sum()),
        K1_excl_flagged=float(s[~((s.v_sp > 7) | (s.v_sp < 1) | ~(s.minutos > 0))]["diff"].sum() / w["diff"].sum()))
out["top20_long_by_gain"] = w[w.km_sp > 3].sort_values("diff", ascending=False)[["hogar", "persona", "km_sp", "km_eod", "minutos", "v_sp", "proposito", "hora", "otras_patas", "diff"]].head(20).round(3).to_dict("records")
out["n_unique_origin_cells_gt5"] = int(w[w.km_sp > 5].o.nunique()); out["n_unique_hogares_gt5"] = int(w[w.km_sp > 5].hogar.nunique())
json.dump(out, open(os.path.join(HERE, "audit_gt5km_results.json"), "w"), indent=1, default=float); print(json.dumps(out, indent=1, default=float)[:7000])
