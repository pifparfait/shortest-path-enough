"""Reuse-only: builds MULTIVERSE_K1.md/json from stored result JSONs (no refits)."""
import json, os
H = os.path.dirname(os.path.abspath(__file__)); F = os.path.join(H, "..")
SRC = {"conc": ("Concepción", "gran_concepcion/res_eod_e2.json"), "tc": ("Twin Cities", "twin_cities/res_e2b.json"), "seattle": ("Seattle", "seattle/res_e2c.json")}
def ci(c): return f"{c['gain']:+.4f} [{c['CI95'][0]:+.4f}, {c['CI95'][1]:+.4f}]"
out = {}; md = ["# Multiverse of K1 (PI − rival), reuse of stored results only\n",
"No model was refit and no per-trip arrays were available (only per-origin bootstraps already stored in the result files). Legend: **[stored]** = value read from the stored file (point and CI exactly as published); **[derived]** = difference of two stored test LLs (point only, no CI because per-trip data are not stored); **n/a** = not stored. All LL are held-out log-likelihood per test trip (joint = destination + mode choice). Models: imp ∈ {SP shortest path, SPpen = best penalised shortest path chosen on the fit half (logdeg or per-crossing step), PI path integral} × attractiveness/mode structure ∈ {nested, mnl, separate, b1, b2} (b1/b2 only in Twin Cities and Seattle).\n"]
for c, (nm, f) in SRC.items():
    d = json.load(open(os.path.join(F, f))); M = d["models"]; C = d["comparisons"]; P = d["chosen_network_params"]
    o = out[nm] = {"models_ll_test": {k: {kk: v.get(kk) for kk in ("ll_test", "ll_test_dest", "ll_test_mode", "ll_test_by_mode")} for k, v in M.items()}, "gains": {}, "best_rival": {}}
    md += [f"\n## {nm}\n", "### Held-out LL per trip, every stored model [stored]\n", "| imp/struct | joint | dest | mode | walk | bike | car |", "|---|---|---|---|---|---|---|"]
    for k in sorted(M, key=lambda s: (s.split('/')[1], s.split('/')[0])):
        v = M[k]; bm = v.get("ll_test_by_mode") or {}
        g = lambda x: f"{x:.4f}" if x is not None else "n/a"
        md.append(f"| {k} | {v['ll_test']:.4f} | {g(v.get('ll_test_dest'))} | {g(v.get('ll_test_mode'))} | {g(bm.get('walk'))} | {g(bm.get('bike'))} | {g(bm.get('car'))} |")
    md += ["\n### Pairwise gains, joint (point; CI only for the stored comparisons)\n", "| struct | PI − SPpen | PI − SP | SPpen − SP |", "|---|---|---|---|"]
    structs = sorted({k.split('/')[1] for k in M})
    for s in structs:
        r = {}
        for a, b in (("PI", "SPpen"), ("PI", "SP"), ("SPpen", "SP")):
            if f"{a}/{s}" in M and f"{b}/{s}" in M: r[f"{a}-{b}"] = M[f"{a}/{s}"]["ll_test"] - M[f"{b}/{s}"]["ll_test"]
        o["gains"][s] = r
        pis = ci(C["K1 nested PI - nested SPpen"]) + " [stored]" if s == "nested" else (f"{r['PI-SPpen']:+.4f} [derived]" if "PI-SPpen" in r else "n/a")
        pisp = f"{r['PI-SP']:+.4f} [derived]" if "PI-SP" in r else "n/a"
        spsp = (ci(C["K1b nested SPpen - nested SP"]) + " [stored]") if s == "nested" else (f"{r['SPpen-SP']:+.4f} [derived]" if "SPpen-SP" in r else "n/a")
        md.append(f"| {s} | {pis} | {pisp} | {spsp} |")
    wk = [k for k in C if k.startswith("K1") and "test trips only" in k]
    md += ["\n### PI − SPpen by mode, nested [stored, bootstrap over origin cells, 1,000 draws]\n", "| mode | gain [CI95] |", "|---|---|"]
    for k in wk: md.append(f"| {k.split('[')[1].split(' ')[0]} | {ci(C[k])} |"); o["gains"].setdefault("K1_by_mode", {})[k] = C[k]
    md += ["\n### 'Best rival' column: best of {SP, SPpen} chosen on the FIT half, PI gain reported on the TEST half\n",
           "SPpen is itself the best penalised path (logdeg or per-crossing step; grid in stage-1 profiles) chosen on the fit half. The per-crossing grids and their individual test LLs are not stored, so the 'best of {SP, SPpen, per-crossing}' is the best of {SP, stored SPpen}.\n",
           "| mode | SP ll_fit | SPpen ll_fit (kind, param) | PI ll_fit (θ) | best rival on fit | PI − best rival on test |", "|---|---|---|---|---|---|"]
    for m in ("walk", "bike", "car"):
        p = P[m]; best = "SPpen" if p["SPpen"]["ll_fit"] >= p["SP"]["ll_fit"] else "SP"
        key = [k for k in wk if f"[{m} " in k]
        if best == "SPpen" and key: test = ci(C[key[0]]) + " [stored]"
        else:
            a, b = M.get("PI/nested", {}).get("ll_test_by_mode"), M.get("SP/nested", {}).get("ll_test_by_mode")
            test = f"{a[m]-b[m]:+.4f} [derived, per-trip-mean of mode-specific LL]" if a and b else "n/a"
        o["best_rival"][m] = {"best": best, "test_gain": test}
        md.append(f"| {m} | {p['SP']['ll_fit']:.4f} | {p['SPpen']['ll_fit']:.4f} ({p['SPpen']['kind']}, {p['SPpen']['param']}) | {p['PI']['ll_fit']:.4f} (θ={p['PI']['param']}) | {best} | {test} |")
    th = json.load(open(os.path.join(H, f"res_k1_theta_{c}.json"))); hy = json.load(open(os.path.join(H, f"res_k1_hybrid_hot_{c}.json")))
    o["extended_theta"] = {"chosen_PI_theta": th.get("chosen_PI_theta"), "K1_new": th.get("K1_new"), "nested_PI_test_ll": th.get("nested_PI_test_ll"), "any_change": th["any_change"]}
    o["hybrids"] = hy
    md += ["\n### Extended θ grid (down to 1/16) [stored from `res_k1_theta_%s.json`]\n" % c, f"Published K1 (θ grid ≥1): {ci(th['published_K1'])}. PI θ changed on fit: {th['any_change']}; chosen PI θ: {th.get('chosen_PI_theta')}.\n"]
    if th.get("K1_new"):
        md += ["| subset | PI(new θ) − SPpen [CI95] |", "|---|---|"] + [f"| {k} | {ci(v)} |" for k, v in th["K1_new"].items()]
        md.append(f"\nNested test LL: PI(new θ) {th['nested_PI_test_ll']['new']:.4f}, SPpen {th['nested_PI_test_ll']['SPpen']:.4f}.")
    md += ["\n### Hot-limit and walk-only hybrid (exploratory) [stored from `res_k1_hybrid_hot_%s.json`]\n" % c, "Test LL: " + ", ".join(f"{k} {v:.4f}" for k, v in hy["test_ll"].items()) + f" (hot θ = {hy['hot_theta']}).\n", "| comparison | all | walk | bike | car |", "|---|---|---|---|---|"]
    for k, v in hy["comparisons"].items(): md.append(f"| {k} | " + " | ".join(ci(v[x]) if x in v else "n/a" for x in ("all", "walk", "bike", "car")) + " |")
md += ["\n## Exact reuse versus recomputed\n", "- Everything above is exact reuse of stored values ([stored]) or a plain subtraction of stored test LLs ([derived]). Nothing was refit or re-bootstrapped.", "- Not available: per-trip LL arrays (so no CIs for PI − SP and the non-nested structures); per-mode test LL for TC/Seattle models other than separate; test LL of the individual per-crossing grid points.", "- Seattle and Twin Cities PI − SP CIs can be obtained only by rerunning the stage-2 fits."]
open(os.path.join(H, "MULTIVERSE_K1.md"), "w").write("\n".join(md) + "\n"); json.dump(out, open(os.path.join(H, "MULTIVERSE_K1.json"), "w"), indent=1, default=float)
