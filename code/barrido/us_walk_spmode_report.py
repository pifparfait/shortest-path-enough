"""us_walk_spmode_report.py: merges us_walk_spmode_<city>_<rule>.json into us_walk_spmode.json and prints markdown tables (stdout)."""
import json, os
H = os.path.dirname(os.path.abspath(__file__)); runs = [("tc", "strict"), ("tc", "lenient"), ("seattle", "strict"), ("seattle", "lenient"), ("conc", "strict")]
R = {f"{c}_{r}": json.load(open(os.path.join(H, f"us_walk_spmode_{c}_{r}.json"))) for c, r in runs if os.path.exists(os.path.join(H, f"us_walk_spmode_{c}_{r}.json"))}
for k_, r_ in R.items():   # conc v2 was run in a parallel process (SPMODE_VARS=v2 SPMODE_SUFFIX=_v2)
    p_ = os.path.join(H, f"us_walk_spmode_{k_}_v2.json")
    if os.path.exists(p_) and "PI_minus_SP" not in r_["variants"].get("v2", {}): r_["variants"]["v2"] = json.load(open(p_))["variants"]["v2"]
json.dump(R, open(os.path.join(H, "us_walk_spmode.json"), "w"), indent=1)
f = lambda x: f"{x:+.3f}"; ci = lambda d: f"{d['gain']:+.3f} [{d['CI95'][0]:+.3f}, {d['CI95'][1]:+.3f}]"
for key, r in R.items():
    print(f"\n### {key}  (walk test trips {r['n_trips_test'][0]}, fit {r['n_trips_fit'][0]}; all test {sum(r['n_trips_test'])}, fit {sum(r['n_trips_fit'])})")
    print("| variant | impedance | TEST all | TEST walk | walk dest | walk mode-part n/a | FIT all | FIT walk |\n|---|---|---|---|---|---|---|---|")
    for var, vv in r["variants"].items():
        for k in ("SP", "SPpen", "PI"):
            t, fi = vv["ll_test"][k], vv["ll_fit"][k]
            print(f"| {var} | {k} | {t['all']:.4f} | {t['walk']:.4f} | | | {fi['all']:.4f} | {fi['walk']:.4f} |")
    print("\n| variant | contrast | all | walk | bike | car |\n|---|---|---|---|---|---|")
    for var, vv in r["variants"].items():
        for nm, key2 in (("PI-SPpen", "K1_PI_minus_SPpen"), ("PI-SP", "PI_minus_SP"), ("SPpen-SP", "SPpen_minus_SP")):
            c = vv[key2]; print(f"| {var} | {nm} | {ci(c['all'])} | {ci(c['walk'])} | {ci(c['bike'])} | {ci(c['car'])} |")
