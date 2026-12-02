import json, os
H = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(H, "out")
f = lambda x: f"{x['mean']:.3f} [{x['CI95'][0]:.3f}, {x['CI95'][1]:.3f}]"
g = lambda x: f"{x['gain']:+.3f} [{x['CI95'][0]:+.3f}, {x['CI95'][1]:+.3f}]"
FL = ["floor 1e-4 (as in published runs)", "floor 1e-3", "floor 1e-5", "floor 1e-12 (~none)"]
md = ["# LLM vs Feynman on identical trips (stored responses only; no new API calls)\n",
"Code: `llm_identical.py` (+ `llm_identical_md.py`); raw numbers in `out/identical_conc.json`, `out/identical_tc.json`. Trips, choice sets (true destination + 9 popularity-drawn, × 3 modes = 30 options), Feynman models and the stored LLM/Jev responses are exactly those of E9/E10 (`llm_vs_feynman.py`, `llm_vs_feynman_tc.py`). All values are mean held-out log-likelihood of the true option per decision; uniform = −ln 30 = −3.401. CIs: paired/ordinary bootstrap over trips (2,000 draws). 'Feynman SP' is the shortest-path MNL joint model with parameters fitted on the fit half (this is the 'calibrated SP'); PI and SPpen likewise. An answer counts as 'answered' only if it parsed (unparseable answers are dropped from the identical set, not scored as uniform as in the earlier tables).\n"]
for city, nm in (("conc", "Concepción (EOD 2015)"), ("tc", "Twin Cities (TBI 2023)")):
    d = json.load(open(os.path.join(O, f"identical_{city}.json")))
    md.append(f"\n## {nm}\nParsed responses stored per method: " + ", ".join(f"{k}: {v}" for k, v in d["n_stored_per_method"].items()) + ".\n")
    for a in d["analyses"]:
        md += [f"\n### {a['label']} — n = {a['n_identical_trips']} trips (indices {a['trip_indices_range']})\n", "| method | mean LL [95% CI] | gain vs PI | gain vs SP |", "|---|---|---|---|"]
        for k, v in a["feynman"].items(): md.append(f"| Feynman {k} | {f(v)} | – | – |")
        for n, e in a["llm"].items():
            x = e[FL[0]]; md.append(f"| {n} (floor 1e-4) | {f(x)} | {g(x['gain_vs_PI'])} | {g(x['gain_vs_SP'])} |")
        md += ["\nFloor sensitivity (mean LL; gain vs PI in brackets; # trips where the true option's probability is below the floor):\n", "| method | " + " | ".join(FL) + " | exact zeros on true option |", "|---|---|---|---|---|---|"]
        for n, e in a["llm"].items():
            md.append(f"| {n} | " + " | ".join(f"{e[l]['mean']:.3f} ({e[l]['gain_vs_PI']['gain']:+.3f}; {e[l]['n_true_prob_below_floor']})" for l in FL) + f" | {e['n_true_prob_exactly_zero']} |")
        md += ["\nCalibration p^α (α fitted on the first half of the identical set, scored on the second half; floor 1e-4):\n", "| method | α | n (second half) | LL second half [CI] | gain vs PI | gain vs SP |", "|---|---|---|---|---|---|"]
        for n, e in a["llm"].items():
            c = e["calibrated_alpha_first_half"]; md.append(f"| {n} | {c['alpha']:.2f} | {c['second_half_n']} | {f(c)} | {g(c['gain_vs_PI_second_half'])} | {g(c['gain_vs_SP_second_half'])} |")
        any_ = next(iter(a["llm"].values()), None)
        if any_: md.append("| Feynman (same half) | | | " + ", ".join(f"{k} {v['mean']:.3f}" for k, v in any_["calibrated_alpha_first_half"]["second_half_feynman"].items()) + " | | |")
        p = a["pairwise_feynman"]; md.append("\nFeynman pairwise on these trips: " + "; ".join(f"{k} {g(v)}" for k, v in p.items()) + ".\n")
md += ["\n## What is missing / caveats\n", "- Stored responses are Sonnet 5.5 (zero-shot 150 trips, 30-shot 200), Haiku 4.5 (zero- and 30-shot, 499 parsed each) and Jev (30-shot, 500) for Concepción, and Sonnet 5.5 30-shot only (120 requested, 119 parsed) for Twin Cities. The identical set across all five Concepción methods is therefore the 150 trips Sonnet zero-shot answered; Twin Cities has no second LLM, so its 'identical' set is just the Sonnet-answered trips.",
"- 'No floor' is approximated by 1e-12, because trips with probability 0 on the true option would give −∞ (counts in the table).", "- The earlier published tables score unparseable answers as uniform; here they are dropped, so Sonnet's Twin Cities numbers differ slightly (n = 119 vs 120).", "- The API key was not read or printed at any point."]
open(os.path.join(H, "LLM_IDENTICAL_TRIPS.md"), "w").write("\n".join(md) + "\n")
