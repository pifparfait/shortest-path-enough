"""Fig 1 (v4): accuracy vs latency, engine vs LLM decision engines. Filled markers = identical trips of Table 1 (Concepcion 150, Twin Cities 119). Hollow markers = extended samples of Table ni
(Sonnet 5.5 30-shot and the engine on all trips with a parsed Sonnet answer: Concepcion 300, Twin Cities 298). The v1-v3 figure mixed samples (Jev/Haiku on 500 trips); this one matches the tables."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
BLUE, RED, ORG, GRY = "#1f6f8b", "#d1495b", "#e9a93f", "#8a93a3"
fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
J = lambda p: json.load(open(os.path.join(ROOT, "results", p)))
sec = lambda f, m: J(f"llm_costo/out/{f}.json")["llm"][m]["sec_per_decision"]
esec = lambda f: float(f"{J(f'llm_costo/out/{f}.json')['feynman']['PI']['sec_per_decision']:.0e}")   # one significant figure
idc, idt = J("llm_costo/out/identical_conc.json")["analyses"][0], J("llm_costo/out/identical_tc.json")["analyses"][0]
llm = lambda d, k: d["llm"][k]["floor 1e-4 (as in published runs)"]["mean"]
t_conc, t_tc = esec("results_claude-haiku-4-5_fs30"), esec("results_tc_claude-sonnet-5-5_fs30")
t_son, t_son_tc = round(sec("results_claude-sonnet-5-5_fs30", "claude-sonnet-5-5"), 1), round(sec("results_tc_claude-sonnet-5-5_fs30", "claude-sonnet-5-5"), 1)
conc = [("Engine (path integral)", t_conc, idc["feynman"]["PI"]["mean"], BLUE),
        ("Sonnet 5.5 30-shot", t_son, J("review_r5/e3_conc.json")["sonnet30"]["mean"], RED),
        ("Sonnet 5.5 0-shot", round(sec("results_claude-sonnet-5-5", "claude-sonnet-5-5"), 1), llm(idc, "Sonnet 5.5 zero-shot"), RED),
        ("Jev 1.13 30-shot", round(J("llm_costo/out/results_jev_fs30.json")["sec_per_decision"], 1), llm(idc, "Jev 30-shot"), ORG),
        ("Haiku 4.5 30-shot", round(sec("results_claude-haiku-4-5_fs30", "claude-haiku-4-5"), 1), llm(idc, "Haiku 4.5 30-shot"), GRY),
        ("Haiku 4.5 0-shot", round(J("llm_costo/archive_haiku_zeroshot/scores.json")["old E9 run (Parley, T=0)"]["sec_mean"], 1), llm(idc, "Haiku 4.5 zero-shot"), GRY)]
tc = [("Engine (path integral)", t_tc, idt["feynman"]["PI"]["mean"], BLUE), ("Sonnet 5.5 30-shot", t_son_tc, llm(idt, "Sonnet 5.5 30-shot"), RED)]
for n, x, y, c in conc: ax.scatter(x, y, s=48, color=c, zorder=3); ax.annotate(n, (x, y), xytext=(6, 5), textcoords="offset points", fontsize=7.5)
for n, x, y, c in tc: ax.scatter(x, y, s=48, color=c, marker="s", edgecolor="k", linewidth=0.6, zorder=3)
# extended samples (hollow)
ec, et = J("review_r5/e3ext_conc.json"), J("review_r5/e3ext_tc.json")
ext = [(t_conc, ec["vs_sonnet"]["PI"]["engine"]["mean"], BLUE, "o"), (t_son, ec["sonnet30"]["mean"], RED, "o"),
       (t_tc, et["vs_sonnet"]["PI"]["engine"]["mean"], BLUE, "s"), (t_son_tc, et["sonnet30"]["mean"], RED, "s")]
for x, y, c, m in ext: ax.scatter(x, y, s=60, facecolor="none", edgecolor=c, marker=m, linewidth=1.6, zorder=4)
ax.annotate("Twin Cities, Sonnet 30-shot", (t_son_tc, ext[3][1]), xytext=(-110, 8), textcoords="offset points", fontsize=7)
ax.annotate("Twin Cities, engine", (t_tc, ext[2][1]), xytext=(8, 8), textcoords="offset points", fontsize=7)
ax.axhline(-3.401, color="k", ls=":", lw=0.9); ax.text(1.2e-5, -3.37, "chance (30 options)", fontsize=7.5, va="bottom")
ax.set_xscale("log"); ax.set_xlim(5e-6, 40); ax.set_ylim(-4.2, -1.85)
ax.set_xlabel("Seconds per decision (log scale)"); ax.set_ylabel("Held-out log-likelihood per decision")
ax.set_title("Engine against LLM decision engines", fontsize=10)
h = [plt.Line2D([], [], marker="o", color="w", markerfacecolor="grey", markeredgecolor="grey", markersize=7, label="Greater Concepción, identical trips (Table 1)"),
     plt.Line2D([], [], marker="s", color="w", markerfacecolor="grey", markeredgecolor="k", markersize=7, label="Twin Cities, identical trips (Table 1)"),
     plt.Line2D([], [], marker="o", color="w", markerfacecolor="none", markeredgecolor="grey", markersize=8, markeredgewidth=1.5, label="Hollow: extended samples, ~300 trips")]
ax.legend(handles=h, fontsize=7, loc="lower left", frameon=True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "figures", "Fig1_llm_vs_engine.png")); print("saved")
