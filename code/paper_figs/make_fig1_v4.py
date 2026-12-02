"""Fig 1 (v4): accuracy vs latency, engine vs LLM decision engines. Filled markers = identical trips of Table 1 (Concepcion 150, Twin Cities 119). Hollow markers = extended samples of Table ni
(Sonnet 5.5 30-shot and the engine on all trips with a parsed Sonnet answer: Concepcion 300, Twin Cities 298). The v1-v3 figure mixed samples (Jev/Haiku on 500 trips); this one matches the tables."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, RED, ORG, GRY = "#1f6f8b", "#d1495b", "#e9a93f", "#8a93a3"
fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
conc = [("Engine (path integral)", 2e-5, -2.423, BLUE), ("Sonnet 5.5 30-shot", 6.3, -2.231, RED), ("Sonnet 5.5 0-shot", 13.0, -3.112, RED), ("Jev 1.13 30-shot", 0.3, -2.942, ORG), ("Haiku 4.5 30-shot", 5.1, -3.577, GRY), ("Haiku 4.5 0-shot", 3.7, -4.058, GRY)]
tc = [("Engine (path integral)", 1e-5, -2.238, BLUE), ("Sonnet 5.5 30-shot", 2.7, -2.218, RED)]
for n, x, y, c in conc: ax.scatter(x, y, s=48, color=c, zorder=3); ax.annotate(n, (x, y), xytext=(6, 5), textcoords="offset points", fontsize=7.5)
for n, x, y, c in tc: ax.scatter(x, y, s=48, color=c, marker="s", edgecolor="k", linewidth=0.6, zorder=3)
# extended samples (hollow)
ext = [(2e-5, -2.274, BLUE, "o"), (6.3, -2.248, RED, "o"), (1e-5, -2.072, BLUE, "s"), (2.7, -1.994, RED, "s")]
for x, y, c, m in ext: ax.scatter(x, y, s=60, facecolor="none", edgecolor=c, marker=m, linewidth=1.6, zorder=4)
ax.annotate("Twin Cities, Sonnet 30-shot", (2.7, -1.994), xytext=(-110, 8), textcoords="offset points", fontsize=7)
ax.annotate("Twin Cities, engine", (1e-5, -2.072), xytext=(8, 8), textcoords="offset points", fontsize=7)
ax.axhline(-3.401, color="k", ls=":", lw=0.9); ax.text(1.2e-5, -3.37, "chance (30 options)", fontsize=7.5, va="bottom")
ax.set_xscale("log"); ax.set_xlim(5e-6, 40); ax.set_ylim(-4.2, -1.85)
ax.set_xlabel("Seconds per decision (log scale)"); ax.set_ylabel("Held-out log-likelihood per decision")
ax.set_title("Engine against LLM decision engines", fontsize=10)
h = [plt.Line2D([], [], marker="o", color="w", markerfacecolor="grey", markeredgecolor="grey", markersize=7, label="Greater Concepción, identical trips (Table 1)"),
     plt.Line2D([], [], marker="s", color="w", markerfacecolor="grey", markeredgecolor="k", markersize=7, label="Twin Cities, identical trips (Table 1)"),
     plt.Line2D([], [], marker="o", color="w", markerfacecolor="none", markeredgecolor="grey", markersize=8, markeredgewidth=1.5, label="Hollow: extended samples, ~300 trips")]
ax.legend(handles=h, fontsize=7, loc="lower left", frameon=True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("paper_latex_build/figures/Fig1_llm_vs_engine.png"); print("saved")
