"""Regenerates five paper figures at the printed text width (<= 7.2 in wide, fonts 8-10 pt at final size, 300 dpi, no embedded footnotes) from the EXISTING figure scripts,
by patching only figure sizes/fonts/dpi/output folder (no numbers change). Run from feynman/:  ../.venv_hABM/bin/python paper_figs/make_readable_figs.py
Outputs (also copied to paper_latex_build/figures when that folder exists): Fig4_theta_profile_clean.png, Fig8_bikeshare_user_types.png, Fig9_agents_scale.png, FigB1_theta_by_purpose.png, Fig10_accessibility_tiers.png.
Fig11_access_map_clean.png is NOT regenerated here: fig11_clean.py needs the matrix a_pie_pi_256.0.npy from a deleted scratch folder."""
import os, shutil, sys, tempfile
H = os.path.dirname(os.path.abspath(__file__)); F = os.path.join(H, ".."); FINAL = os.path.join(H, "v3_clean"); PAPER = os.path.join(F, "paper_latex_build", "figures")
TMP = tempfile.mkdtemp(prefix="figs_"); os.chdir(F)
def run(src_file, repl, outdir_var_old, produced, final_names):
    s = open(os.path.join(H, src_file)).read()
    for a, b in repl:
        assert a in s, (src_file, a); s = s.replace(a, b)
    s = s.replace(outdir_var_old[0], outdir_var_old[1])
    sys.path.insert(0, H); g = {"__name__": "__main__", "__file__": os.path.join(H, src_file)}; exec(compile(s, src_file, "exec"), g)
    import matplotlib.pyplot as plt; plt.close("all")
    for p, nme in zip(produced, final_names):
        shutil.copy(os.path.join(TMP, p), os.path.join(FINAL, nme))
        if os.path.isdir(PAPER): shutil.copy(os.path.join(TMP, p), os.path.join(PAPER, nme))
        print("wrote", nme)
RC = ('"figure.dpi": 150', '"figure.dpi": 150, "savefig.dpi": 300')
# Fig 4 (theta profile, Concepcion): 10 x 3.6 -> 7.2 x 3.5 in
run("make_figures_clean.py", [RC, ('"font.size": 10', '"font.size": 9'), ("figsize=(10, 3.6)", "figsize=(7.2, 3.5)"), ("ax[0].legend(fontsize=7,", "ax[0].legend(fontsize=7.5,"),
     ("transform=ax[0].transAxes, ha=\"left\", fontsize=7)", "transform=ax[0].transAxes, ha=\"left\", fontsize=7.5)"), ("fontsize=7.5, arrowprops=dict(arrowstyle=\"->\", color=\"k\", lw=.7))\nax[1].annotate(\"all data", "fontsize=7.5, arrowprops=dict(arrowstyle=\"->\", color=\"k\", lw=.7))\nax[1].annotate(\"all data"),
     ("dpi=200, bbox_inches=\"tight\"); plt.close(fig)\n", "dpi=300, bbox_inches=\"tight\"); plt.close(fig)\n")] if False else
    [RC, ('"font.size": 10', '"font.size": 9'), ("figsize=(10, 3.6)", "figsize=(7.2, 3.5)"), ("ax[0].legend(fontsize=7,", "ax[0].legend(fontsize=7.5,"), ('ha="left", fontsize=7)', 'ha="left", fontsize=7.5)'), ("ax[0].text(0.02, 0.10,", "ax[0].text(0.02, 0.66,"), ("dpi=200, bbox_inches=\"tight\"); plt.close(fig)\n\n", "dpi=300, bbox_inches=\"tight\"); plt.close(fig)\n\n") if False else ("fig.savefig(os.path.join(OUT, \"Fig4_theta_profile_clean.png\"), dpi=200", "fig.savefig(os.path.join(OUT, \"Fig4_theta_profile_clean.png\"), dpi=300")],
    ('OUT = os.path.join(H, "v3_clean")', f'OUT = {TMP!r}'), ["Fig4_theta_profile_clean.png"], ["Fig4_theta_profile_clean.png"])
# Figs 8, 9, B1 from make_figures_v3g.py
run("make_figures_v3g.py", [RC, ("plt.subplots(1, 2, figsize=(9, 3.4))", "plt.subplots(1, 2, figsize=(6.8, 3.5))"), ("plt.subplots(1, 2, figsize=(9.5, 3.6))", "plt.subplots(1, 2, figsize=(7.2, 4.0))"), ("plt.subplots(1, 2, figsize=(9.5, 3.5))", "plt.subplots(1, 2, figsize=(6.8, 3.4))"),
     ('ax[0].axhline(0.0058, c=C2, ls="--", lw=1); ax[0].text(len(names) - .5, 0.0065, "typical path-sum gain (~0.003–0.006)", ha="right", fontsize=7, c=C2)', 'ax[0].axhline(0.0058, c=C2, ls="--", lw=1, label="typical path-sum gain (~0.003–0.006)"); ax[0].legend(fontsize=7.5, loc="upper left", frameon=False); ax[0].set_ylim(-0.002, 0.041)'),
     ('ax[0].set_xticklabels(names, fontsize=8)', 'ax[0].set_xticklabels([n.replace(" ", "\\n") for n in names], fontsize=8)'),
     ('ax[1].set_xticklabels(names, fontsize=8); ax[1].set_ylabel("Distance sensitivity β"); ax[1].legend(fontsize=8)', 'ax[1].set_xticklabels([n.replace(" ", "\\n") for n in names], fontsize=8); ax[1].set_ylabel("Distance sensitivity β"); ax[1].set_ylim(0, 0.8); ax[1].legend(fontsize=8, loc="upper center", ncol=2, frameon=False)'),
     ("ax[0].legend(fontsize=7); ax[0].set_title(\"Run time\"", "ax[0].legend(fontsize=7.5, loc=\"upper center\", bbox_to_anchor=(0.5, -0.24), frameon=False); ax[0].set_title(\"Run time\""), ("ax[1].legend(fontsize=7); ax[1].set_title(\"Agents converge", "ax[1].legend(fontsize=7.5); ax[1].set_title(\"Agents converge"), ("ax[1].text(0.02, -1.5, \"95% LR band\", fontsize=7, color=GR)", "ax[1].text(120, -1.8, \"95% LR band\", fontsize=7.5, color=GR)")],
    ('OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")', f'OUT = {TMP!r}'), ["fig3_heterogeneity.png", "fig9_agents_scale.png", "figS1_theta_by_purpose.png"], ["Fig8_bikeshare_user_types.png", "Fig9_agents_scale.png", "FigB1_theta_by_purpose.png"])
# Fig 10 (logsum vs distance tiers): two panels stacked, 6.8 x 7.2 in
run("make_fig_uaa.py", [RC, ("plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={\"width_ratios\": [1.25, 1]})", "plt.subplots(2, 1, figsize=(6.8, 7.0), gridspec_kw={\"height_ratios\": [1.15, 1]})"), ("dpi=200); print", "dpi=300); print"), ('ax[1].set_ylabel("Contribution to the difference\\nper test trip (path integral − 6-parameter tiers)")', 'ax[1].set_ylabel("Contribution to the difference\\nper test trip\\n(path integral − 6-parameter tiers)", fontsize=8.5)')],
    ('OUT = os.path.join(H, "out")', f'OUT = {TMP!r}'), ["Fig10_accessibility_tiers.png"], ["Fig10_accessibility_tiers.png"])
