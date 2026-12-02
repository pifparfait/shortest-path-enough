"""analyze_sweep.py - figures (English) and summary JSON for the parameter sweep. Run with .venv_gc python."""
import json, os, pickle, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); FIG = os.path.join(HERE, "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130})
CM = "viridis"
SUM = {}
NODIST = json.load(open(os.path.join(HERE, "nodist.json"))) if os.path.exists(os.path.join(HERE, "nodist.json")) else {}


def region_extent(vals, grid, ok):
    g = np.asarray(grid)[ok]; return (float(g.min()), float(g.max())) if ok.any() else (None, None)


def heat(ax, M, xs, ys, xlabel, ylabel, N, title, logx=True, logy=True, cbar=True):
    """M[y, x] LL per trip; colour = loss relative to max in total log-lik units (capped); contour at 1.92 and 10."""
    d = (np.nanmax(M) - M) * N
    im = ax.pcolormesh(np.arange(len(xs) + 1) - .5, np.arange(len(ys) + 1) - .5, np.log10(1 + d), cmap="viridis_r", vmin=0, vmax=4, shading="flat")
    dd = np.nan_to_num(d, nan=1e9)
    try: ax.contour(np.arange(len(xs)), np.arange(len(ys)), dd, levels=[1.92, 10, 100], colors=["w", "0.8", "0.6"], linewidths=[1.6, 1, .8])
    except Exception: pass
    iy, ix = np.unravel_index(np.nanargmax(M), M.shape); ax.plot(ix, iy, "r*", ms=11)
    fx = lambda v: f"{v:.3g}"; sx = max(1, len(xs) // 8); sy = max(1, len(ys) // 8)
    ax.set_xticks(range(0, len(xs), sx)); ax.set_xticklabels([fx(x) for x in xs[::sx]], rotation=45, ha="right")
    ax.set_yticks(range(0, len(ys), sy)); ax.set_yticklabels([fx(y) for y in ys[::sy]])
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title, fontsize=9)
    if cbar: cb = plt.colorbar(im, ax=ax, label="loss vs best (total log-lik)"); cb.set_ticks([0, 1, 2, 3, 4]); cb.set_ticklabels(["0", "9", "99", "999", "9999"])
    return iy, ix


def edge(i, n): return bool(i == 0 or i == n - 1)


# ------------------------------------------------------------------ EOD / Bluebikes
def eod_like(name, TH, BE, TR, TE, SPTR, SPTE, N, key):
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
    # beta selected on the fit half, evaluated on the test half
    ib = np.nanargmax(TR, axis=1); te_sel = TE[np.arange(len(TH)), ib]; te_or = np.nanmax(TE, axis=1)
    ith = int(np.nanargmax(te_sel)); iy, ix = np.unravel_index(np.nanargmax(TE), TE.shape)
    sp_sel = SPTE[int(np.nanargmax(SPTR))]
    ax[0].semilogx(TH, te_sel, "o-", ms=3, label="test (beta chosen on fit half)"); ax[0].semilogx(TH, np.nanmax(TR, axis=1), "s--", ms=2.5, c="0.55", label="fit half (best beta)")
    ax[0].axhline(sp_sel, c="C3", ls=":", label="shortest path (theta→∞)"); ax[0].plot(TH[ith], te_sel[ith], "r*", ms=11)
    ax[0].set_xlabel("theta (1/km)"); ax[0].set_ylabel("log-lik per trip"); ax[0].set_title(f"{name}: theta profile", fontsize=9); ax[0].legend(fontsize=7)
    ok = (np.nanmax(te_sel) - te_sel) * N < 1.92; ax[0].axvspan(TH[ok].min(), TH[ok].max(), color="r", alpha=.08)
    ax[1].loglog(BE, TE[ith], label=f"test, theta={TH[ith]:.3g}"); ax[1].set_xscale("log")
    for t in (0.25, 1, 4, 16, 64):
        i = int(np.argmin(abs(TH - t))); ax[1].semilogx(BE, TE[i], lw=.8, label=f"theta={TH[i]:.3g}")
    ax[1].set_yscale("linear"); ax[1].set_ylim(np.nanmax(TE) - 0.5, np.nanmax(TE) + 0.02); ax[1].set_xlabel("beta (1/km of F)"); ax[1].set_ylabel("test log-lik per trip"); ax[1].set_title("beta profiles", fontsize=9); ax[1].legend(fontsize=6)
    heat(ax[2], TE, BE, TH, "beta", "theta", N, "test LL: theta × beta (white contour: ΔLL=1.92, grey: 10, 100)", cbar=False)
    # ridge: best beta per theta
    ax[3].loglog(TH, BE[np.nanargmax(TE, axis=1)], "o-", ms=3, label="best beta | theta"); ax[3].set_xlabel("theta"); ax[3].set_ylabel("beta*(theta)"); ax[3].set_title("beta compensates theta?", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"sweep_{key}.png")); plt.close(fig)
    wide = lambda ok: region_extent(None, TH, ok.any(axis=1)); okfull = (np.nanmax(TE) - TE) * N < 1.92
    SUM[key] = {"N_test": N, "best_test_oracle": {"theta": float(TH[iy]), "beta": float(BE[ix]), "LL": float(TE[iy, ix])},
                "theta_selected_with_beta_on_fit": {"theta": float(TH[ith]), "beta": float(BE[ib[ith]]), "test_LL": float(te_sel[ith])},
                "theta_grid": [float(TH[0]), float(TH[-1])], "beta_grid": [float(BE[0]), float(BE[-1])],
                "theta_at_edge": edge(ith, len(TH)), "flat_range_touches_theta_grid_edge": bool(((np.nanmax(te_sel) - te_sel) < 0.003)[[0, -1]].any()), "beta_at_edge": edge(int(ib[ith]), len(BE)),
                "theta_range_flat_0.003_per_trip": [float(TH[(np.nanmax(te_sel) - te_sel) < 0.003].min()), float(TH[(np.nanmax(te_sel) - te_sel) < 0.003].max())],
                "ridge_slope_dlogbeta_dlogtheta_for_theta_le_theta_star": float(np.polyfit(np.log(TH[TH <= TH[ith]]), np.log(BE[np.nanargmax(TE, axis=1)][TH <= TH[ith]]), 1)[0]) if (TH <= TH[ith]).sum() > 2 else None,
                "theta_range_within_1.92": [float(TH[ok].min()), float(TH[ok].max())],
                "theta_beta_region_within_1.92": {"theta": list(wide(okfull)), "beta": list(region_extent(None, BE, okfull.any(axis=0)))},
                "no_distance_test_LL": NODIST.get(key), "shortest_path_test_LL": float(sp_sel), "PI_minus_SP_per_trip": float(te_sel[ith] - sp_sel),
                "corr_log_theta_log_beta_ridge": float(np.corrcoef(np.log(TH), np.log(BE[np.nanargmax(TE, axis=1)]))[0, 1])}


def do_eod():
    for m, lab in (("a_pie", "Concepción, walking"), ("auto", "Concepción, car"), ("bici", "Concepción, bike")):
        f = os.path.join(HERE, f"res_eod_sweep_{m}.npz")
        if not os.path.exists(f): continue
        d = np.load(f); N = {"a_pie": 4233, "auto": 4655, "bici": 387}[m]; TH, TR, TE = d["theta"], d["train"], d["test"]
        fl = os.path.join(HERE, f"res_eod_sweep_{m}_low.npz")
        if os.path.exists(fl):
            lo = np.load(fl); keep = lo["theta"] >= 2.0 ** -6   # below ~0.016 the beta grid (1e-3 ...) no longer contains beta*(theta) ~ theta
            TH = np.r_[lo["theta"][keep], TH]; TR = np.vstack([lo["train"][keep], TR]); TE = np.vstack([lo["test"][keep], TE])
        eod_like(lab, TH, d["beta"], TR, TE, d["sp_train"], d["sp_test"], N, f"eod_{m}")


def do_bb():
    f = os.path.join(HERE, "res_bluebikes_sweep.npz")
    if not os.path.exists(f): return
    d = np.load(f); n = json.load(open(os.path.join(HERE, "bluebikes_ntest.json")))
    for pi, lab in enumerate(d["labels"]):
        eod_like(f"Bluebikes {lab}", d["theta"], d["beta"], d[f"train{pi}"], d[f"test{pi}"], d[f"sp_train{pi}"], d[f"sp_test{pi}"], n[str(pi)], f"bluebikes_{pi}")


# ------------------------------------------------------------------ Boston
def do_boston():
    f = os.path.join(HERE, "res_boston_sweep.npz")
    if not os.path.exists(f): return
    d = np.load(f); lam, th, fold, steps = d["lam"], d["theta"], d["fold"], d["steps"].astype(float)
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for r, layer in enumerate(("osm", "worldcover")):
        LL = d[f"ll_{layer}"].astype(float)                       # lam, theta, route
        un = d[f"under_{layer}"]
        LA = LL[:, :, fold].sum(2) / steps[fold].sum(); LB = LL[:, :, ~fold].sum(2) / steps[~fold].sum(); L = LL.sum(2) / steps.sum(); M = (LA + LB) / 2
        M = np.where(un > 0.01, np.nan, M)                          # numerically unreliable cells (Z underflow in >1% of steps)
        N = steps.sum(); iy, ix = heat(ax[r, 0], M, th, lam, "theta (1/km)", "lambda", N, f"Boston bikes, {layer}: LL per step\n()") if False else (None, None)
        Mt = M.T  # theta rows, lambda cols
        iy, ix = heat(ax[r, 0], Mt, lam, th, "lambda (green weight)", "theta (1/km)", N, f"Boston bikes, {layer}: LL per step (both folds)")
        i0 = int(np.where(lam == 0)[0][0])
        for t in (0.0625, 0.5, 4, 32):
            j = int(np.argmin(abs(th - t))); ax[r, 1].plot(range(len(lam)), (M[:, j] - M[i0, j]) * N, label=f"theta={th[j]:.3g}")
        ax[r, 1].set_xticks(range(len(lam))); ax[r, 1].set_xticklabels([f"{x:.3g}" for x in lam], rotation=60, fontsize=6); ax[r, 1].axhline(0, c="k", lw=.5)
        ax[r, 1].set_yscale("symlog", linthresh=10); ax[r, 1].set_ylabel("total log-lik gain vs lambda=0 (same theta), symlog"); ax[r, 1].set_xlabel("lambda"); ax[r, 1].set_title("lambda profile at fixed theta", fontsize=9); ax[r, 1].legend(fontsize=7)
        bl = np.nanmax(M, axis=1); ax[r, 2].plot(range(len(lam)), (bl - bl[i0]) * N, "o-", label="theta re-optimised for each lambda")
        ax[r, 2].set_yscale("symlog", linthresh=10); ax2 = ax[r, 2].twinx(); ax2.plot(range(len(lam)), np.log2(th[np.nanargmax(M, axis=1)]), "s--", c="C1"); ax2.set_ylabel("log2 best theta", color="C1")
        ax[r, 2].set_xticks(range(len(lam))); ax[r, 2].set_xticklabels([f"{x:.3g}" for x in lam], rotation=60, fontsize=6); ax[r, 2].axhline(0, c="k", lw=.5); ax[r, 2].set_xlabel("lambda"); ax[r, 2].legend(fontsize=7)
        ax[r, 2].set_title("profile over lambda; does lambda mimic a smaller theta?", fontsize=9)
        # fold stability
        MA = np.where(un > 0.01, np.nan, LA); MB = np.where(un > 0.01, np.nan, LB)
        ia = np.unravel_index(np.nanargmax(MA), MA.shape); ib = np.unravel_index(np.nanargmax(MB), MB.shape)
        SUM[f"boston_{layer}"] = {"N_steps": float(N), "best": {"lambda": float(lam[iy] if False else lam[ix]), "theta": float(th[iy]), "LL_per_step": float(Mt[iy, ix])},
            "best_edge": {"lambda": edge(ix, len(lam)), "theta": edge(iy, len(th))}, "lambda0_best_theta_LL": float(np.nanmax(M[i0])), "gain_vs_lambda0_total_loglik": float((np.nanmax(M) - np.nanmax(M[i0])) * N),
            "region_within_1.92": {"lambda": list(region_extent(None, lam, ((np.nanmax(M) - M) * N < 1.92).any(axis=1))), "theta": list(region_extent(None, th, ((np.nanmax(M) - M) * N < 1.92).any(axis=0)))},
            "best_fold_A": {"lambda": float(lam[ia[0]]), "theta": float(th[ia[1]])}, "best_fold_B": {"lambda": float(lam[ib[0]]), "theta": float(th[ib[1]])},
            "crossfit_A_to_B_gain_vs_lambda0_per_step": float(MB[ia] - MB[i0, ia[1]]), "crossfit_B_to_A_gain_vs_lambda0_per_step": float(MA[ib] - MA[i0, ib[1]]),
            "cells_masked_underflow": int((un > 0.01).sum())}
    fig.suptitle("Boston–Cambridge bike routes (E6a): path-integral model, theta × lambda sweep", y=.995); fig.tight_layout(); fig.savefig(os.path.join(FIG, "sweep_boston_theta_lambda.png")); plt.close(fig)


# ------------------------------------------------------------------ E6b Concepción
def do_e6b():
    f = os.path.join(HERE, "res_e6b_sweep.pkl")
    if not os.path.exists(f): return
    D = pickle.load(open(f, "rb")); out, LAM, TH, BE = D["out"], D["LAM"], np.array(D["TH"]), D["BE"]
    fx = os.path.join(HERE, "res_e6b_sweep_ext.pkl")
    if os.path.exists(fx):
        X = pickle.load(open(fx, "rb")); out = {**out, **X["out"]}
        TH = np.array(sorted({k[1] for k in out})); LAM = np.array(sorted({float(k[2]) for k in out}))
    layers = [l for l in ("osm", "worldcover") if any(k[0] == l and k[2] != 0.0 for k in out)]
    groups = ("leisure", "work", "other")
    fig, ax = plt.subplots(len(layers) * len(groups), 3, figsize=(14, 3.6 * len(layers) * len(groups)))
    row = 0
    for layer in layers:
        for grp in groups:
            # M[theta, lambda]: test LL per trip, beta picked on the fit half, averaged over both directions (weighted by n_test)
            M = np.full((len(TH), len(LAM)), np.nan); Mor = M.copy(); ns = 0; BB = M.copy()
            for i, th in enumerate(TH):
                for j, lam in enumerate(LAM):
                    r = out.get((layer, float(th), float(lam))) or out.get((layer, th, lam))
                    if r is None: continue
                    num = den = 0; bb = []
                    for dr in "AB":
                        tr, te, n = r[(grp, dr)]
                        if np.all(np.isnan(tr)): continue
                        k = int(np.nanargmax(tr)); num += te[k] * n; den += n; bb.append(BE[k])
                    M[i, j] = num / den if den else np.nan; BB[i, j] = np.mean(bb) if bb else np.nan; ns = den
            N = ns
            a = ax[row]
            iy, ix = heat(a[0], M, LAM, TH, "lambda (green weight)", "theta", N, f"{layer} / {grp}: test LL per trip\n(β chosen on fit half; white contour ΔLL=1.92)")
            i0 = int(np.where(LAM == 0)[0][0])
            for t in TH:
                j = int(np.where(TH == t)[0][0]); a[1].plot(range(len(LAM)), (M[j] - M[j, i0]) * N, label=f"theta={t:g}")
            a[1].set_xticks(range(len(LAM))); a[1].set_xticklabels([f"{x:.3g}" for x in LAM], rotation=60, fontsize=6); a[1].axhline(0, c="k", lw=.5); a[1].legend(fontsize=6)
            a[1].set_yscale("symlog", linthresh=5); a[1].set_ylabel("total gain vs lambda=0 at same theta (symlog)"); a[1].set_xlabel("lambda"); a[1].set_title("lambda profiles", fontsize=9)
            bl = np.nanmax(M, axis=0); a[2].plot(range(len(LAM)), (bl - bl[i0]) * N, "o-", label="theta re-optimised"); a2 = a[2].twinx(); a2.plot(range(len(LAM)), np.log2(TH[np.nanargmax(M, axis=0)]), "s--", c="C1"); a2.set_ylabel("log2(best theta | lambda)", color="C1")
            a[2].set_xticks(range(len(LAM))); a[2].set_xticklabels([f"{x:.3g}" for x in LAM], rotation=60, fontsize=6); a[2].axhline(0, c="k", lw=.5); a[2].legend(fontsize=6); a[2].set_xlabel("lambda"); a[2].set_title("profile over lambda; best theta by lambda", fontsize=9)
            SUM[f"e6b_{layer}_{grp}"] = {"n_test_per_direction_sum": float(N), "best": {"theta": float(TH[iy]), "lambda": float(LAM[ix]), "test_LL": float(M[iy, ix]), "beta": float(BB[iy, ix])},
                "edge": {"theta": edge(iy, len(TH)), "lambda": edge(ix, len(LAM)), "beta_at_grid_edge": bool(BB[iy, ix] <= BE[0] * 1.01 or BB[iy, ix] >= BE[-1] * .99)},
                "lambda0_best": {"theta": float(TH[np.nanargmax(M[:, i0])]), "test_LL": float(np.nanmax(M[:, i0]))}, "gain_best_vs_lambda0_per_trip": float(np.nanmax(M) - np.nanmax(M[:, i0])),
                "region_within_1.92": {"lambda": list(region_extent(None, LAM, ((np.nanmax(M) - M) * N < 1.92).any(axis=0))), "theta": list(region_extent(None, TH, ((np.nanmax(M) - M) * N < 1.92).any(axis=1)))}}
            row += 1
    fig.suptitle("Gran Concepción walking destinations (E6b): theta × lambda sweep", y=.998); fig.tight_layout(); fig.savefig(os.path.join(FIG, "sweep_e6b_theta_lambda.png")); plt.close(fig)


def do_low():
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.6)); ok = False
    for a, (m, lab) in zip(ax, (("a_pie", "walking"), ("auto", "car"), ("bici", "bike"))):
        f = os.path.join(HERE, f"res_eod_sweep_{m}_lowgamma.npz"); g = os.path.join(HERE, f"res_eod_sweep_{m}.npz")
        if not (os.path.exists(f) and os.path.exists(g)): continue
        ok = True; lo = np.load(f); d = np.load(g); th = np.r_[lo["theta"], d["theta"]]
        sel = lambda TR, TE: TE[np.arange(len(TR)), np.nanargmax(TR, axis=1)]
        te = np.r_[sel(lo["train"], lo["test"]), sel(d["train"], d["test"])]
        a.semilogx(th, te, "o-", ms=3); a.axvline(d["theta"][0], c="0.7", ls=":"); a.axhline(np.nanmax(d["sp_test"]), c="C3", ls=":", label="shortest path"); a.axhline(NODIST.get(f"eod_{m}", np.nan), c="k", ls="--", label="no distance")
        a.set_ylim(np.nanmax(te) - 0.4, np.nanmax(te) + 0.03); a.set_title(f"Concepción {lab}: wide theta range (beta=theta·gamma below 0.06)", fontsize=9); a.set_xlabel("theta (1/km)"); a.set_ylabel("test log-lik per trip"); a.legend(fontsize=7)
        SUM[f"low_theta_{m}"] = {"best_theta": float(th[np.nanargmax(te)]), "best_test_LL": float(np.nanmax(te)), "theta_min_tested": float(th[0]),
            "best_gamma_hot_limit": float(lo["beta"][np.nanargmax(lo["train"][0])]), "test_LL_at_theta_min": float(te[0]), "flat_within_0.003_of_best": [float(th[(np.nanmax(te) - te) < .003].min()), float(th[(np.nanmax(te) - te) < .003].max())]}
    if ok: fig.tight_layout(); fig.savefig(os.path.join(FIG, "sweep_low_theta_limit.png"))
    plt.close(fig)


def summary_fig():
    keys = [k for k in SUM if k.startswith(("eod", "bluebikes"))]
    if not keys: return
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6)); y = np.arange(len(keys))
    for i, k in enumerate(keys):
        s = SUM[k]; lo, hi = s["theta_range_within_1.92"]; ax[0].plot([lo, hi], [i, i], "-", c="C0", lw=4, alpha=.5); ax[0].plot(s["theta_selected_with_beta_on_fit"]["theta"], i, "r*")
        b = s["theta_beta_region_within_1.92"]["beta"]; ax[1].plot(b, [i, i], "-", c="C2", lw=4, alpha=.5); ax[1].plot(s["theta_selected_with_beta_on_fit"]["beta"], i, "r*")
        ax[0].plot(s["theta_grid"], [i - .3] * 2, "|", c="k", ms=6); ax[1].plot(s["beta_grid"], [i - .3] * 2, "|", c="k", ms=6)
    for a, t in zip(ax, ("theta (1/km)", "beta")):
        a.set_xscale("log"); a.set_yticks(y); a.set_yticklabels(keys if a is ax[0] else []); a.set_xlabel(t); a.set_title(f"{t}: range within 1.92 log-lik of best (bar), best (*), grid (ticks)", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "sweep_identifiability_summary.png")); plt.close(fig)


if __name__ == "__main__":
    do_eod(); do_bb(); do_boston(); do_e6b(); do_low(); summary_fig()
    json.dump(SUM, open(os.path.join(HERE, "sweep_summary.json"), "w"), indent=1)
    print(json.dumps(SUM, indent=1)[:6000])
