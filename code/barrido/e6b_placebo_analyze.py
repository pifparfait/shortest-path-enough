"""e6b_placebo_analyze.py - real vs shifted-layer gain of the E6b theta-lambda selection (lambda up to 64, theta free). Run with .venv_gc python."""
import json, os, pickle
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import e6b_placebo as P
HERE = os.path.dirname(os.path.abspath(__file__))
real = {}
for f in ("res_e6b_sweep.pkl", "res_e6b_sweep_ext.pkl"): real.update(pickle.load(open(os.path.join(HERE, f), "rb"))["out"])
pl = pickle.load(open(os.path.join(HERE, "res_e6b_placebo.pkl"), "rb"))["out"]
norm = lambda d: {(k[0], round(float(k[1]), 6), round(float(k[2]), 6)): v for k, v in d.items()}
real, pl = norm(real), norm(pl)
GROUPS = ("leisure", "work", "other")


def cell(layer_key, base_layer, th, lam):
    if lam == 0.0: return real[(base_layer, round(th, 6), 0.0)]
    return (pl if "_s" in layer_key else real)[(layer_key, round(th, 6), round(lam, 6))]


def stat(layer_key, base_layer, grp):
    num = num0 = n = 0.0; sel = []
    for dr in "AB":
        best = None; best0 = None
        for th in P.TH_P:
            for lam in (0.0,) + P.LAM_P:
                tr, te, nn = cell(layer_key, base_layer, th, lam)[(grp, dr)]
                if np.all(np.isnan(tr)): continue
                k = int(np.nanargmax(tr)); sc = tr[k]
                if best is None or sc > best[0]: best = (sc, te[k], th, lam)
                if lam == 0.0 and (best0 is None or sc > best0[0]): best0 = (sc, te[k], th)
        num += (best[1] - best0[1]) * nn; n += nn; sel.append((best[2], best[3]))
    return num / n, sel


out = {}; fig, ax = plt.subplots(2, 3, figsize=(13, 6.5))
for r, layer in enumerate(("osm", "worldcover")):
    for c, grp in enumerate(GROUPS):
        g0, sel0 = stat(layer, layer, grp)
        pg = []; pl_lam = []
        for s in range(P.NSHIFT):
            key = f"{layer}_s{s}"
            if not all((key, round(th, 6), round(lam, 6)) in pl for th in P.TH_P for lam in P.LAM_P): continue
            g, sel = stat(key, layer, grp); pg.append(g); pl_lam += [x[1] for x in sel]
        pg = np.array(pg)
        out[f"{layer}_{grp}"] = {"real_gain_per_trip": g0, "real_selected(theta,lambda)_per_direction": sel0, "n_placebo": int(len(pg)),
            "placebo_mean": float(pg.mean()), "placebo_p95": float(np.percentile(pg, 95)), "placebo_max": float(pg.max()),
            "n_placebo_ge_real": int((pg >= g0).sum()), "p_value": float((1 + (pg >= g0).sum()) / (1 + len(pg))),
            "placebo_share_selecting_lambda_ge_32": float(np.mean(np.array(pl_lam) >= 32))}
        a = ax[r, c]; a.hist(pg, bins=12, color="0.7"); a.axvline(g0, c="r", lw=2); a.set_title(f"{layer} / {grp}: real {g0:+.3f}, placebo p95 {np.percentile(pg, 95):+.3f}", fontsize=9)
        a.set_xlabel("gain of selected (theta, lambda) over best lambda=0 (test LL per trip)"); a.set_ylabel("shifted layers")
fig.suptitle("E6b: shifted-layer placebo (lambda up to 64, theta 1/64 … 4 free)"); fig.tight_layout()
fig.savefig(os.path.join(HERE, "figures", "sweep_e6b_placebo.png")); json.dump(out, open(os.path.join(HERE, "res_e6b_placebo_summary.json"), "w"), indent=1)
for k, v in out.items(): print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})
