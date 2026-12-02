"""run_diag_swap.py: cleaned Concepcion walks (implausible-speed walking trips dropped in fit and test), joint nested model, isolating WHICH mode's impedance
drives K1: PIall, SPall (walk SPpen lambda=0.003906, bike/car SPpen), SWAPwalk (walk PI theta=256, bike/car SPpen), SWAPbc (walk SPpen, bike/car PI)."""
import copy, json, multiprocessing as mp, os, pickle, sys, tempfile, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); BB = os.path.join(HERE, "..", "barrido"); sys.path[:0] = [HERE, os.path.join(HERE, "..", "codigo", "bluebikes")]
os.environ["E2_TMP"] = tempfile.mkdtemp(prefix="swap_"); TMP = os.environ["E2_TMP"]
import run_eod_e2 as M
MATS = sys.argv[1]; PROCS = int(os.environ.get("PROCS", "2"))
if __name__ == "__main__":
    t0 = time.time(); v, cells, _ = M.prep(); nc = len(cells); cid = {c: k for k, c in enumerate(cells)}
    tr, te, chosen, prof = pickle.load(open(os.path.join(HERE, "e2_stage1.pkl"), "rb"))
    Csp = np.load(os.path.join(HERE, "data", "e2_a_pie_sp_None.npy")).astype(float); w = (v.modo == "a pie"); o = v.oc.map(cid).values; d = v.dc.map(cid).values
    sp_ = np.where(w, Csp[o, d] / (v.minutos.values / 60), np.nan); bad = w & ((sp_ > 7) | (sp_ < 1)); v2 = v[~bad]
    tr2 = {m: M.counts(v2[(v2.modo == m) & v2.ajuste], cid, nc) for m in M.MODES}; te2 = {m: M.counts(v2[(v2.modo == m) & ~v2.ajuste], cid, nc) for m in M.MODES}
    Ttr = [tr2[m] for m in M.MODES]; Tte = [te2[m] for m in M.MODES]; print("dropped", int(bad.sum()), flush=True)
    pi_w = {"kind": "pi", "param": 256.0, "ll_fit": 0, "beta_single": 0, "path": os.path.join(MATS, "a_pie_pi_256.0.npy")}
    sp_w = {"kind": "sp_logdeg", "param": 0.003906, "ll_fit": 0, "beta_single": 0, "path": os.path.join(MATS, "a_pie_sp_logdeg_0.003906.npy")}

    def variant(walk, bc):
        out = {m: {"SP": chosen[m]["SP"]} for m in M.MODES}
        out["a pie"]["PI"] = walk; out["a pie"]["SPpen"] = walk
        for m in ("bici", "auto"):
            out[m]["PI"] = chosen[m][bc]; out[m]["SPpen"] = chosen[m][bc]
        return out

    def stage2(ch, jobs):
        dp = os.path.join(TMP, "s2_%d.pkl" % len(os.listdir(TMP))); pickle.dump(dict(chosen=ch, Ttr=Ttr, Tte=Tte), open(dp, "wb")); PO = {}; info = {}
        with mp.get_context("spawn").Pool(PROCS, initializer=M._init2, initargs=(dp,)) as pool:
            for key, inf, po in pool.imap_unordered(M.stage2_one, jobs):
                PO[key] = po; info[key] = inf; print("fit", key, inf["ll_test"], round(time.time() - t0), flush=True)
        return PO, info
    # slots of one chosen dict: "PI" = PIall (walk PI, bike/car PI); "SPpen" = SPall; "SP" = SWAPwalk (walk PI, bike/car SPpen)
    vA, vB, vC = variant(pi_w, "PI"), variant(sp_w, "SPpen"), variant(pi_w, "SPpen")
    ch1 = {m: {"PI": vA[m]["PI"], "SPpen": vB[m]["SPpen"], "SP": vC[m]["PI"]} for m in M.MODES}
    PO1, i1 = stage2(ch1, [("PI", "nested"), ("SPpen", "nested"), ("SP", "nested")])
    vD = variant(sp_w, "PI")       # SWAPbc: walk SPpen, bike/car PI
    ch2 = {m: {"PI": vD[m]["PI"], "SPpen": vB[m]["SPpen"], "SP": vB[m]["SPpen"]} for m in M.MODES}
    PO2, i2 = stage2(ch2, [("PI", "nested")])
    rng = np.random.default_rng(0); idx = [rng.integers(0, nc, nc) for _ in range(1000)]; wall = sum(T.sum(1) for T in Tte)

    def boot(a, b, mode=None):
        dd, ww = (a["joint"] - b["joint"], wall) if mode is None else (a["joint_m"][mode] - b["joint_m"][mode], Tte[mode].sum(1))
        bs = [dd[i].sum() / max(ww[i].sum(), 1) for i in idx]
        return {"gain": float(dd.sum() / ww.sum()), "CI95": [float(x) for x in np.percentile(bs, [2.5, 97.5])]}

    def k1(a, b): return {"all": boot(a, b), **{M.EN[M.MODES[k]]: boot(a, b, k) for k in range(3)}}
    S = PO1[("SPpen", "nested")]
    out = {"dropped_trips": int(bad.sum()), "PIall_minus_SPall": k1(PO1[("PI", "nested")], S),
           "SWAPwalk(walk PI256, bike/car SPpen)_minus_SPall": k1(PO1[("SP", "nested")], S),
           "SWAPbc(walk SPpen, bike/car PI)_minus_SPall": k1(PO2[("PI", "nested")], S),
           "ll_test": {"PIall": i1[("PI", "nested")]["ll_test"], "SPall": i1[("SPpen", "nested")]["ll_test"],
                       "SWAPwalk": i1[("SP", "nested")]["ll_test"], "SWAPbc": i2[("PI", "nested")]["ll_test"]}, "seconds": round(time.time() - t0)}
    json.dump(out, open(os.path.join(BB, "res_diag_swap.json"), "w"), indent=1); print(json.dumps(out, indent=1))
