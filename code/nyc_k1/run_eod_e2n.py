"""
run_eod_e2c.py — E2C (see E2C_PROTOCOLO.md): E2B protocol (E2 + Amendment 1) replicated in Seattle with PSRC (King County tracts).
Reuses ../twin_cities/run_eod_e2b.py (graph building, stage 1, chunked PI) with Seattle data, bbox and projection;
b2 is fitted from the start as in E2B Amendment 1 (start = MNL betas, up to 400 iterations).

    python -I run_eod_e2n.py <New York roads shp> <data root> <unit Manhattan|Brooklyn|NYC> [procs]
(adapted from ../seattle/run_eod_e2c.py; see E2N_PROTOCOL.md)
"""
import json, multiprocessing as mp, os, pickle, shutil, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__)); TC = os.path.join(HERE, "..", "twin_cities")
sys.path[:0] = [TC, os.path.join(HERE, "..", "gran_concepcion"), os.path.join(HERE, "..", "codigo", "bluebikes")]
UNIT, ROOT = sys.argv[3], sys.argv[2]
DATA = os.path.join(ROOT, UNIT)
os.environ.setdefault("E2_TMP", tempfile.mkdtemp(prefix="e2n_", dir=DATA))
import numpy as np, pandas as pd

import run_eod_e2b as B
import red_tc as RT
import run_eod as E
import run_eod_e2 as M
import run_eod_e2_am1 as A
import run_eod_e2b_am1 as AM

# --- Seattle adaptations
RT.LAT0, RT.LNG0 = {"Manhattan": (40.78, -73.97), "Brooklyn": (40.65, -73.95), "NYC": (40.70, -73.94)}[UNIT]
RT.KX = 111.32 * np.cos(np.radians(RT.LAT0))
B.DATA = DATA; B.TMP = os.environ["E2_TMP"]
MODES, EN, IMPS = M.MODES, M.EN, M.IMPS


def prep():
    v = pd.read_parquet(os.path.join(DATA, "viajes.parquet")).rename(columns={"hh_id": "hogar"})
    z = pd.read_parquet(os.path.join(DATA, "zonas.parquet")).set_index("GEOID")
    hog = np.sort(v.hogar.unique()); perm = np.random.default_rng(E.SEED).permutation(len(hog))
    v["ajuste"] = v.hogar.isin(set(hog[perm[: len(hog) // 2]]))
    cells = sorted(set(v.oc) | set(v.dc))
    zz = z.loc[cells]
    B.BBOX = (zz.lng.min() - 0.02, zz.lat.min() - 0.015, zz.lng.max() + 0.02, zz.lat.max() + 0.015)
    return v, cells, zz


def main(shp, procs=6):
    t0 = time.time(); v, cells, zones = prep(); nc = len(cells)
    print(f"{nc} tracts, {len(v)} trips: {v.modo.value_counts().to_dict()}, {v.hogar.nunique()} households, bbox {B.BBOX}", flush=True)
    tr, te, chosen, prof, gstats = B.stage1(v, cells, zones, shp, procs, t0)
    shutil.rmtree(B.TMP, ignore_errors=True)
    Ttr = [tr[m] for m in MODES]; Tte = [te[m] for m in MODES]
    dpath = os.path.join(tempfile.gettempdir(), f"e2n_{UNIT}_stage2.pkl")
    pickle.dump(dict(chosen=chosen, Ttr=Ttr, Tte=Tte), open(dpath, "wb"))
    res, PO = {}, {}
    jobs = [(i, s) for i in IMPS for s in ("nested", "mnl", "separate", "b1")]
    with mp.get_context("spawn").Pool(min(procs, len(jobs)), initializer=M._init2, initargs=(dpath,)) as pool:
        for key, info, po in pool.imap_unordered(A.job, jobs):
            res[key] = info; PO[key] = po
    b0 = {i: res[(i, "mnl")]["theta"][2:5] for i in IMPS}
    jobs = [(i, "b2") for i in IMPS]
    with mp.get_context("spawn").Pool(len(jobs), initializer=AM._init, initargs=(dpath, b0)) as pool:
        for key, info, po in pool.imap_unordered(AM.job, jobs):
            res[key] = info; PO[key] = po
    rng = np.random.default_rng(0); idx = [rng.integers(0, nc, nc) for _ in range(1000)]
    wall = sum(Tte[k].sum(1) for k in range(3))

    def boot(a, b, mode=None):
        if mode is None:
            dd = PO[a]["joint"] - PO[b]["joint"]; w = wall
        else:
            dd = PO[a]["joint_m"][mode] - PO[b]["joint_m"][mode]; w = Tte[mode].sum(1)
        bs = [dd[i].sum() / max(w[i].sum(), 1) for i in idx]
        return {"gain": float(dd.sum() / w.sum()), "CI95": [float(x) for x in np.percentile(bs, [2.5, 97.5])]}
    comps = {"K1 nested PI - nested SPpen": boot(("PI", "nested"), ("SPpen", "nested"))}
    for m in range(3):
        comps[f"K1 [{EN[MODES[m]]} test trips only]"] = boot(("PI", "nested"), ("SPpen", "nested"), m)
    comps["K1b nested SPpen - nested SP"] = boot(("SPpen", "nested"), ("SP", "nested"))
    for i in IMPS:
        comps[f"K2 nested - separate [{i}]"] = boot((i, "nested"), (i, "separate"))
        comps[f"K3 nested - MNL [{i}]"] = boot((i, "nested"), (i, "mnl"))
        comps[f"K2' MNL(common A_d) - b1 [{i}]"] = boot((i, "mnl"), (i, "b1"))
        comps[f"K2'' MNL(common A_d) - b2 [{i}]"] = boot((i, "mnl"), (i, "b2"))
    out = {"unit": UNIT, "zones": nc, "households": int(v.hogar.nunique()),
           "trips": {"total": int(len(v)), **{EN[m]: {"fit": int(tr[m].sum()), "test": int(te[m].sum())} for m in MODES}},
           "network_and_connectors": gstats,
           "chosen_network_params": {EN[m]: {k: {kk: vv for kk, vv in c.items() if kk != "path"} for k, c in chosen[m].items()} for m in MODES},
           "stage1_profiles": {EN[m]: prof[m] for m in MODES},
           "models": {f"{i}/{s}": res[(i, s)] for (i, s) in res}, "comparisons": comps, "seconds": round(time.time() - t0)}
    json.dump(out, open(os.path.join(HERE, f"res_e2n_{UNIT}.json"), "w"), ensure_ascii=False, indent=2, default=str)
    print(json.dumps(comps, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[4]) if len(sys.argv) > 4 else 6)
