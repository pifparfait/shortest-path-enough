"""bluebikes_sweep.py - theta-beta sweep for the Bluebikes destination model on the OSM network (untyped cost).
Fit month -> test month, as in run_osm.py (stable F, same stations/destination model). Saves train/test LL per trip on the grid.
    python bluebikes_sweep.py   -> res_bluebikes_sweep.npz  (two month pairs)"""
import os, sys, pickle, tempfile, time
import multiprocessing as mp
import numpy as np
G_ = os.path.dirname(os.path.abspath(__file__)); BB = os.path.join(G_, "..", "codigo", "bluebikes"); sys.path.insert(0, BB)
import bluebikes_model as bm
from osm_network import load_osm
import run_osm as RO
from rsp_stable import log_zh_stable
TH = 2.0 ** (np.arange(-8, 21) / 2)
BE = np.geomspace(1e-3, 100.0, 61)
PAIRS = [("202607", "202608", "2026-07 to 2026-08"), ("202407", "202608", "2024-07 to 2026-08")]
CTX = {}


def _init(path): CTX.update(pickle.load(open(path, "rb")))


def task(args):
    pi, th = args; c = CTX[pi]; G, nodes, Ttr, Tte = c["G"], c["nodes"], c["Ttr"], c["Tte"]
    C = RO.dist_sp(G.net(), nodes, G.n) if th is None else -log_zh_stable(G.r, G.c, G.L, G.n, nodes, th) / th
    C = np.where(np.isfinite(C), C, 1e3); tr = np.zeros(len(BE)); te = np.zeros(len(BE))
    for k, b in enumerate(BE):
        A = bm.fit_dest(C, Ttr, b); ltr, P = bm.loglik_dest(C, A, b, Ttr)
        tr[k] = ltr; te[k] = (Tte * np.log(np.maximum(P, 1e-300))).sum() / Tte.sum()
    return args, tr, te


if __name__ == "__main__":
    t0 = time.time(); G0 = load_osm(os.path.join(BB, "data", "osm.osm.gz")); ctx = {}
    os.chdir(BB)
    for pi, (a, b, lab) in enumerate(PAIRS):
        tr, te = bm.load_trips(a), bm.load_trips(b); st = bm.stations(tr, te)
        st = st.loc[sorted(set(tr.start_station_id) & set(te.start_station_id))]
        G, nodes, _ = RO.attach_stations(G0, st); sid = {s: k for k, s in enumerate(st.index)}
        ctx[pi] = dict(G=G, nodes=nodes, Ttr=bm.od_counts(tr, sid, len(st)), Tte=bm.od_counts(te, sid, len(st)))
        print(lab, len(st), "stations", int(ctx[pi]["Ttr"].sum()), int(ctx[pi]["Tte"].sum()), flush=True)
    path = tempfile.NamedTemporaryFile(suffix=".pkl", delete=False).name; pickle.dump(ctx, open(path, "wb"))
    specs = [(pi, t) for pi in ctx for t in [None] + list(TH[::-1])]
    out = {pi: dict(train=np.zeros((len(TH), len(BE))), test=np.zeros((len(TH), len(BE)))) for pi in ctx}; sp = {}
    with mp.get_context("spawn").Pool(int(os.environ.get("PROCS", "9")), initializer=_init, initargs=(path,)) as pool:
        for (pi, th), tr, te in pool.imap_unordered(task, specs):
            if th is None: sp[pi] = (tr, te)
            else: i = int(np.argmin(abs(TH - th))); out[pi]["train"][i], out[pi]["test"][i] = tr, te
            print(pi, th, f"{np.max(te):.4f}", f"{time.time()-t0:.0f}s", flush=True)
    np.savez(os.path.join(G_, "res_bluebikes_sweep.npz"), theta=TH, beta=BE, labels=[p[2] for p in PAIRS],
             **{f"{k}{pi}": out[pi][k] for pi in out for k in ("train", "test")},
             **{f"sp_{k}{pi}": sp[pi][j] for pi in sp for j, k in enumerate(("train", "test"))})
    print("done", time.time() - t0)
