"""r7_routes.py: R7 (c), Concepcion. Route plausibility and expected link flows with the route dispersion theta_R (estimated on GPS routes, rutas/r2_concepcion_*.json:
8 for walk, bike and car) against the destination-calibrated theta_D (1, 32, 1) and all-or-nothing shortest path. Demand = the 1e6 agents of E9 (draw_decisions seed 777).
Routes: 20,000 per mode re-sampled as in review_r5/e1_cycles.py (same agents, same seeds). Flows: exact expectation (e9_lib), per-destination potential shift. Env: FEYNMAN_DIR."""
import json, os, sys, time
import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
FEY = os.environ["FEYNMAN_DIR"]; sys.path.insert(0, os.path.join(FEY, "review_r5"))
import r5_common as R
import e9_lib as L
import e1_cycles as E1
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
OUT = os.environ["OUTJ"]
X = R.model(); M = X["M"]; M.E.leer_vias = lambda shp, bbox: R._read_shp(shp, bbox)
nc = len(X["cells"]); orig, dest, mode = R.draw_decisions(X["q"], X["Pj"], 1_000_000, 777)
TH_D = {"walk": 1.0, "bike": 32.0, "car": 1.0}
TH_R = {}
for m, f in (("walk", "a_pie"), ("bike", "bici"), ("car", "auto")):
    TH_R[m] = float(json.load(open(os.path.join(FEY, "rutas", f"r2_concepcion_{f}.json")))["modelos"]["Integral de caminos"]["theta"])
res = {"theta_D": TH_D, "theta_R": TH_R, "agents": 1_000_000, "modes": {}}
quiet = lambda *a: None
for mi, m in enumerate(M.MODES):
    en = ["walk", "bike", "car"][mi]; G, nodes = M.build_graph(m, X["cells"], R.SHP)
    sel = mode == mi; Q = np.zeros((nc, nc)); np.add.at(Q, (orig[sel], dest[sel]), 1.0)
    out = {"agents": int(sel.sum())}; flows = {}
    # all-or-nothing shortest path (one predecessor tree per origin, minimum-length parallel edge)
    net = L.Net(G, 1.0); n = net.n
    key = net.r.astype(np.int64) * n + net.c; oo = np.lexsort((net.L, key)); ks = key[oo]; first = np.r_[True, ks[1:] != ks[:-1]]; eid = oo[first]; ekey = ks[first]
    Mx = sp.csr_matrix((net.L[eid], (net.r[eid], net.c[eid])), shape=(n, n)); fsp = np.zeros(len(net.r))
    for o in np.where(Q.sum(1) > 0)[0]:
        dist, pred = dijkstra(Mx, directed=True, indices=nodes[o], return_predecessors=True)
        load = np.zeros(n); np.add.at(load, nodes, Q[o]); load[~np.isfinite(dist)] = 0.0
        order = np.argsort(np.where(np.isfinite(dist), dist, -1.0), kind="stable")[::-1]
        for v in order[load[order] >= 0]:
            if load[v] > 0 and pred[v] >= 0: load[pred[v]] += load[v]
        vv = np.where((load > 0) & (pred >= 0))[0]
        k = pred[vv].astype(np.int64) * n + vv; pos = np.searchsorted(ekey, k); assert (ekey[pos] == k).all(); np.add.at(fsp, eid[pos], load[vv])
    flows["sp"] = fsp; log(en, "SP all-or-nothing done")
    for tag, th in (("theta_D", TH_D[en]), ("theta_R", TH_R[en])):
        net = L.Net(G, th)
        dem = lambda j, n=net.n: (lambda s: (np.add.at(s, nodes, Q[:, j]), s)[1])(np.zeros(n))
        lz, F, fe, occ, _ = L.precompute(net, nodes, dem, f"{en}-{tag}", quiet, shifted=True)
        flows[tag] = fe; log(en, tag, "policy and expected flows done")
        rng = np.random.default_rng(E1.SEED + mi); ag = np.where(mode == mi)[0][:20000]; o, d = orig[ag], dest[ag]; na = len(ag)
        P, Ed, fail = E1.sample_paths(net, lz, nodes, o, d, rng); nd, cut, ed, cut2 = E1.assemble(P, Ed, na)
        spc = np.zeros(na)
        for u in np.unique(o):
            a = np.where(o == u)[0]; spc[a] = dijkstra(Mx, directed=True, indices=nodes[u])[nodes[d[a]]]
        cost = np.zeros(na); rev = np.zeros(na, bool); back = np.zeros(na, bool)
        for i in range(na):
            seq = nd[cut[i]:cut[i + 1]]; cost[i] = net.L[ed[cut2[i]:cut2[i + 1]]].sum(); rev[i] = len(np.unique(seq)) < len(seq)
            if len(seq) >= 3: back[i] = (seq[2:] == seq[:-2]).any()
        ok = ~fail & (spc > 0) & np.isfinite(spc); cr = cost[ok] / spc[ok]
        out[f"routes_{tag}"] = {"theta": th, "n": int(ok.sum()), "failed": int(fail.sum()), "share_revisit": float(rev[ok].mean()), "share_immediate_backtrack": float(back[ok].mean()),
                                "cost_ratio_mean": float(cr.mean()), "cost_ratio_p95": float(np.percentile(cr, 95)), "mean_length_km": float(cost[ok].mean()), "mean_sp_length_km": float(spc[ok].mean())}
        log(en, tag, out[f"routes_{tag}"]); del lz, P, Ed
    Ln = net.L if False else None
    LL = L.Net(G, 1.0).L; km_sp = float((flows["sp"] * LL).sum()); fl = {"sp_person_km": km_sp}
    for tag in ("theta_D", "theta_R"):
        f = flows[tag]; u = (f > 1e-9) | (flows["sp"] > 0); unused = flows["sp"] == 0
        fl[tag] = {"corr_with_sp_all_edges": float(np.corrcoef(f, flows["sp"])[0, 1]), "corr_with_sp_edges_with_flow": float(np.corrcoef(f[u], flows["sp"][u])[0, 1]),
                   "person_km": float((f * LL).sum()), "person_km_ratio_to_sp": float((f * LL).sum() / km_sp),
                   "share_traversals_on_edges_sp_does_not_use": float(f[unused].sum() / f.sum()), "share_person_km_on_edges_sp_does_not_use": float((f * LL)[unused].sum() / (f * LL).sum())}
    out["flows"] = fl; res["modes"][en] = out; log(en, fl)
    np.savez_compressed(os.path.join(os.environ["FLOWDIR"], f"r7_flows_{en}.npz"), **{k: v.astype(np.float32) for k, v in flows.items()})
    json.dump(res, open(OUT, "w"), indent=1)
log("done")
