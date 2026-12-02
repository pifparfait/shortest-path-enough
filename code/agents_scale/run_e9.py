"""run_e9.py - E9: agents at scale with the Concepcion joint destination+mode model of E2 (PI impedance, common attractiveness, mu=1 as fitted).
    python run_e9.py [N list, e.g. 10000,100000,1000000]      env: MODES=walk,bike,car  ROUTES_MAX=1000000
"""
import json, os, pickle, resource, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); FEY = os.path.join(HERE, "..")
sys.path[:0] = [os.path.join(FEY, "gran_concepcion"), os.path.join(FEY, "codigo", "bluebikes"), HERE]
os.environ.setdefault("E2_TMP", "/tmp/e9_tmp")
import h3
from scipy.special import logsumexp
import run_eod_e2 as M
import e9_lib as L

SHP = os.path.expanduser("~/Documents/santiago_synthetic_population_v2/data/osm/raw/chile-250101-free-shp/gis_osm_roads_free_1.shp")
MODES = M.MODES; EN = M.EN; THETA = {"a pie": 1.0, "bici": 32.0, "auto": 1.0}
NPY = ["e2_a_pie_pi_1.0", "e2_bici_pi_32.0", "e2_auto_pi_1.0"]
t00 = time.time(); SAVE = {}
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
def log(*a): print(f"[{time.time()-t00:6.0f}s rss {rss():.1f}GB]", *a, flush=True)


def cmp(sim, exp):
    m = (exp > 0) | (sim > 0); d = sim[m] - exp[m]
    return {"corr": float(np.corrcoef(sim[m], exp[m])[0, 1]), "max_abs_diff": float(np.abs(d).max()), "nrmse": float(np.linalg.norm(d) / np.linalg.norm(exp[m])),
            "dispersion": float((d ** 2).sum() / max(exp[m].sum(), 1e-12)), "n": int(m.sum())}


def main(Ns):
    use = os.environ.get("MODES", "walk,bike,car").split(","); rmax = int(float(os.environ.get("ROUTES_MAX", "1e6")))
    out = {"N": {}, "stages": {}}
    # ---- model as fitted in E2 (PI, nested with mu=1 = MNL, common A_d)
    v, cells, _ = M.prep(); nc = len(cells)
    tr, te, chosen, prof = pickle.load(open(os.path.join(M.E.HERE, "e2_stage1.pkl"), "rb"))
    Ttr = [tr[m] for m in MODES]; Dj = sum(T.sum(0) for T in Ttr) + M.E.ALPHA
    th = np.array(json.load(open(os.path.join(M.E.HERE, "res_eod_e2.json")))["models"]["PI/nested"]["theta"])
    Cs = [np.where(np.isfinite(C), C, 1e3) for C in (np.load(os.path.join(M.E.HERE, "data", n + ".npy")).astype(float) for n in NPY)]
    ll, A = M.conc_ll(th, Cs, Ttr, Dj, None)
    asc = np.array([0.0, th[0], th[1]]); beta = th[2:5]; mu = th[5]
    V = np.stack([asc[k] - beta[k] * Cs[k] for k in range(3)]); S = logsumexp(V, axis=0)
    Ld = np.log(A)[None, :] + mu * S; np.fill_diagonal(Ld, -np.inf)
    Pd = np.exp(Ld - logsumexp(Ld, axis=1)[:, None]); Pm = np.exp(V - S[None])
    Pj = np.stack([Pd * Pm[k] for k in range(3)], axis=2)                 # (o, d, m)
    cid = {c: k for k, c in enumerate(cells)}
    q = np.bincount(v.oc.map(cid).values, minlength=nc).astype(float); q /= q.sum()
    log(f"model: {nc} cells, E2 train ll check {ll/sum(T.sum() for T in Ttr):.4f}, mu={mu}, joint P sums {Pj.sum(2).sum(1).min():.6f}")
    exact_dm = np.einsum("o,odm->dm", q, Pj)                              # exact destination x mode shares
    # ---- stage 1: impedance + policy precompute and exact flows (per mode)
    NET, LZ, EXP = {}, {}, {}; st = {}
    for mi, m in enumerate(MODES):
        if EN[m] not in use: continue
        t0 = time.time(); G, nodes = M.build_graph(m, cells, SHP); t_graph = time.time() - t0
        net = L.Net(G, THETA[m])
        dem = lambda j, mi=mi, nodes=nodes, n=net.n: (lambda s: (s.__setitem__(nodes, q * Pj[:, j, mi]), s)[1])(np.zeros(n))
        t0 = time.time()
        lz, F, fe, occ, t_flow = L.precompute(net, nodes, dem, EN[m], log, shifted=(m == "bici"))
        t_pre = time.time() - t0
        Fc = np.where(np.isfinite(F), F, 1e3); fin = (Cs[mi] < 1e2)
        st[EN[m]] = {"nodes": int(net.n), "edges": int(len(net.r)), "build_graph_s": t_graph, "precompute_impedance_policy_and_exact_flows_s": t_pre, "of_which_exact_flows_s": t_flow,
                     "lz_array_GB": lz.nbytes / 1e9, "max_abs_diff_F_vs_E2_matrix_km": float(np.abs(Fc[fin] - Cs[mi][fin]).max()), "median_abs_diff": float(np.median(np.abs(Fc[fin] - Cs[mi][fin])))}
        log(f"[{EN[m]}] {st[EN[m]]}")
        cell = np.array([cid.get(h3.latlng_to_cell(a, b, 9), -1) for a, b in zip(net.lat, net.lng)])
        NET[m], LZ[m] = (net, nodes), lz; EXP[m] = (fe, occ, cell)
    out["stages"] = st
    # ---- per N
    cum = np.cumsum(Pj.reshape(nc, -1), axis=1); cum /= cum[:, -1:]
    for N in Ns:
        rng = np.random.default_rng(N); res = {}
        t0 = time.time(); orig = rng.choice(nc, size=N, p=q)
        dm = np.empty(N, np.int64)
        for o in np.unique(orig):
            idx = np.where(orig == o)[0]; dm[idx] = np.minimum(np.searchsorted(cum[o], rng.random(len(idx))), cum.shape[1] - 1)
        dest, mode = dm // 3, dm % 3; t_dec = time.time() - t0
        sim_dm = np.bincount(dest * 3 + mode, minlength=nc * 3).reshape(nc, 3) / N
        ex_d, sm_d = exact_dm.sum(1), sim_dm.sum(1)
        res["decisions"] = {"seconds": t_dec, "per_agent_us": t_dec / N * 1e6,
                            "destination_share": {**cmp(sm_d, ex_d), "expected_nrmse_from_sampling": float(np.sqrt((ex_d * (1 - ex_d) / N).sum()) / np.linalg.norm(ex_d))},
                            "mode_share_exact": exact_dm.sum(0).tolist(), "mode_share_sim": sim_dm.sum(0).tolist(),
                            "mode_share_max_abs_diff": float(np.abs(sim_dm.sum(0) - exact_dm.sum(0)).max()), "joint_dest_mode_share": cmp(sim_dm.ravel(), exact_dm.ravel())}
        R = min(N, rmax); sub = slice(0, R); res["routes_sampled"] = R; res["routes"] = {}
        for mi, m in enumerate(MODES):
            if m not in NET: continue
            net, nodes = NET[m]; sel = np.where(mode[sub] == mi)[0]
            t0 = time.time(); ec, nc_, nsteps, failed = L.sample_routes(net, LZ[m], nodes, orig[sub][sel], dest[sub][sel], rng); t_r = time.time() - t0
            fe, occ, cell = EXP[m]; nm = len(sel)
            # expected for these agents: per-agent expectation (over origin, destination, mode) times number of agents of this mode drawn... use R-scaled expectation
            ex_e = fe * R; sim_e = ec
            ex_c = np.bincount(np.maximum(cell, 0), weights=occ * (cell >= 0), minlength=nc) * R; sim_c = np.bincount(np.maximum(cell, 0), weights=ncount_w(nc_, cell), minlength=nc)
            res["routes"][EN[m]] = {"agents": int(nm), "seconds": t_r, "per_route_ms": t_r / max(nm, 1) * 1e3, "mean_steps": nsteps / max(nm, 1), "failed": int(failed),
                                    "link_flows": cmp(sim_e, ex_e), "cell_visits": cmp(sim_c, ex_c), "expected_total_link_traversals": float(ex_e.sum()), "sim_total": float(sim_e.sum())}
            if N == max(Ns): SAVE[EN[m]] = (sim_e.astype(np.float32), ex_e.astype(np.float32), sim_c, ex_c)
            log(f"N={N} {EN[m]}: {nm} routes in {t_r:.0f}s, steps/route {nsteps/max(nm,1):.1f}, link corr {res['routes'][EN[m]]['link_flows']['corr']:.4f}")
        res["rss_GB"] = rss(); out["N"][str(N)] = res
        json.dump(out, open(os.path.join(HERE, "res_e9.json"), "w"), indent=1)
        log(f"N={N} done: decisions {t_dec:.1f}s")
    np.savez_compressed(os.path.join(HERE, 'res', 'e9_flows_Nmax.npz'), **{f'{k}_{n}': a for k, v in SAVE.items() for n, a in zip(('sim_link', 'exp_link', 'sim_cell', 'exp_cell'), v)})
    out["peak_rss_GB"] = rss(); out["total_seconds"] = time.time() - t00
    json.dump(out, open(os.path.join(HERE, "res_e9.json"), "w"), indent=1)


def ncount_w(ncount, cell): return ncount * (cell >= 0)


if __name__ == "__main__":
    main([int(float(x)) for x in (sys.argv[1] if len(sys.argv) > 1 else "1e4,1e5,1e6").split(",")])
