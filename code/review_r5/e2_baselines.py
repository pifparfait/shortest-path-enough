"""E2: computational baselines for the million-agent task (Concepcion, same networks / fitted costs / agents), one core, one method per process.
   python e2_baselines.py {engine|dijkstra|rl_loop|detour}      (CH: not run, see E2 report)
All methods route the SAME agents (origin cell, destination cell, mode from the E2 joint model; seed 777; first N agents) and accumulate node-visit counts
with np.bincount at every step (as the engine sampler does). Precompute = everything done once independent of N, excluding OSM graph build (12 s, common to all)
and the OD cost matrix of the model (common). Times: time.perf_counter, wall clock, single process (BLAS/LU single threaded; we set thread env vars to 1)."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
import json, resource, sys, time
import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r5_common as R
import e9_lib as L
METHOD = sys.argv[1]; NS = [10_000, 100_000, 1_000_000]; MODES = ["walk", "bike", "car"]
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9   # macOS: bytes
pc = time.perf_counter

def decisions():
    d = np.load(os.path.join(R.CACHE, "model.npz")); t = pc(); o, de, m = R.draw_decisions(d["q"], d["Pj"], 1_000_000, 777); return o, de, m, pc() - t

def minM(net):
    key = net.r.astype(np.int64) * net.n + net.c; oo = np.argsort(key, kind="stable"); ks = key[oo]; idx = np.where(np.r_[True, ks[1:] != ks[:-1]])[0]
    Lmin = np.minimum.reduceat(net.L[oo], idx); return sp.csr_matrix((Lmin, (net.r[oo][idx], net.c[oo][idx])), shape=(net.n, net.n))

def sample_sp_tree(pred, nodes, o, d, n):
    """a) follow predecessor tree from destination back to origin node (origin-rooted trees); returns steps, visit counts"""
    pos = nodes[d].copy(); on = nodes[o]; oi = o.copy(); nc = np.zeros(n); steps = 0; act = pos != on
    pos, on, oi = pos[act], on[act], oi[act]
    while len(pos):
        nc += np.bincount(pos, minlength=n); steps += len(pos)
        pos = pred[oi, pos]; k = pos != on; pos, on, oi = pos[k], on[k], oi[k]
    return nc, steps

def sample_detour(nxt, net, nodes, o, d, eps, rng, maxsteps=5000):
    """d) shortest path to destination (destination-rooted next-hop table) with prob eps per step of a uniformly random out-edge detour"""
    pos = nodes[o].copy(); dc = d.copy(); dn = nodes[d]; nc = np.zeros(net.n); steps = 0; act = pos != dn; pos, dc, dn = pos[act], dc[act], dn[act]; t = 0
    while len(pos) and t < maxsteps:
        nc += np.bincount(pos, minlength=net.n); steps += len(pos)
        det = rng.random(len(pos)) < eps
        rnd = net.c[net.ptr[pos] + np.minimum((rng.random(len(pos)) * net.deg[pos]).astype(np.int64), net.deg[pos] - 1)]
        pos = np.where(det, rnd, nxt[dc, pos]); k = pos != dn; pos, dc, dn = pos[k], dc[k], dn[k]; t += 1
    return nc, steps

def sample_rl_loop(net, lz, nodes, o, d, rng):
    """c) conventional recursive-logit simulation: one agent at a time, python loop, per-step neighbour probabilities from the stored log z (same policy)"""
    nc = np.zeros(net.n); steps = 0
    for a in range(len(o)):
        u = nodes[o[a]]; dn = nodes[d[a]]; dd = d[a]
        while u != dn:
            s, e = net.ptr[u], net.ptr[u + 1]; nb = net.c[s:e]
            p = net.W[s:e] * np.exp(lz[nb, dd].astype(np.float64) - float(lz[u, dd])); cs = np.cumsum(p)
            u = nb[min(np.searchsorted(cs, rng.random() * cs[-1]), len(nb) - 1)]; nc[u] += 1; steps += 1
    return nc, steps

out = {"method": METHOD, "modes": {}, "N": {}}
o_all, d_all, m_all, t_dec = decisions(); out["decision_draw_1e6_seconds"] = t_dec
bs = json.load(open(os.path.join(R.CACHE, "build_stats.json")))
e1 = json.load(open(os.path.join(R.HERE, "e1_cycles.json")))
pre = {}; per = {m: {N: 0.0 for N in NS} for m in MODES}; steps_ = {m: {N: 0 for N in NS} for m in MODES}; calib = {}
for mi, mode in enumerate(MODES):
    net, nodes = R.load_net(mode); sel = {N: np.where(m_all[:N] == mi)[0] for N in NS}
    t0 = pc()
    if METHOD == "engine" or METHOD == "rl_loop":
        lz = np.asarray(np.load(os.path.join(R.CACHE, f"lz_{mode}.npy"))); pre[mode] = bs[mode]["precompute_s_with_zero_demand_flows"] - bs[mode]["flows_s"]  # recorded policy build (LU+z columns), exact-flow solves excluded
        rng = np.random.default_rng(1)
        if METHOD == "engine":
            for N in NS:
                s = sel[N]; t0 = pc(); ec, nc_, ns, fl = L.sample_routes(net, lz, nodes, o_all[s], d_all[s], rng); per[mode][N] = pc() - t0; steps_[mode][N] = int(ns)
        else:
            NP = 1000; s = sel[10_000][:NP]; t0 = pc(); nc_, ns = sample_rl_loop(net, lz, nodes, o_all[s], d_all[s], rng); tt = pc() - t0
            for N in NS: per[mode][N] = tt / len(s) * len(sel[N]); steps_[mode][N] = int(ns / len(s) * len(sel[N]))
            out["modes"].setdefault(mode, {})["pilot_agents"] = len(s); out["modes"][mode]["pilot_us_per_agent"] = tt / len(s) * 1e6
    elif METHOD == "dijkstra":
        M = minM(net); t0 = pc(); pred = np.empty((len(nodes), net.n), np.int32)
        for k in range(len(nodes)): _, pred[k] = dijkstra(M, directed=True, indices=nodes[k], return_predecessors=True)
        pre[mode] = pc() - t0; pred[pred < 0] = 0
        for N in NS:
            s = sel[N]; t0 = pc(); nc_, ns = sample_sp_tree(pred, nodes, o_all[s], d_all[s], net.n); per[mode][N] = pc() - t0; steps_[mode][N] = int(ns)
    elif METHOD == "detour":
        M = minM(net); t0 = pc(); nxt = np.empty((len(nodes), net.n), np.int32)
        MT = M.T.tocsr()
        for k in range(len(nodes)): _, nxt[k] = dijkstra(MT, directed=True, indices=nodes[k], return_predecessors=True)
        pre[mode] = pc() - t0; nxt[nxt < 0] = 0
        target = e1[mode]["mean_edges"]; lo, hi = 0.0, 0.6; s = sel[10_000][:3000]; tc = pc()
        for it in range(10):
            mid = (lo + hi) / 2; _, ns = sample_detour(nxt, net, nodes, o_all[s], d_all[s], mid, np.random.default_rng(5)); (lo, hi) = (mid, hi) if ns / len(s) < target else (lo, mid)
        eps = (lo + hi) / 2; calib[mode] = dict(eps=eps, target_mean_edges=target, pilot_mean_edges=ns / len(s), calibration_seconds_excluded=pc() - tc)
        rng = np.random.default_rng(2)
        for N in NS:
            s = sel[N]; t0 = pc(); nc_, ns = sample_detour(nxt, net, nodes, o_all[s], d_all[s], eps, rng); per[mode][N] = pc() - t0; steps_[mode][N] = int(ns)
    out["modes"].setdefault(mode, {})["agents"] = {str(N): int(len(sel[N])) for N in NS}
    print(mode, "pre", pre.get(mode), {N: per[mode][N] for N in NS}, flush=True)
    del net
for N in NS:
    r = sum(per[m][N] for m in MODES); s = sum(steps_[m][N] for m in MODES)
    out["N"][str(N)] = dict(sampling_seconds=r, per_agent_us=r / N * 1e6, mean_steps_per_agent=s / N, per_mode_seconds={m: per[m][N] for m in MODES})
out["precompute_seconds_per_mode"] = pre; out["precompute_seconds"] = sum(pre.values()); out["peak_rss_GB"] = rss()
if calib: out["detour_calibration"] = calib
if METHOD == "rl_loop": out["note"] = "per-route time measured on 1000 agents per mode (N=1e4 head) and EXTRAPOLATED linearly to N; precompute is the engine's"
json.dump(out, open(os.path.join(R.HERE, f"e2_{METHOD}.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "modes"}, indent=1))
