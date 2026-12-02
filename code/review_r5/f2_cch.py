"""F2: Customizable Contraction Hierarchies (pyroutingkit = RoutingKit CCH bindings, run in a separate temp venv) on the same Concepcion networks / costs / agents as E2.
One thread (HAS_OPENMP False), one method, wall clock. Weights = edge length in decimetres (uint32). Per agent: cch.query(origin node, destination node) -> (distance, node path)."""
import json, os, resource, sys, time
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r5_common as R
import pyroutingkit as P
pc = time.perf_counter; NS = [10_000, 100_000, 1_000_000]; MODES = ["walk", "bike", "car"]
d = np.load(os.path.join(R.CACHE, "model.npz")); orig, dest, mode = R.draw_decisions(d["q"], d["Pj"], 1_000_000, 777)
out = {"HAS_OPENMP": bool(P.HAS_OPENMP), "modes": {}}; per = {m: {N: 0.0 for N in NS} for m in MODES}; stepsum = {m: {N: 0 for N in NS} for m in MODES}; pre = {}
for mi, m in enumerate(MODES):
    z = np.load(os.path.join(R.CACHE, f"net_{m}.npz")); r, c, L, nodes = z["r"].astype(np.uint32), z["c"].astype(np.uint32), z["L"], z["nodes"]; n = int(z["n"])
    w = np.maximum(np.round(L * 1e4), 1).astype(np.uint32)       # km -> decimetres
    cch = P.CCH(); t0 = pc(); cch.build_topology(r, c, z["lat"].astype(np.float32), z["lng"].astype(np.float32), n); tb = pc() - t0
    t0 = pc(); cch.customize_weights(w); tc = pc() - t0; pre[m] = tb + tc
    out["modes"][m] = {"build_topology_s": tb, "customize_s": tc, "nodes": n, "edges": int(len(r))}; print(m, out["modes"][m], flush=True)
    for N in NS:
        sel = np.where(mode[:N] == mi)[0]; src = nodes[orig[sel]]; dst = nodes[dest[sel]]; steps = 0
        t0 = pc()
        for a, b in zip(src.tolist(), dst.tolist()):
            dist, path = cch.query(a, b); steps += len(path)
        per[m][N] = pc() - t0; stepsum[m][N] = steps; print(f"  N={N} {m}: {len(sel)} queries {per[m][N]:.1f}s ({per[m][N]/len(sel)*1e6:.0f} us), mean path nodes {steps/len(sel):.1f}", flush=True)
out["precompute_seconds_per_mode"] = pre; out["precompute_seconds"] = sum(pre.values())
out["N"] = {str(N): dict(sampling_seconds=sum(per[m][N] for m in MODES), per_agent_us=sum(per[m][N] for m in MODES) / N * 1e6, mean_path_nodes=sum(stepsum[m][N] for m in MODES) / N, per_mode_seconds={m: per[m][N] for m in MODES}) for N in NS}
out["peak_rss_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
json.dump(out, open(os.path.join(R.HERE, "f2_cch.json"), "w"), indent=1); print(json.dumps({k: v for k, v in out.items() if k != "modes"}, indent=1))
