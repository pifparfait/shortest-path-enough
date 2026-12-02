"""E1: cycle / detour statistics of routes sampled from the exact path-integral policy (Concepcion, final fitted theta per mode).
Routes were not stored by E9 (only aggregated flows), so 20,000 routes per mode are re-sampled with the same policy and the same
origin/destination/mode model. Per route: revisited node, cost ratio, edge ratio, immediate backtrack u->v->u."""
import json, os, sys, time
import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r5_common as R

NR = int(os.environ.get("NR", 20000)); SEED = 20251125
def sample_paths(net, lz, nodes, o_cell, d_cell, rng, maxsteps=20000):
    """same policy as e9_lib.sample_routes but records node sequence and edge ids per agent"""
    n_ag = len(o_cell); pos = nodes[o_cell].copy(); dc = d_cell.copy(); dn = nodes[dc]; alive = np.arange(n_ag)
    P = [(alive.copy(), pos.copy())]; E = []; fail = np.zeros(n_ag, bool)
    for t in range(maxsteps):
        if len(pos) == 0: break
        eid = net.EID[pos]; valid = eid >= 0; e0 = np.where(valid, eid, 0)
        nb = net.c[e0]; w = np.where(valid, net.W[e0], 0.0); lu_ = lz[pos, dc].astype(np.float64)
        p = w * np.exp(lz[nb, dc[:, None]].astype(np.float64) - lu_[:, None]); cs = np.cumsum(p, axis=1); tot = cs[:, -1]; good = tot > 0
        u = rng.random(len(pos)) * tot; k = np.minimum((cs < u[:, None]).sum(1), net.dmax - 1)
        k = np.where(valid[np.arange(len(pos)), k], k, valid.sum(1) - 1)
        ee = e0[np.arange(len(pos)), k]; newpos = nb[np.arange(len(pos)), k]
        fail[alive[~good]] = True
        E.append((alive[good], ee[good])); keep = good & (newpos != dn)
        # record arrival (incl. destination) for agents that moved
        P.append((alive[good], newpos[good]))
        pos, dc, dn, alive = newpos[keep], dc[keep], dn[keep], alive[keep]
    fail[alive] = True
    return P, E, fail

def assemble(P, E, n_ag):
    """returns list-of-arrays node sequences and edge sequences per agent (ordered by step)"""
    ids = np.concatenate([a for a, _ in P]); nd = np.concatenate([b for _, b in P]); st = np.concatenate([np.full(len(a), t) for t, (a, _) in enumerate(P)])
    o = np.lexsort((st, ids)); ids, nd = ids[o], nd[o]; cut = np.searchsorted(ids, np.arange(n_ag + 1))
    ids2 = np.concatenate([a for a, _ in E]); ed = np.concatenate([b for _, b in E]); st2 = np.concatenate([np.full(len(a), t) for t, (a, _) in enumerate(E)])
    o2 = np.lexsort((st2, ids2)); ids2, ed = ids2[o2], ed[o2]; cut2 = np.searchsorted(ids2, np.arange(n_ag + 1))
    return nd, cut, ed, cut2

def run_mode(mode, mi, orig_all, dest_all, mode_all, log):
    net, nodes = R.load_net(mode); lz = np.load(os.path.join(R.CACHE, f"lz_{mode}.npy"), mmap_mode="r"); lz = np.asarray(lz)
    rng = np.random.default_rng(SEED + mi); sel = np.where(mode_all == mi)[0][:NR]
    o, d = orig_all[sel], dest_all[sel]; n_ag = len(sel)
    t0 = time.time(); P, E, fail = sample_paths(net, lz, nodes, o, d, rng); ts = time.time() - t0
    nd, cut, ed, cut2 = assemble(P, E, n_ag)
    # shortest path (min L over parallel edges), directed, same L as policy
    key = net.r.astype(np.int64) * net.n + net.c; oo = np.argsort(key, kind="stable"); ks = key[oo]; first = np.r_[True, ks[1:] != ks[:-1]]; idx = np.where(first)[0]
    Lmin = np.minimum.reduceat(net.L[oo], idx); M = sp.csr_matrix((Lmin, (net.r[oo][idx], net.c[oo][idx])), shape=(net.n, net.n))
    sp_cost = np.zeros(n_ag); sp_edges = np.zeros(n_ag, int)
    for u in np.unique(o):
        ag = np.where(o == u)[0]; dist, pred = dijkstra(M, directed=True, indices=nodes[u], return_predecessors=True)
        tgt = nodes[d[ag]]; sp_cost[ag] = dist[tgt]; cur = tgt.copy(); cnt = np.zeros(len(ag), int); act = cur != nodes[u]
        while act.any():
            cur[act] = pred[cur[act]]; cnt[act] += 1; act = (cur != nodes[u]) & (cur >= 0)
        sp_edges[ag] = cnt
    # route stats
    cost = np.zeros(n_ag); nedge = np.diff(cut2); revis = np.zeros(n_ag, bool); back = np.zeros(n_ag, bool); nback = np.zeros(n_ag, int); nrep = np.zeros(n_ag, int)
    for i in range(n_ag):
        seq = nd[cut[i]:cut[i + 1]]; ee = ed[cut2[i]:cut2[i + 1]]; cost[i] = net.L[ee].sum()
        u_, c_ = np.unique(seq, return_counts=True); revis[i] = (c_ > 1).any(); nrep[i] = (c_ - 1).sum()
        if len(seq) >= 3: b = seq[2:] == seq[:-2]; back[i] = b.any(); nback[i] = b.sum()
    ok = ~fail & (sp_cost > 0) & np.isfinite(sp_cost)
    cr = cost[ok] / sp_cost[ok]; er = nedge[ok] / np.maximum(sp_edges[ok], 1)
    q = lambda x, p: float(np.percentile(x, p))
    # first-arrival at destination: destination absorbing, so the destination node itself is never "revisited"; origin may be
    out = dict(routes=int(ok.sum()), failed=int(fail.sum()), sample_seconds=ts, theta=float(net.theta),
               share_routes_with_revisited_node=float(revis[ok].mean()), share_with_immediate_backtrack=float(back[ok].mean()),
               mean_repeated_node_visits_per_route=float(nrep[ok].mean()), mean_backtracks_per_route=float(nback[ok].mean()),
               cost_ratio=dict(mean=float(cr.mean()), median=q(cr, 50), p95=q(cr, 95), p99=q(cr, 99), max=float(cr.max()), share_eq_1_within_1e9=float((cr < 1 + 1e-9).mean())),
               edge_ratio=dict(mean=float(er.mean()), median=q(er, 50), p95=q(er, 95), p99=q(er, 99), max=float(er.max())),
               mean_edges=float(nedge[ok].mean()), mean_sp_edges=float(sp_edges[ok].mean()), mean_cost_km=float(cost[ok].mean()), mean_sp_cost_km=float(sp_cost[ok].mean()),
               zero_length_sp_excluded=int((~ok & ~fail).sum()))
    log(mode, json.dumps(out)); return out

if __name__ == "__main__":
    t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
    d = np.load(os.path.join(R.CACHE, "model.npz")); orig, dest, mode = R.draw_decisions(d["q"], d["Pj"], 1_000_000, 777)
    res = {m: run_mode(m, mi, orig, dest, mode, log) for mi, m in enumerate(["walk", "bike", "car"]) if m in os.environ.get("MODES", "walk,bike,car").split(",")}
    json.dump(res, open(os.path.join(R.HERE, "e1_cycles.json"), "w"), indent=1)
