"""Bootstrap intervals (by origin station) of the log-likelihood differences between models (grid)."""
import json, numpy as np
import bluebikes_model as bm

def per_origin_ll(C, A, beta, T):
    K = np.exp(-beta * C); np.fill_diagonal(K, 0)
    P = K * A[None, :]; P = P / np.maximum(P.sum(1, keepdims=True), 1e-300)
    return (T * np.log(np.maximum(P, 1e-300))).sum(1), T.sum(1)

def run(train, test, label, thetas=(4.0, 8.0, 16.0, 32.0), B=1000, seed=0):
    tr, te = bm.load_trips(train), bm.load_trips(test)
    st = bm.stations(tr, te); st = st.loc[sorted(set(tr.start_station_id) & set(te.start_station_id))]
    sid = {s: k for k, s in enumerate(st.index)}
    P, sn, net = bm.build_lattice(); nodes = bm.map_stations(st, P, sn); n = len(P)
    ns = len(st); Ttr, Tte = bm.od_counts(tr, sid, ns), bm.od_counts(te, sid, ns)
    betas = np.round(np.geomspace(0.05, 3.0, 22), 4)
    cands = {"Euclídea": {None: bm.dist_euclid(st)}, "Camino más corto": {None: bm.dist_sp(net, nodes, n)},
             "Integral de caminos": {th: bm.rsp_quantities(net, nodes, n, th)[0] for th in thetas}}
    ll = {}
    for name, opts in cands.items():
        best = None
        for th, C in opts.items():
            Cc = np.where(np.isfinite(C), C, 1e3)
            for b in betas:
                A = bm.fit_dest(Cc, Ttr, b); l, _ = bm.loglik_dest(Cc, A, b, Ttr)
                if best is None or l > best[0]: best = (l, th, b, A, Cc)
        _, th, b, A, Cc = best
        ll[name] = per_origin_ll(Cc, A, b, Tte); print(f"  {name}: θ={th} β={b}")
    rng = np.random.default_rng(seed); w = ll["Euclídea"][1]
    res = {}
    for a, c in [("Integral de caminos", "Euclídea"), ("Camino más corto", "Euclídea"), ("Integral de caminos", "Camino más corto")]:
        d = ll[a][0] - ll[c][0]
        est = d.sum() / w.sum()
        boots = []
        for _ in range(B):
            i = rng.integers(0, ns, ns); boots.append(d[i].sum() / w[i].sum())
        lo, hi = np.percentile(boots, [2.5, 97.5])
        res[f"{a} − {c}"] = {"mejora_LL_por_viaje": float(est), "IC95": [float(lo), float(hi)],
                             "mejora_total_nats": float(d.sum())}
        print(f"  {a} − {c}: {est:+.4f} por viaje  IC95 [{lo:+.4f}, {hi:+.4f}]")
    return {label: res}

if __name__ == "__main__":
    out = {}
    for a, b, lab in [("202607", "202608", "Julio 2026 → agosto 2026"), ("202407", "202608", "Julio 2024 → agosto 2026")]:
        print(lab); out.update(run(a, b, lab))
    json.dump(out, open("bootstrap_bluebikes.json", "w"), ensure_ascii=False, indent=2)
