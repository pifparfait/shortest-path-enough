import os, sys, time, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "codigo", "bluebikes"))
from osm_network import load_osm
from geo import km
import green
t0 = time.time()
G = load_osm(os.path.join(HERE, "..", "codigo", "bluebikes", "data", "osm.osm.gz"))
T, U, info = green.read_osm_green(os.path.join(HERE, "..", "codigo", "bluebikes", "data", "osm.osm.gz"), km)
g, gt, gp = green.edge_green(G.xy, G.r, G.c, T, U)
np.savez(os.path.join(HERE, "data_boston_green.npz"), g=g, gt=gt, gp=gp)
w = G.L
desc = {**info, "nodes": G.n, "edges": len(G.r), "km_share_g>0.5": float((w * (g > .5)).sum() / w.sum()),
        "mean_g_km_weighted": float((w * g).sum() / w.sum()), "mean_g_by_kind": {k: float((w[G.kind == k] * g[G.kind == k]).sum() / w[G.kind == k].sum()) for k in np.unique(G.kind)},
        "corr_tree_poly": float(np.corrcoef(gt, gp)[0, 1]), "s": round(time.time() - t0)}
print(json.dumps(desc, indent=1)); json.dump(desc, open(os.path.join(HERE, "layer_boston.json"), "w"), indent=1)
