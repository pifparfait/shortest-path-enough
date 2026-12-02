"""Recomputes the walking path-integral impedance matrix at theta = 256 (a_pie_pi_256.0.npy) with the same code as E2 stage 1 (run_eod_e2.task1, kind 'pi'):
C = -log_zh_stable(G.r, G.c, G.L, G.n, nodes, theta) / theta on the Greater Concepcion walking network (OSM shapefile, 1,682 H3 r9 cells), saved as float32.
pyogrio is not installed in .venv_hABM, so the shapefile is read with the pure-python reader of review_r5/r5_common.py (same bbox filter).
   python paper_figs/recompute_pi256.py <output_dir>      (the .npy is NOT committed)"""
import os, sys, time
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); FEY = os.path.join(H, ".."); OUTD = sys.argv[1]; os.makedirs(OUTD, exist_ok=True)
sys.path[:0] = [os.path.join(FEY, "gran_concepcion"), os.path.join(FEY, "codigo", "bluebikes"), os.path.join(FEY, "review_r5")]
os.environ.setdefault("E2_TMP", "/tmp/e2_pi256_tmp")
import r5_common as R
import run_eod_e2 as M
from rsp_stable import log_zh_stable
M.E.leer_vias = lambda shp, bbox: R._read_shp(shp, bbox)
v, cells, _ = M.prep(); t0 = time.time(); G, nodes = M.build_graph("a pie", cells, R.SHP); print("graph", G.n, "nodes", len(G.r), "edges", f"{time.time()-t0:.0f}s", flush=True)
t0 = time.time(); C = -log_zh_stable(G.r, G.c, G.L, G.n, nodes, 256.0) / 256.0; print("log_zh_stable", f"{time.time()-t0:.0f}s", C.shape, "finite", float(np.isfinite(C).mean()), flush=True)
np.save(os.path.join(OUTD, "a_pie_pi_256.0.npy"), C.astype(np.float32)); print("saved")
