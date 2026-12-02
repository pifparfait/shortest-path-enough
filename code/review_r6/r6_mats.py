"""R6 helper: recomputes the cleaned-refit WALKING impedance matrices that were stored in deleted temp folders (same functions as barrido/refit_clean.py task_multi).
   python r6_mats.py <conc|tc|seattle> <outdir>
Needed (cleaned, strict rule; chosen on the fit half in barrido/res_refit_clean_*.json): Conc SPpen sp_logdeg 0.003906, PI 256 (PI 256 recomputed earlier); TC SPpen sp_step 1.0, PI 2.0; Seattle SPpen sp_step 0.16 (stored), PI 1.0.
pyogrio is not installed: shapefiles are read with the pure-python reader of review_r5/r5_common.py (same envelope-intersects-bbox filter)."""
import os, sys, time
import numpy as np
city, OUTD = sys.argv[1], sys.argv[2]; os.makedirs(OUTD, exist_ok=True)
H = os.path.dirname(os.path.abspath(__file__)); F = os.path.join(H, "..")
gc, tcd, se, bb = [os.path.join(F, x) for x in ("gran_concepcion", "twin_cities", "seattle", "codigo/bluebikes")]
sys.path[:0] = {"conc": [gc, bb], "tc": [tcd, gc, bb], "seattle": [se, tcd, gc, bb]}[city] + [os.path.join(F, "review_r5")]
os.environ.setdefault("E2_TMP", f"/tmp/r6_{city}")
import r5_common as R
if city == "conc":
    import run_eod as E, run_eod_e2 as M
    from rsp_stable import log_zh_stable as lz
    from run_osm import dist_sp as dsp
    E.leer_vias = lambda shp, bbox: R._read_shp(shp, bbox)
    v, cells, _ = M.prep(); G, nodes = M.build_graph("a pie", cells, R.SHP); jobs = [("sp_logdeg", 0.003906), ("pi", 256.0)]
else:
    import run_eod_e2b as B, red_tc as RT
    from e2b_lib import log_zh_chunked as lz, dist_sp_chunked as dsp
    RT.leer_vias = lambda shp, bbox: R._read_shp(shp, bbox)
    if city == "tc":
        v, cells, zones = B.prep(); SHP = os.path.join(tcd, "data", "osm", "gis_osm_roads_free_1.shp"); jobs = [("sp_step", 1.0), ("pi", 2.0)]
    else:
        import run_eod_e2c as C; v, cells, zones = C.prep(); SHP = os.path.join(tcd, "data", "osm_wa", "gis_osm_roads_free_1.shp"); jobs = [("sp_step", 0.16), ("pi", 1.0)]
    t0 = time.time(); G, nodes = B.build_graph("a pie", cells, zones, SHP)[:2]; print("graph", G.n, f"{time.time()-t0:.0f}s", flush=True)
for kind, p in jobs:
    t0 = time.time()
    if kind == "pi": Cm = -lz(G.r, G.c, G.L, G.n, nodes, p) / p
    elif kind == "sp_logdeg": deg = np.bincount(G.r, minlength=G.n); Cm = dsp((G.r, G.c, G.L + p * np.log(deg[G.r])), nodes, G.n)
    else: Cm = dsp((G.r, G.c, G.L + p), nodes, G.n)
    np.save(os.path.join(OUTD, f"w_{kind}_{p}.npy"), Cm.astype(np.float32)); print(city, kind, p, Cm.shape, f"{time.time()-t0:.0f}s", flush=True)
