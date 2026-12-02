"""no-distance reference (beta = 0) test LL per trip for each case, from the pickled contexts of the sweeps."""
import glob, os, pickle, sys, json
import numpy as np
G_ = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(G_, "..", "gran_concepcion")); sys.path.insert(0, os.path.join(G_, "..", "codigo", "bluebikes"))
import run_eod as E
def ll(Ttr, Tte):
    n = len(Ttr); C = np.zeros((n, n)); A = E.fit_dest(C, Ttr, 0.0); P = E.probs(C, A, 0.0); return float(E.ll_per_origin(P, Tte).sum() / Tte.sum())
out = {}
for f in sorted(glob.glob("/var/folders/*/*/T/tmp*.pkl"), key=os.path.getmtime)[::-1]:
    try: c = pickle.load(open(f, "rb"))
    except Exception: continue
    if "Ttr" in c:
        k = {1318: "eod_a_pie", 432: "eod_auto", 227: "eod_bici"}.get(len(c["nodes"]))
        if k and k not in out: out[k] = ll(c["Ttr"], c["Tte"])
    elif 0 in c and 1 in c and "Ttr" in c[0]:
        for i in (0, 1): out.setdefault(f"bluebikes_{i}", ll(c[i]["Ttr"], c[i]["Tte"]))
print(out); json.dump(out, open(os.path.join(G_, "nodist.json"), "w"))
