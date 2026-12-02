"""Summarise the (possibly partial) E6b bootstrap. Stopping rule fixed in Amendment 2: summarise what has finished, require >= 200 resamples."""
import json, os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e6b_analyze as A
res = pickle.load(open(os.path.join(A.HERE, "boot_e6b_partial.pkl"), "rb"))
R = json.load(open(os.path.join(A.HERE, "res_e6b_point.json")))
R["bootstrap_PI2"] = A.summarize_boot(res)
json.dump(R, open(os.path.join(A.HERE, "res_e6b.json"), "w"), indent=1, default=float); print(json.dumps(R["bootstrap_PI2"], indent=1))
