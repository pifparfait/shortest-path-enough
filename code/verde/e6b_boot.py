"""e6b_boot.py - nested block bootstrap for E6b (re-run after the parent process was killed under memory pressure)."""
import json, os, pickle, sys
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
import e6b_analyze as A
if __name__ == "__main__":
    A.setup()
    R = json.load(open(os.path.join(A.HERE, "res_e6b_point.json")))
    with Pool(int(os.environ.get("PROCS", "6")), initializer=A._init, initargs=([("pi", 2.0)],)) as pool:
        res = []
        for i, r in enumerate(pool.imap_unordered(A.boot_task, [(5000 + s,) for s in range(A.B)])):
            res.append(r)
            if i % 10 == 0:
                print('boot', i, flush=True); pickle.dump(res, open(os.path.join(A.HERE, 'boot_e6b_partial.pkl'), 'wb'))
    R["bootstrap_PI2"] = A.summarize_boot(res)
    json.dump(R, open(os.path.join(A.HERE, "res_e6b.json"), "w"), indent=1, default=float)
    print(json.dumps(R["bootstrap_PI2"], indent=1))
