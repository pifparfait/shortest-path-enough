"""Random option-order permutations, Sonnet 5.5 30-shot (batch API): 3 random permutations of the ten candidate destinations per trip, 300 trips per city; same shots/prompt/model; mode order fixed.
   python perm_batch.py submit|collect conc|tc     (key from ../../.env, never printed). Permutations are stored in the state file (seeded)."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); mode, city = sys.argv[1], sys.argv[2]; N = 300; KP = 3
if city == "conc": os.chdir(os.path.join(HERE, "..", "gran_concepcion"))
sys.path.insert(0, HERE)
import llm_vs_feynman as LC
import llm_vs_feynman_tc as TC
L = LC if city == "conc" else TC
OUT = L.OUT; cache = os.path.join(OUT, f"cache_{city}_perm3.jsonl"); stf = os.path.join(OUT, f"{city}_perm3_state.json")
key = None
for ln in open(os.path.join(HERE, "..", "..", ".env")):
    if ln.startswith("ANTHROPIC_API_KEY="): key = ln.split("=", 1)[1].strip().strip('"').strip("'")
import anthropic
client = anthropic.Anthropic(api_key=key, max_retries=3, timeout=300)
if mode == "submit":
    rng = np.random.default_rng(777); perms = {(i, k): rng.permutation(10).tolist() for i in range(N) for k in range(KP)}
    if city == "conc":
        v, cells, cid, FM, arrivals, MODES = LC.load_feynman(); trips = LC.build_sets(v, cid, arrivals, N); SP = FM["SP"]["Cs"]; shots = LC.build_sets(v, cid, arrivals, 30, seed=123, fit=True)
    else:
        v, nc, FM, arrivals, SP = TC.load_feynman(); trips = TC.build_sets(v, arrivals, N); shots = TC.build_sets(v, arrivals, 30, seed=123, fit=True)
    reqs = []
    for (i, k), p in perms.items():
        t = trips[i]; t2 = dict(t, dests=[t["dests"][j] for j in p], true_d=p.index(t["true_d"]))     # new position q shows original destination p[q]
        reqs.append({"custom_id": f"t{i}_p{k}", "params": {"model": "claude-sonnet-5-5", "max_tokens": 6000 if city == "conc" else 4000, "messages": [{"role": "user", "content": L.make_prompt(t2, SP, arrivals, shots)}]}})
    b = client.messages.batches.create(requests=reqs); json.dump({"id": b.id, "perms": {f"{i}_{k}": p for (i, k), p in perms.items()}}, open(stf, "w")); print("batch", b.id, len(reqs), b.processing_status)
else:
    st = json.load(open(stf)); b = client.messages.batches.retrieve(st["id"]); print(b.processing_status, b.request_counts, flush=True)
    if b.processing_status != "ended": sys.exit(0)
    fh = open(cache, "w"); ok = 0
    for res in client.messages.batches.results(st["id"]):
        i, k = map(int, res.custom_id[1:].split("_p"))
        if res.result.type == "succeeded":
            m = res.result.message; txt = "".join(x.text for x in m.content if getattr(x, "type", "") == "text")
            fh.write(json.dumps(dict(i=i, k=k, text=txt, tin=m.usage.input_tokens, tout=m.usage.output_tokens, stop=m.stop_reason)) + "\n"); ok += 1
        else: print("failed", i, k, res.result.type)
    fh.close(); print("added", ok)
