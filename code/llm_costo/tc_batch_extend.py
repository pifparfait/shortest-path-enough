"""Extend the Twin Cities Sonnet-5.5 30-shot run (same prompts, model, parameters as llm_vs_feynman_tc.py) through the Anthropic *Batch* API (50% price; the Max promotional credits apply to batches).
   python tc_batch_extend.py submit --n 300 | collect      Key is read from ../../.env (never printed)."""
import json, os, sys, time
import numpy as np
sys.argv_ = sys.argv; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import llm_vs_feynman_tc as T
mode = sys.argv[1]; n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 300
OUT = T.OUT; cache = os.path.join(OUT, f"cache_tc_{T.MODEL}_fs30.jsonl"); stf = os.path.join(OUT, "tc_batch_state.json")
import anthropic
key = T.read_key(); client = anthropic.Anthropic(api_key=key, max_retries=3, timeout=180)
done = {}
for ln in open(cache):
    r = json.loads(ln)
    if "error" not in r: done[r["i"]] = r
if mode == "submit":
    v, nc, FM, arrivals, SP = T.load_feynman(); trips = T.build_sets(v, arrivals, n); shots = T.build_sets(v, arrivals, 30, seed=123, fit=True)
    todo = [i for i in range(n) if i not in done]; print(len(done), "cached,", len(todo), "to submit", flush=True)
    reqs = [{"custom_id": f"trip{i}", "params": {"model": T.MODEL, "max_tokens": 4000, "messages": [{"role": "user", "content": T.make_prompt(trips[i], SP, arrivals, shots)}]}} for i in todo]
    b = client.messages.batches.create(requests=reqs); json.dump({"id": b.id, "n": n, "todo": todo, "submitted": time.time()}, open(stf, "w")); print("batch", b.id, b.processing_status, flush=True)
else:
    st = json.load(open(stf)); b = client.messages.batches.retrieve(st["id"]); print(b.processing_status, b.request_counts, flush=True)
    if b.processing_status != "ended": sys.exit(0)
    fh = open(cache, "a"); ok = err = 0
    for res in client.messages.batches.results(st["id"]):
        i = int(res.custom_id[4:])
        if res.result.type == "succeeded":
            m = res.result.message; txt = "".join(x.text for x in m.content if getattr(x, "type", "") == "text")
            fh.write(json.dumps(dict(i=i, text=txt, tin=m.usage.input_tokens, tout=m.usage.output_tokens, stop=m.stop_reason, sec=None, via="batch")) + "\n"); ok += 1
        else: err += 1; print("failed", i, res.result.type)
    fh.close(); print("added", ok, "errors", err)
