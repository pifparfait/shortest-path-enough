"""Extend the Concepcion Sonnet-5.5 30-shot run from 200 to 300 trips (same trips, shots, prompt, model, temperature 0) via the Anthropic Batch API (the original 200 came from Parley).
   Responses go to a SEPARATE cache (cache_claude-sonnet-5-5_fs30_ext_anthropic.jsonl): python conc_batch_extend.py submit|collect   (run from anywhere; key from ../../.env, never printed)"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(os.path.join(HERE, "..", "gran_concepcion")); sys.path.insert(0, HERE)
import llm_vs_feynman as L
mode = sys.argv[1]; N = 300; MODEL = "claude-sonnet-5-5"; OUT = L.OUT
cache = os.path.join(OUT, "cache_claude-sonnet-5-5_fs30_ext_anthropic.jsonl"); stf = os.path.join(OUT, "conc_batch_state.json")
key = None
for ln in open(os.path.join(HERE, "..", "..", ".env")):
    if ln.startswith("ANTHROPIC_API_KEY="): key = ln.split("=", 1)[1].strip().strip('"').strip("'")
import anthropic
client = anthropic.Anthropic(api_key=key, max_retries=3, timeout=180)
if mode == "submit":
    v, cells, cid, FM, arrivals, MODES = L.load_feynman(); trips = L.build_sets(v, cid, arrivals, N); SP = FM["SP"]["Cs"]; shots = L.build_sets(v, cid, arrivals, 30, seed=123, fit=True)
    have = {json.loads(l)["i"] for l in open(os.path.join(OUT, "cache_claude-sonnet-5-5_fs30.jsonl"))}; todo = [i for i in range(N) if i not in have]; print(len(have), "stored,", len(todo), "to submit", flush=True)
    reqs = [{"custom_id": f"trip{i}", "params": {"model": MODEL, "max_tokens": 6000, "messages": [{"role": "user", "content": L.make_prompt(trips[i], SP, arrivals, shots)}]}} for i in todo]
    b = client.messages.batches.create(requests=reqs); json.dump({"id": b.id, "todo": todo}, open(stf, "w")); print("batch", b.id, b.processing_status)
else:
    st = json.load(open(stf)); b = client.messages.batches.retrieve(st["id"]); print(b.processing_status, b.request_counts, flush=True)
    if b.processing_status != "ended": sys.exit(0)
    fh = open(cache, "w"); ok = 0
    for res in client.messages.batches.results(st["id"]):
        i = int(res.custom_id[4:])
        if res.result.type == "succeeded":
            m = res.result.message; txt = "".join(x.text for x in m.content if getattr(x, "type", "") == "text")
            fh.write(json.dumps(dict(i=i, text=txt, tin=m.usage.input_tokens, tout=m.usage.output_tokens, stop=m.stop_reason, sec=None, via="anthropic_batch")) + "\n"); ok += 1
        else: print("failed", i, res.result.type)
    fh.close(); print("added", ok)
