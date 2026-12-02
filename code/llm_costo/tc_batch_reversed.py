"""Option-order test, Twin Cities, Sonnet 5.5 30-shot: the SAME 300 trips with the ten candidate destinations listed in REVERSE order (D1 <-> D10, ...), same shots/prompt/model, via the Anthropic Batch API.
   python tc_batch_reversed.py submit | collect       (key from ../../.env, never printed)"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import llm_vs_feynman_tc as T
mode = sys.argv[1]; N = 300; OUT = T.OUT; cache = os.path.join(OUT, "cache_tc_claude-sonnet-5-5_fs30_reversed.jsonl"); stf = os.path.join(OUT, "tc_reversed_state.json")
import anthropic
client = anthropic.Anthropic(api_key=T.read_key(), max_retries=3, timeout=180)
def reverse(t): return dict(t, dests=t["dests"][::-1], true_d=len(t["dests"]) - 1 - t["true_d"])
if mode == "submit":
    v, nc, FM, arrivals, SP = T.load_feynman(); trips = T.build_sets(v, arrivals, N); shots = T.build_sets(v, arrivals, 30, seed=123, fit=True)
    reqs = [{"custom_id": f"trip{i}", "params": {"model": T.MODEL, "max_tokens": 4000, "messages": [{"role": "user", "content": T.make_prompt(reverse(trips[i]), SP, arrivals, shots)}]}} for i in range(N)]
    b = client.messages.batches.create(requests=reqs); json.dump({"id": b.id}, open(stf, "w")); print("batch", b.id, b.processing_status)
else:
    st = json.load(open(stf)); b = client.messages.batches.retrieve(st["id"]); print(b.processing_status, b.request_counts, flush=True)
    if b.processing_status != "ended": sys.exit(0)
    fh = open(cache, "w"); ok = 0
    for res in client.messages.batches.results(st["id"]):
        i = int(res.custom_id[4:])
        if res.result.type == "succeeded":
            m = res.result.message; txt = "".join(x.text for x in m.content if getattr(x, "type", "") == "text")
            fh.write(json.dumps(dict(i=i, text=txt, tin=m.usage.input_tokens, tout=m.usage.output_tokens, stop=m.stop_reason, via="batch_reversed")) + "\n"); ok += 1
        else: print("failed", i, res.result.type)
    fh.close(); print("added", ok)
