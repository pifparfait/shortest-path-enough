"""Other Claude models on the same 30-option task (same trips, 30 shots, prompt and original option order as the Sonnet runs), 300 trips per city.
   python models_batch.py pilot|submit|collect <conc|tc> <model> [n_pilot]       (key from ../../.env, never printed)
   No temperature is sent (rejected by these models); no thinking parameter (adaptive/always-on models); output_config.effort is left at the model default; no server-side fallbacks (a refusal is recorded as an unparsed answer)."""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); mode, city, model = sys.argv[1], sys.argv[2], sys.argv[3]; N = 300
if city == "conc": os.chdir(os.path.join(HERE, "..", "gran_concepcion"))
sys.path.insert(0, HERE)
import llm_vs_feynman as LC
import llm_vs_feynman_tc as TC
L = LC if city == "conc" else TC; OUT = L.OUT
cache = os.path.join(OUT, f"cache_{city}_{model}_fs30.jsonl"); stf = os.path.join(OUT, f"{city}_{model}_state.json")
key = None
for ln in open(os.path.join(HERE, "..", "..", ".env")):
    if ln.startswith("ANTHROPIC_API_KEY="): key = ln.split("=", 1)[1].strip().strip('"').strip("'")
import anthropic
client = anthropic.Anthropic(api_key=key, max_retries=3, timeout=900)
MAXTOK = 16000
def prompts(ids):
    if city == "conc":
        v, cells, cid, FM, arrivals, MODES = LC.load_feynman(); trips = LC.build_sets(v, cid, arrivals, N); SP = FM["SP"]["Cs"]; shots = LC.build_sets(v, cid, arrivals, 30, seed=123, fit=True)
    else:
        v, nc, FM, arrivals, SP = TC.load_feynman(); trips = TC.build_sets(v, arrivals, N); shots = TC.build_sets(v, arrivals, 30, seed=123, fit=True)
    return {i: L.make_prompt(trips[i], SP, arrivals, shots) for i in ids}
def rec(i, m):
    txt = "".join(x.text for x in m.content if getattr(x, "type", "") == "text")
    return dict(i=i, text=txt, tin=m.usage.input_tokens, tout=m.usage.output_tokens, stop=m.stop_reason, cache_read=getattr(m.usage, "cache_read_input_tokens", None))
if mode == "pilot":
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 10; P = prompts(range(n)); rows = []
    for i, p in P.items():
        t0 = time.time(); m = client.messages.create(model=model, max_tokens=MAXTOK, messages=[{"role": "user", "content": p}]); r = rec(i, m); r["sec"] = time.time() - t0; rows.append(r)
    import numpy as np
    print(model, "pilot", n, "tin", np.mean([r["tin"] for r in rows]), "tout", np.mean([r["tout"] for r in rows]), "stops", {s: sum(r["stop"] == s for r in rows) for s in set(r["stop"] for r in rows)}, "sec", round(np.mean([r["sec"] for r in rows]), 1))
    print("sample answer start:", rows[0]["text"][:150].replace("\n", " "))
elif mode == "submit":
    P = prompts(range(N)); reqs = [{"custom_id": f"trip{i}", "params": {"model": model, "max_tokens": MAXTOK, "messages": [{"role": "user", "content": p}]}} for i, p in P.items()]
    b = client.messages.batches.create(requests=reqs); json.dump({"id": b.id}, open(stf, "w")); print("batch", b.id, len(reqs))
else:
    st = json.load(open(stf)); b = client.messages.batches.retrieve(st["id"]); print(b.processing_status, b.request_counts, flush=True)
    if b.processing_status != "ended": sys.exit(0)
    fh = open(cache, "w"); ok = 0
    for res in client.messages.batches.results(st["id"]):
        i = int(res.custom_id[4:])
        if res.result.type == "succeeded": fh.write(json.dumps(rec(i, res.result.message)) + "\n"); ok += 1
        else: print("failed", i, res.result.type, str(getattr(res.result, "error", ""))[:150])
    fh.close(); print("added", ok)
