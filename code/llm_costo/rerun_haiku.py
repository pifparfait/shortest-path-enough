"""rerun_haiku.py <haiku|count> : (haiku) Haiku 4.5 zero-shot on the same 500 Concepcion trips/choice sets/prompt as E9, direct Anthropic API;
(count) token-counting (no generation) of the 200 Sonnet 30-shot prompts. Key read from ../../.env, never printed/written. Run from feynman/gran_concepcion."""
import json, os, re, sys, time, urllib.request, urllib.error, datetime
from concurrent.futures import ThreadPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import llm_vs_feynman as L
mode = sys.argv[1]; CAP = 3.0
key = [l.split("=", 1)[1].strip().strip('"').strip("'") for l in open(os.path.join(HERE, "..", "..", ".env")) if l.startswith("ANTHROPIC_API_KEY=")][0]
def post(path, body):
    req = urllib.request.Request("https://api.anthropic.com/v1/" + path, json.dumps(body).encode(), {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
    for att in range(4):
        try: return json.load(urllib.request.urlopen(req, timeout=180))
        except urllib.error.HTTPError as e:
            msg = e.read().decode()[:300].replace(key, "***")
            if e.code in (429, 500, 529) and att < 3: time.sleep(2 ** (att + 1)); continue
            return {"error": f"HTTP {e.code}: {msg}"}
        except Exception as e:
            if att == 3: return {"error": type(e).__name__}
            time.sleep(2 ** (att + 1))
v, cells, cid, FM, arrivals, MODES = L.load_feynman(); SP = FM["SP"]["Cs"]
if mode == "haiku":
    MODEL = "claude-haiku-4-5"; PR = (1.0, 5.0); trips = L.build_sets(v, cid, arrivals, 500); A = os.path.join(HERE, "archive_haiku_zeroshot"); os.makedirs(A, exist_ok=True)
    cache = os.path.join(A, "responses_raw.jsonl"); done = {}
    if os.path.exists(cache):
        for ln in open(cache): r = json.loads(ln); done[r["i"]] = r
    use_temp = True
    def call(i):
        global use_temp
        prompt = L.make_prompt(trips[i], SP, arrivals, None); body = {"model": MODEL, "max_tokens": 6000, "messages": [{"role": "user", "content": prompt}]}
        if use_temp: body["temperature"] = 0
        t0 = time.time(); r = post("messages", body)
        if "error" in r and "temperature" in r["error"] and use_temp: use_temp = False; body.pop("temperature"); t0 = time.time(); r = post("messages", body)
        base = dict(i=i, prompt=prompt, model=MODEL, date=datetime.datetime.now().isoformat(timespec="seconds"), temperature_sent=("temperature" in body), sec=time.time() - t0)
        if "error" in r: return {**base, "error": r["error"]}
        return {**base, "model_returned": r.get("model"), "text": "".join(b.get("text", "") for b in r["content"] if b.get("type") == "text"), "tin": r["usage"]["input_tokens"], "tout": r["usage"]["output_tokens"], "stop": r.get("stop_reason")}
    cost = lambda r: ((r.get("tin") or 0) * PR[0] + (r.get("tout") or 0) * PR[1]) / 1e6; spent = sum(cost(r) for r in done.values())
    todo = [i for i in range(len(trips)) if i not in done]; fh = open(cache, "a"); print(len(done), "cached,", len(todo), "to call", flush=True)
    def rec(r):
        global spent
        fh.write(json.dumps(r) + "\n"); fh.flush(); done[r["i"]] = r; spent += cost(r)
    for i in todo[:5]:
        r = call(i); rec(r)
        if "error" in r: print("API error:", r["error"]); sys.exit(3)
    per = np.mean([cost(done[i]) for i in list(done)[:5]]); print(f"per call ${per:.5f}, projected ${per*500:.2f} (cap {CAP}); temperature sent: {use_temp}", flush=True)
    if per * 500 > CAP: print("projection exceeds cap: stop"); sys.exit(4)
    with ThreadPoolExecutor(6) as ex:
        for r in ex.map(call, [i for i in todo if i not in done]):
            rec(r)
            if spent > CAP: print("cap reached"); ex.shutdown(cancel_futures=True); break
    print(f"calls {len(done)}, errors {sum('error' in r for r in done.values())}, spent ${spent:.3f}")
else:
    shots = L.build_sets(v, cid, arrivals, 30, seed=123, fit=True); trips = L.build_sets(v, cid, arrivals, 200); out = []
    def cnt(i): return i, post("messages/count_tokens", {"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": L.make_prompt(trips[i], SP, arrivals, shots)}]})
    with ThreadPoolExecutor(4) as ex: out = list(ex.map(cnt, range(200)))
    err = [r for i, r in out if "error" in r]; tok = [r["input_tokens"] for i, r in out if "input_tokens" in r]
    print(len(tok), "counted;", len(err), "errors", err[:1]); json.dump({"model": "claude-sonnet-5-5", "tokens": tok, "date": datetime.datetime.now().isoformat(timespec="seconds")}, open(os.path.join(HERE, "archive_sonnet", "token_counts_fs30_n200.json"), "w"))
    if tok: print("mean", np.mean(tok), "min", min(tok), "max", max(tok))
