"""audit_speed_tc_seattle.py tc|seattle : implied speed of walking trips = walking-graph SP km (stored plain-SP matrix) / reported minutes.
Rule as in audit_gt5km.py: implausible = >7 or <1 km/h; trips with missing/zero duration counted separately. Split = E2B/E2C fit/test (household halves)."""
import json, os, sys, tempfile
import numpy as np, pandas as pd
city = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__)); F = os.path.join(HERE, ".."); ROOT = os.path.join(F, "..")
os.environ["E2_TMP"] = tempfile.mkdtemp(prefix="spd_")
if city == "tc":
    sys.path[:0] = [os.path.join(F, "twin_cities"), os.path.join(F, "gran_concepcion"), os.path.join(F, "codigo", "bluebikes")]
    import run_eod_e2b as B; v, cells, zones = B.prep(); sp = np.load(os.path.join(F, "twin_cities", "data", "e2b_a_pie_sp_None.npy")).astype(float)
    t = pd.read_csv(os.path.join(ROOT, "data/confirmatory/tbi_2023/5_trip.csv"), low_memory=False, encoding="utf-8-sig", usecols=["trip_id", "duration_minutes", "duration_minutes_reported"])
    t = t.drop_duplicates("trip_id"); dur = t.set_index("trip_id")["duration_minutes"]; v["minutos"] = v.trip_id.map(dur)
else:
    sys.path[:0] = [os.path.join(F, "seattle"), os.path.join(F, "twin_cities"), os.path.join(F, "gran_concepcion"), os.path.join(F, "codigo", "bluebikes")]
    import run_eod_e2c as C; v, cells, zones = C.prep(); sp = np.load(os.path.join(F, "seattle", "data", "e2b_a_pie_sp_None.npy")).astype(float)
    t = pd.read_csv(os.path.join(ROOT, "data/confirmatory/psrc_2017_2023/trips.csv"), low_memory=False, usecols=["trip_id", "travel_time", "depart_time_timestamp", "arrival_time_timestamp"]).drop_duplicates("trip_id")
    # travel_time is empty for survey years 2017/2021/2023: fill from departure/arrival timestamps
    t["ts_min"] = (pd.to_datetime(t.arrival_time_timestamp, errors="coerce") - pd.to_datetime(t.depart_time_timestamp, errors="coerce")).dt.total_seconds() / 60
    t["dur"] = t.travel_time.where(t.travel_time > 0, t.ts_min)
    v["minutos"] = v.trip_id.map(t.set_index("trip_id")["dur"]); v["dur_source_timestamps"] = v.trip_id.map(t.set_index("trip_id")["travel_time"]).isna()
cid = {c: k for k, c in enumerate(cells)}; w = v[(v.modo == "a pie") & (v.oc != v.dc)].copy()
w["km_sp"] = sp[w.oc.map(cid).values, w.dc.map(cid).values]; w["km_rep"] = w.distance_miles * 1.609344
ok_dur = w.minutos > 0; w["v_sp"] = np.where(ok_dur, w.km_sp / (w.minutos / 60), np.nan); w["v_rep"] = np.where(ok_dur, w.km_rep / (w.minutos / 60), np.nan)
w["bad"] = (w.v_sp > 7) | (w.v_sp < 1); w["fast"] = w.v_sp > 7; w["slow"] = w.v_sp < 1; w["nodur"] = ~ok_dur; w["disconnected"] = ~np.isfinite(w.km_sp) | (w.km_sp >= 999)
w["band"] = pd.cut(w.km_sp, [0, 1, 2, 3, 5, np.inf], labels=["0-1", "1-2", "2-3", "3-5", ">5"], right=False)
def row(d): return {"n": int(len(d)), "n_no_duration": int(d.nodur.sum()), "n_fast_gt7": int(d.fast.sum()), "n_slow_lt1": int(d.slow.sum()), "n_implausible": int(d.bad.sum()), "share_implausible": float(d.bad.sum() / max(len(d), 1)),
                    "share_fast": float(d.fast.sum() / max(len(d), 1)), "median_speed_kmh": float(d.v_sp.median()), "median_km_sp": float(d.km_sp.median())}
out = {"city": city, "walking_trips_between_distinct_cells": int(len(w)), "all": row(w), "fit": row(w[w.ajuste]), "test": row(w[~w.ajuste]),
       "by_band_all": {str(b): row(w[w.band == b]) for b in w.band.cat.categories}, "by_band_test": {str(b): row(w[(w.band == b) & ~w.ajuste]) for b in w.band.cat.categories},
       "implausible_by_reported_distance_speed": {"n_fast_gt7_by_reported_km": int((w.v_rep > 7).sum()), "n_slow_lt1_by_reported_km": int((w.v_rep < 1).sum())},
       "ratio_graph_km_over_reported_km_median": float((w.km_sp / w.km_rep.where(w.km_rep > 0)).median()), "duration_minutes_quantiles_5_50_95": [float(x) for x in w.minutos.quantile([.05, .5, .95]).fillna(-1)]}
json.dump(out, open(os.path.join(HERE, f"audit_speed_{city}.json"), "w"), indent=1); print(json.dumps(out, indent=1)[:3500])
