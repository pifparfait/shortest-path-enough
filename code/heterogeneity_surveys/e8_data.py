"""e8_data.py - E8 data loading: E2 / E2B trips (same cells, split, seed), impedance matrices and segment labels."""
import os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); FEY = os.path.join(HERE, "..")
GC = os.path.join(FEY, "gran_concepcion"); TCD = os.path.join(FEY, "twin_cities")
sys.path[:0] = [GC, os.path.join(FEY, "codigo", "bluebikes")]
os.environ.setdefault("E2_TMP", tempfile.mkdtemp(prefix="e8_"))
import numpy as np, pandas as pd

MODES = ("a pie", "bici", "auto"); EN = ("walk", "bike", "car")
TBI = os.path.join(FEY, "..", "data", "confirmatory", "tbi_2023")
MATS = {
    "conc": {"PI": ["e2_a_pie_pi_1.0", "e2_bici_pi_32.0", "e2_auto_pi_1.0"],
             "SPpen": ["e2am1_a_pie_sp_logdeg_2.0", "e2_bici_sp_step_0.02", "e2_auto_sp_step_1.28"]},
    "tc": {"PI": ["e2b_a_pie_pi_1.0", "e2b_bici_pi_4.0", "e2b_auto_pi_4.0"],
           "SPpen": ["e2b_a_pie_sp_step_5.12", "e2b_bici_sp_step_0.08", "e2b_auto_sp_step_0.32"]}}


def _hour_tbi(s):
    h = s.str.extract(r"(\d+)\s*([AP]M)", expand=True)
    return (h[0].astype(int) % 12 + 12 * (h[1] == "PM")).astype(int)


def tod(hour):
    return np.where((hour >= 7) & (hour < 10), "AM", np.where((hour >= 17) & (hour < 20), "PM", "off"))


def load(city):
    if city == "conc":
        import run_eod_e2 as M
        v, cells, _ = M.prep(); d = os.path.join(GC, "data")
        v = v.reset_index(drop=True)
        v["proposito"] = v.proposito.astype(int)
        ws = v.proposito.isin([1, 2, 3, 4])
        v["purpose2"] = np.where(ws, "work/study", "other")
        v["purpose3"] = np.where(ws, "work/study", np.where(v.proposito == 7, "home", "other"))
        v["time"] = tod(np.floor(v.salida.values * 24).astype(int))
    else:
        v = pd.read_parquet(os.path.join(TCD, "data", "tbi_viajes.parquet")).rename(columns={"hh_id": "hogar", "o_bg": "oc", "d_bg": "dc"})
        hog = np.sort(v.hogar.unique()); perm = np.random.default_rng(2015).permutation(len(hog))
        v["ajuste"] = v.hogar.isin(set(hog[perm[: len(hog) // 2]]))
        cells = sorted(set(v.oc) | set(v.dc)); d = os.path.join(TCD, "data")
        t = pd.read_csv(os.path.join(TBI, "5_trip.csv"), usecols=["trip_id", "d_purpose_category", "depart_hour"], low_memory=False, encoding="utf-8-sig")
        p = pd.read_csv(os.path.join(TBI, "4_person.csv"), usecols=["person_id", "age", "gender"], low_memory=False, encoding="utf-8-sig")
        h = pd.read_csv(os.path.join(TBI, "1_household.csv"), usecols=["hh_id", "income_broad"], low_memory=False, encoding="utf-8-sig")
        n0 = len(v)
        v = v.merge(t, on="trip_id", how="left").merge(p, on="person_id", how="left").merge(h.rename(columns={"hh_id": "hogar"}), on="hogar", how="left")
        assert len(v) == n0 and v.d_purpose_category.notna().all()
        ws = v.d_purpose_category.isin(["Work", "Work related", "School", "School related"])
        v["purpose2"] = np.where(ws, "work/study", "other")
        v["purpose3"] = np.where(ws, "work/study", np.where(v.d_purpose_category == "Home", "home", "other"))
        v["time"] = tod(_hour_tbi(v.depart_hour).values)
        v["age_g"] = v.age.map({"Under 5": "<35", "5 to 15": "<35", "16 to 17": "<35", "18 to 24": "<35", "25 to 34": "<35", "35 to 44": "35-64",
                                "45 to 54": "35-64", "55 to 64": "35-64", "65 to 74": "65+", "75 or older": "65+"})
        v["gender_g"] = v.gender.where(v.gender.isin(["Female", "Male"]))
        v["income_g"] = v.income_broad.map({"<$25K": "<$50K", "$25-50K": "<$50K", "$50-75K": "$50-100K", "$75-100K": "$50-100K", "$100K+": "$100K+"})
    cid = {c: k for k, c in enumerate(cells)}
    v["o"] = v.oc.map(cid).values; v["d"] = v.dc.map(cid).values
    v["m"] = v.modo.map({m: k for k, m in enumerate(MODES)}).values
    v["hh"] = pd.factorize(v.hogar)[0]
    Cs = {imp: [np.where(np.isfinite(C), C, 1e3) for C in (np.load(os.path.join(d, n + ".npy")).astype(float) for n in names)]
          for imp, names in MATS[city].items()}
    return v.reset_index(drop=True), Cs, len(cells)
