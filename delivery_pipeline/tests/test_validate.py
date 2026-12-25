"""The two outside checks and the tract-to-PUMA mapping, on small made-up data."""
import numpy as np
import pandas as pd

from dp import geo, rates, validate
from dp.config import GRID, KEYS, N_PROFILES, profile_index


def _rel():
    rel10 = pd.DataFrame({"geoid10": ["53001000100", "53001000200", "53001000300"], "puma": ["00001", "00001", "00002"]})
    rel20 = pd.DataFrame({"geoid20": ["53001000101", "53001000101", "53001000301"],
                          "geoid10": ["53001000100", "53001000300", "53001000300"], "share": [0.75, 0.25, 1.0]})
    return rel10, rel20


def test_tracts_to_pumas_keeps_totals_and_splits_by_share():
    rel10, rel20 = _rel()
    tracts = pd.DataFrame({"geoid": ["53001000100", "53001000200", "53001000300", "53001000101", "53001000301"],
                           "year": [2019, 2019, 2019, 2021, 2021], "residents": [100.0, 200.0, 300.0, 400.0, 500.0],
                           "estimate": [10.0, 20.0, 30.0, 40.0, 50.0]})
    out = geo.tracts_to_pumas(tracts, rel10, rel20).set_index(["year", "puma"])
    assert out.loc[(2019, "00001"), "residents"] == 300 and out.loc[(2019, "00002"), "residents"] == 300
    assert np.isclose(out.loc[(2021, "00001"), "residents"], 300)          # 75% of the split tract
    assert np.isclose(out.loc[(2021, "00002"), "residents"], 600)
    assert np.isclose(out.loc[2021, "estimate"].sum(), 90)


def test_relationship_files_parse():
    raw10 = b"STATEFP,COUNTYFP,TRACTCE,PUMA5CE\n53,001,000100,00001\n06,001,000100,00009\n"
    assert geo.parse_tract10_puma10(raw10, ("53",)).values.tolist() == [["53001000100", "00001"]]
    raw20 = ("OID_TRACT_20|GEOID_TRACT_20|AREALAND_TRACT_20|GEOID_TRACT_10|AREALAND_PART\n"
             "1|53001000101|100|53001000100|75\n1|53001000101|100|53001000300|25\n2|53001990000|0|53001990000|0\n").encode()
    out = geo.parse_tract20_tract10(raw20)
    assert out["share"].tolist() == [0.75, 0.25, 1.0]


class _Model:
    def __init__(self, reference):
        self.reference = reference


def _diary(rng, n_pumas=12, days=400, slope=1.0):
    """Person-days whose expected count follows each PUMA's relative rate."""
    rel = np.linspace(0.7, 1.3, n_pumas)
    rows = []
    for p in range(n_pumas):
        for year in (2017, 2019, 2021):
            lam = 0.4 * (1 + slope * (rel[p] - 1)) * {2017: 1.0, 2019: 1.2, 2021: 2.0}[year]
            rows.append(pd.DataFrame({"puma": f"{p:05d}", "year": year, "y": rng.poisson(lam, days).astype(float),
                                      "hh": [f"{p}-{year}-{i}" for i in range(days)]}))
    d = pd.concat(rows, ignore_index=True)
    for k in KEYS:
        d[k] = 0
    d["inc_missing"], d["w"] = 0, 1.0
    est = pd.DataFrame([dict(year=y, puma=f"{p:05d}", residents=1000.0, estimate=1000.0 * rel[p] * 3) for y in (2019, 2021)
                        for p in range(n_pumas)])
    return d, est


def test_puma_validation_recovers_a_true_pattern_and_rejects_a_flat_one():
    rng = np.random.default_rng(1)
    model = _Model(np.full(N_PROFILES, 2.5))
    d, est = _diary(rng, slope=1.0)
    res = validate.puma_validation(d, est, model, n_boot=200, seed=2)
    s = res["summary"].iloc[0]
    assert s["pumas"] == 12 and s["diary_days"] == len(d)
    assert s["slope_low"] < 1.0 < s["slope_high"] and s["slope_low"] > 0.4
    assert s["correlation"] > 0.8
    assert list(res["thirds"]["third"]) == [1, 2, 3] and res["thirds"]["observed"].is_monotonic_increasing
    flat, est2 = _diary(np.random.default_rng(3), slope=0.0)
    s0 = validate.puma_validation(flat, est2, model, n_boot=200, seed=2)["summary"].iloc[0]
    assert s0["slope_low"] < 0 < s0["slope_high"]


def _survey(rng, n=6000):
    df = pd.DataFrame({k: rng.integers(0, 3 if k == "inc" else 2, n) for k in KEYS})
    df["pid"] = profile_index(*[df[k].values for k in KEYS])
    df["hh"] = np.arange(n) // 2
    df["cbsa"] = rng.choice(["11111", "22222", "XXXXX"], n)
    df["w"] = rng.uniform(0.5, 2.0, n)
    df["popden"] = rng.choice([50, 3000, 30000], n)
    df["renter"] = rng.choice([0, 5, 20, 90, 95], n)
    df["empden"] = rng.choice([25, 5000], n)
    df["urban"] = rng.choice([1, 2], n)
    base = 1.0 + df["edu"] + 0.5 * df["inc"]
    df["y"] = rng.poisson(base * np.where(df["popden"] == 30000, 1.5, 1.0)).astype(float)
    return df


def test_tract_type_residuals_find_the_class_left_out_of_the_model():
    rng = np.random.default_rng(5)
    df = _survey(rng)
    model = rates.fit(df, {2017: 1.0})
    out = validate.tract_type_residuals(df, model, n_boot=100, seed=1)
    a = out[(out["sample"] == "all respondents") & (out["variable"] == "popden")].set_index("value")
    assert a.loc[30000, "low"] > 1.15 and a.loc[50, "high"] < 1.0
    assert np.isclose(a["weight_share"].sum(), 1.0)
    merged = out[(out["sample"] == "all respondents") & (out["variable"] == "renter")]["value"].tolist()
    assert merged == [5, 20, 90]                                   # thin end classes are merged with their neighbour
    cv = validate.cv_with_tract_classes(df, k=3, repeats=1, seed=1)
    assert cv["r2"].iloc[1] > cv["r2"].iloc[0]
