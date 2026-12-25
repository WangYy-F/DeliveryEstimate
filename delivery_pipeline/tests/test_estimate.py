import numpy as np

from dp import estimate
from dp.config import N_PROFILES


def test_tract_table_and_site_files():
    rng = np.random.default_rng(0)
    table = rng.uniform(0, 80, (7, N_PROFILES))
    table[3] = 0                                               # a tract with no residents
    rate = rng.uniform(1, 6, N_PROFILES)
    draws = rate * rng.normal(1, 0.08, (200, 1))
    names = [f"Census Tract {i}, Some County, Some State" for i in range(7)]
    t = estimate.tract_table(names, table, rate, draws)
    assert np.allclose(t["estimate"], table @ rate)
    assert ((t["lower"] <= t["estimate"] + 1e-9) & (t["estimate"] <= t["upper"] + 1e-9)).all()
    assert t.loc[3, "estimate"] == 0 and np.isnan(t.loc[3, "per_resident"])
    assert t["rank_by_total"].min() == 1
    site = estimate.site_tract_result(t)
    assert site.shape == (3, 7) and all("," not in c for c in site.columns)
    assert np.allclose(site.iloc[2].values, table.sum(axis=1))
    pred = estimate.site_prediction(rate, table)
    assert list(pred.columns) == ["age", "sex", "edu", "car", "cyc", "inc", "result", "total"]
    assert pred.iloc[0, :6].tolist() == [1, 1, 1, 1, 1, 0]
    m = estimate.metro_summary(t, table, draws)
    assert m["lower"] <= m["estimate"] <= m["upper"]


def test_scoring_against_reference_values():
    import pandas as pd
    from dp import compare
    rng = np.random.default_rng(1)
    n = 60
    t = pd.DataFrame({"area": "A", "year": 2021, "tract": [f"t{i}" for i in range(n)], "residents": rng.uniform(1000, 6000, n)})
    t["estimate"] = t["residents"] * rng.uniform(3, 7, n)
    t["lower"], t["upper"] = t["estimate"] * 0.85, t["estimate"] * 1.15
    ref = pd.DataFrame({"tract": t["tract"], "value": t["estimate"] * rng.normal(1, 0.05, n)})
    out = compare.against_reference(t, ref).iloc[0]
    assert out["tracts_matched"] == n and out["interval_coverage"] > 0.9
    assert out["mae"] < out["baseline_mae"] and out["spearman"] > out["baseline_spearman"]
    assert out["top_decile_overlap"] >= out["baseline_top_decile_overlap"]
    assert out["per_resident_spearman"] > 0.9 and 0 <= out["per_resident_top_decile_overlap"] <= 1


def test_metro_code_changes_are_handled():
    import pandas as pd
    from dp import metros
    cw = pd.DataFrame({"cbsa": ["17410", "17410", "25540", "42660"], "area": ["Cleveland, OH"] * 2 + ["Hartford", "Seattle"],
                       "state": ["39", "39", "09", "53"], "county": ["035", "093", "110", "033"]})
    areas = metros.survey_areas(cw, ["17460", "25540", "42660", "99999"])
    assert list(areas["cbsa"]) == ["17460", "25540", "42660"] and areas["area"][0] == "Cleveland, OH"
    assert metros.counties(cw, "17460") == [("39", "035"), ("39", "093")]
    assert metros.counties(cw, "25540") == [("09", "003"), ("09", "007"), ("09", "013")]
    assert len(metros.county_table(cw, ["17460", "25540"])) == 5
