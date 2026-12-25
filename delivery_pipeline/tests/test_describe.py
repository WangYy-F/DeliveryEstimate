import numpy as np
import pandas as pd

from dp import compare, describe, evaluate, rates
from dp.config import GRID, KEYS, N_PROFILES, Options, profile_index
from test_rates import _survey


def _diary(n=6000, seed=2):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({k: rng.integers(0, 2, n) for k in ["age", "sex", "edu", "car", "cyc"]})
    d["inc"], d["inc_missing"] = rng.integers(0, 3, n), 0
    d["year"] = rng.choice([2017, 2019, 2021], n)
    d["pkgs"] = rng.poisson(0.3 * np.exp(0.4 * d.edu - 0.5 * d.age + 0.3 * d.inc)).astype(float)
    d["grocery"], d["food"] = rng.poisson(0.03, n).astype(float), rng.poisson(0.04, n).astype(float)
    d["y"] = d.pkgs + d.grocery + d.food
    return d


def test_contributions_add_up_to_the_rate():
    df = _survey()
    by_profile, summary = describe.contributions(df, Options())
    w = df["w"].values * len(df) / df["w"].sum()
    ref = rates.fit_reference(*rates.cell_sums(df["pid"].values, w, df["y"].values), "xgb", Options().xgb_params, Options().seed)
    assert np.allclose(by_profile["rate"].values, ref, atol=1e-4)
    assert abs(summary["share_of_total_importance"].sum() - 1) < 1e-9
    assert summary.iloc[0]["attribute"] in ("age", "edu", "inc", "cyc")     # the attributes built into the made-up survey


def test_covariate_table_sums_to_one_within_each_attribute():
    df, d = _survey(4000), _diary()
    df.loc[df.index[:500], "cbsa"] = "42660"
    pop = {"synthetic population 2019, all metros run": np.random.default_rng(0).uniform(1, 9, N_PROFILES)}
    t = describe.covariates(df, None, d, pop)
    body = t[t["attribute"] != "sample size"]
    for col in body.columns[2:]:
        assert np.allclose(body.groupby("attribute")[col].sum(), 1.0)
    sizes = t[t["attribute"] == "sample size"].iloc[0]
    assert sizes["travel survey 2017, United States (weighted)"] == 4000
    assert np.isclose(sizes["synthetic population 2019, all metros run"], pop["synthetic population 2019, all metros run"].sum())


def test_category_shares_count_skips_as_zero_and_report_a_range():
    rng = np.random.default_rng(3)
    n = 3000
    s = pd.DataFrame({"w": np.ones(n), "y": rng.poisson(3, n).astype(float)})
    goods = rng.binomial(s["y"].astype(int), 0.8).astype(float)
    food = s["y"] - goods
    s["DELIV_GOOD"], s["DELIV_FOOD"] = goods, food
    s["DELIV_GROC"], s["DELIV_PERS"] = 0.0, 0.0
    none = s["y"] == 0
    for c in ("DELIV_GOOD", "DELIV_FOOD", "DELIV_GROC", "DELIV_PERS"):
        s.loc[none, c] = -1
    blank = (~none) & (s["DELIV_FOOD"] == 0) & (rng.random(n) < 0.7)        # people leave the unused type blank
    s.loc[blank, "DELIV_FOOD"] = -9
    t = describe.category_shares(s, _diary())
    food_row = t[(t["type"] == "prepared food") & t["source"].str.startswith("travel")].iloc[0]
    assert abs(food_row["share_blank_as_zero"] - 0.2) < 0.02                 # the truth in this made-up survey
    assert food_row["share_among_answered"] > food_row["share_blank_as_zero"]
    assert food_row["share_not_answered_among_people_with_deliveries"] > 0.3
    assert np.allclose(t.groupby("source")["share_blank_as_zero"].sum(), 1.0)


def test_manuscript_consistency_test_detects_agreement_and_its_absence():
    df, d = _survey(30000, seed=4), _diary(9000, seed=5)
    df["cbsa"] = "42660"
    same = evaluate.diary_vs_metro_respondents(d, df, min_per_profile=(10,), n_perm=2000)
    assert same.loc[0, "spearman_rho"] > 0.5 and same.loc[0, "rank_mse_permutation_p"] < 0.01
    assert same.loc[0, "rank_mse"] < same.loc[0, "rank_mse_5th_percentile_of_random"]
    shuffled = d.copy()
    shuffled["y"] = np.random.default_rng(6).permutation(shuffled["y"].values)
    none = evaluate.diary_vs_metro_respondents(shuffled, df, min_per_profile=(10,), n_perm=2000)
    assert abs(none.loc[0, "spearman_rho"]) < 0.4 and none.loc[0, "rank_mse_permutation_p"] > 0.01


def test_local_adjustment_options():
    df = _survey(40000, seed=3)
    ratio = {2017: 1.0, 2019: 1.2}
    shrunk = rates.fit(df, ratio, Options(n_boot=20))
    pooled = rates.fit(df, ratio, Options(n_boot=20, local_adjustment="none"))
    raw = rates.fit(df, ratio, Options(n_boot=20, local_adjustment="raw"))
    assert (pooled.metros["factor"] == 1.0).all() and pooled.factor("10000") == 1.0
    assert np.allclose(raw.metros["factor"], raw.metros["ratio"])
    gap = lambda m: np.abs(m.metros["factor"] - shrunk.factor_mean)
    assert (gap(shrunk) <= gap(raw) + 1e-12).all()
    d = rates.bootstrap(df, pooled, {2017: np.ones(20), 2019: np.full(20, 1.2)}, Options(n_boot=20, local_adjustment="none"))
    assert abs(d.factor.values.mean() - 1.0) < 0.05 and d.factor.values.std() > 0   # the spread between metros stays in the interval


def test_forest_and_gradient_boosting_fit_the_cells():
    df = _survey(20000, seed=7)
    w = df["w"].values * len(df) / df["w"].sum()
    W, S = rates.cell_sums(df["pid"].values, w, df["y"].values)
    cell = rates.fit_reference(W, S, "cell")
    forest = rates.fit_forest(df["pid"].values, w, df["y"].values, n_trees=30, seed=1)
    gbr = rates.fit_reference(W, S, "gbr")
    big = W > 100
    assert np.corrcoef(forest[big], cell[big])[0, 1] > 0.98 and np.corrcoef(gbr[big], cell[big])[0, 1] > 0.9


def test_shortlist_flags_both_lists():
    rng = np.random.default_rng(8)
    n = 400
    t = pd.DataFrame({"area": "A", "year": 2021, "tract": [f"t{i}" for i in range(n)], "residents": rng.uniform(500, 6000, n)})
    t["per_resident"] = rng.uniform(3, 9, n)
    t["estimate"] = t["residents"] * t["per_resident"]
    t["lower"], t["upper"] = t["estimate"] * 0.9, t["estimate"] * 1.1
    s = compare.shortlist(t, "A", 2021, size=40)
    assert s["on_estimate_shortlist"].sum() == 40 and s["on_population_shortlist"].sum() == 40
    assert 40 <= len(s) <= 80 and (s["rank_by_total"] <= 40).sum() == 40
