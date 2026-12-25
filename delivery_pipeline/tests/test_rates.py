import numpy as np
import pandas as pd
import pytest

from dp import psrc, rates
from dp.config import GRID, KEYS, N_PROFILES, Options, profile_index


def _survey(n=12000, seed=0, metro_effect=True):
    rng = np.random.default_rng(seed)
    hh = rng.integers(0, n // 2, n)
    df = pd.DataFrame({"age": rng.integers(0, 2, n), "sex": rng.integers(0, 2, n), "edu": rng.integers(0, 2, n),
                       "car": (rng.random(n) < 0.9).astype(int), "cyc": rng.integers(0, 2, n), "inc": rng.integers(0, 3, n)})
    codes = np.array(["10000", "20000", "30000", "40000", "XXXXX"])
    df["cbsa"] = codes[(hh % 5)]
    df["hh"] = hh
    mu = np.exp(0.6 - 0.4 * df.age + 0.3 * df.edu + 0.25 * df.cyc + 0.3 * df.inc)
    if metro_effect:
        mu = mu * df["cbsa"].map({"10000": 0.8, "20000": 1.0, "30000": 1.25, "40000": 1.0, "XXXXX": 1.0}).values
    df["y"] = rng.poisson(mu).astype(float)
    df["w"] = rng.uniform(0.5, 2.0, n)
    df["pid"] = profile_index(*[df[k].values for k in KEYS])
    return df


def test_fitting_on_profile_cells_equals_fitting_on_people():
    import xgboost as xgb
    df = _survey(6000)
    w = df["w"].values * len(df) / df["w"].sum()
    W, S = rates.cell_sums(df["pid"].values, w, df["y"].values)
    for loss in ("squared", "poisson"):
        params = Options(loss=loss).xgb_params
        cells = rates.fit_reference(W, S, "xgb", params, seed=0)
        model = xgb.XGBRegressor(**params, random_state=0, n_jobs=1, base_score=float(S.sum() / W.sum()))
        model.fit(df[KEYS].values.astype(float), df["y"].values, sample_weight=w)
        people = model.predict(GRID[KEYS].values.astype(float))
        assert np.allclose(cells, people, rtol=2e-3, atol=2e-3), loss


def test_reference_rates_are_positive_and_reproduce_the_mean():
    df = _survey()
    w = df["w"].values * len(df) / df["w"].sum()
    W, S = rates.cell_sums(df["pid"].values, w, df["y"].values)
    for loss in ("squared", "poisson"):
        ref = rates.fit_reference(W, S, "xgb", Options(loss=loss).xgb_params)
        assert (ref >= 0).all() and (ref[W > 50] > 0).all()
        assert abs(np.sum(ref * W) / S.sum() - 1) < 0.01


def test_poisson_fit_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(1)
    X = np.column_stack([np.ones(3000), rng.integers(0, 2, (3000, 3))]).astype(float)
    y = rng.poisson(np.exp(X @ np.array([-0.5, 0.3, -0.2, 0.6]))).astype(float)
    w = rng.uniform(0.5, 2, 3000)
    ours = psrc.poisson_fit(X, y, w)
    ref = sm.GLM(y, X, family=sm.families.Poisson(), freq_weights=w).fit().params
    assert np.allclose(ours, ref, atol=1e-7)


def test_shrinkage_pulls_noisy_metros_toward_the_mean():
    r = np.array([0.7, 1.0, 1.3, 1.0, 1.6])
    var = np.array([0.02, 0.0004, 0.0004, 0.0004, 0.2]) ** 1.0
    mean, tau2, b, factor = rates.shrink(r, var)
    assert tau2 > 0 and (b > 0).all() and (b < 1).all()
    assert b[4] < b[0] < b[2]                                   # the noisier the ratio, the less it counts
    assert np.all(np.abs(factor - mean) <= np.abs(r - mean) + 1e-12)
    _, tau2_same, b_same, f_same = rates.shrink(np.full(5, 1.1), var)
    assert tau2_same == 0 and np.allclose(f_same, 1.1)


def test_metro_factors_recover_built_in_differences_and_replicates_repeat():
    df = _survey(40000, seed=3)
    opt = Options(n_boot=30)
    model = rates.fit(df, {2017: 1.0, 2019: 1.2}, opt)
    f = model.metros["factor"]
    assert f["10000"] < f["20000"] < f["30000"]
    assert abs(f["10000"] / f["20000"] - 0.8) < 0.06 and abs(f["30000"] / f["20000"] - 1.25) < 0.08
    ratio_draws = {2017: np.ones(30), 2019: np.full(30, 1.2)}
    a = rates.bootstrap(df, model, ratio_draws, opt)
    b = rates.bootstrap(df, model, ratio_draws, opt)
    assert np.array_equal(a.reference, b.reference) and a.factor.equals(b.factor)
    assert a.rates("10000", 2019).shape == (30, N_PROFILES)
    assert np.allclose(model.rates("10000", 2019), model.reference * f["10000"] * 1.2)
    # a metro with no local data gets the average factor and a wider spread
    assert model.factor("99999") == model.factor_mean
    assert a.factor_new.std() >= a.factor["30000"].std() * 0.8


def test_year_ratio_recovers_a_known_change():
    rng = np.random.default_rng(5)
    n = 9000
    d = pd.DataFrame({k: rng.integers(0, 2, n) for k in ["age", "sex", "edu", "car", "cyc"]})
    d["inc"], d["inc_missing"] = rng.integers(0, 3, n), 0
    d["year"] = rng.choice([2017, 2019, 2021], n)
    mu = 0.3 * np.exp(0.3 * d.edu - 0.3 * d.age) * d.year.map({2017: 1.0, 2019: 1.25, 2021: 2.0})
    d["y"] = rng.poisson(mu).astype(float)
    r = psrc.year_ratios(d)
    assert abs(r[2019] - 1.25) < 0.12 and abs(r[2021] - 2.0) < 0.15 and r[2017] == 1.0
