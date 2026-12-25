"""Delivery rates by profile: national reference, metro factor, year ratio.

    rate(metro, year, profile) = reference(profile) x factor(metro) x ratio(year)

reference  Deliveries per person per 30 days in the base year, by profile, from a gradient
           boosted tree model fitted to the weighted national sample. With squared-error
           loss a tree model sees only the weighted mean and total weight of each profile,
           so the model is fitted on the 96 profile cells; this is exact, not a shortcut.
factor     How far a metro's respondents sit above or below the reference for people like
           them, shrunk toward the average of the identified metros in proportion to how
           little local data there is (empirical Bayes).
ratio      Change since the base year, from `psrc.year_ratios`.

Uncertainty is carried by replicates: households are resampled (Poisson weights), every
step is refitted, and the part of the metro factor that shrinkage hides is added back.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import GRID, KEYS, N_PROFILES, Options

_X = GRID[KEYS].values.astype(float)


# ---------------------------------------------------------------- reference model

def cell_sums(pid: np.ndarray, w: np.ndarray, y: np.ndarray):
    """Total weight and weighted sum of the outcome in each of the 96 profiles."""
    return (np.bincount(pid, weights=w, minlength=N_PROFILES),
            np.bincount(pid, weights=w * y, minlength=N_PROFILES))


def _design_main_effects() -> np.ndarray:
    inc = GRID["inc"].values
    return np.column_stack([np.ones(N_PROFILES), GRID[["age", "sex", "edu", "car", "cyc"]].values,
                            inc == 1, inc == 2]).astype(float)


def fit_reference(W: np.ndarray, S: np.ndarray, kind: str = "xgb", params: dict = None, seed: int = 0) -> np.ndarray:
    """Rates for all 96 profiles from cell weights W and weighted sums S."""
    seen = W > 0
    ybar = np.divide(S, W, out=np.zeros(N_PROFILES), where=seen)
    if kind == "mean":
        return np.full(N_PROFILES, S.sum() / W.sum())
    if kind == "cell":                       # raw cell means; unobserved cells get the overall mean
        return np.where(seen, ybar, S.sum() / W.sum())
    if kind == "linear":
        X = _design_main_effects()
        A = X[seen].T @ (X[seen] * W[seen, None])
        return X @ np.linalg.solve(A, X[seen].T @ (W[seen] * ybar[seen]))
    if kind == "poisson":
        from .psrc import poisson_fit
        X = _design_main_effects()
        return np.exp(X @ poisson_fit(X[seen], ybar[seen], W[seen]))
    if kind == "xgb":
        import xgboost as xgb
        model = xgb.XGBRegressor(**(params or Options().xgb_params), random_state=seed, n_jobs=1,
                                 base_score=float(S.sum() / W.sum()))
        model.fit(_X[seen], ybar[seen], sample_weight=W[seen])
        return np.clip(model.predict(_X).astype(float), 0.0, None)
    if kind == "gbr":                        # scikit-learn gradient boosting, default settings
        from sklearn.ensemble import GradientBoostingRegressor
        model = GradientBoostingRegressor(random_state=seed)
        model.fit(_X[seen], ybar[seen], sample_weight=W[seen])
        return np.clip(model.predict(_X), 0.0, None)
    raise ValueError(f"unknown reference model: {kind}")


def fit_forest(pid: np.ndarray, w: np.ndarray, y: np.ndarray, n_trees: int = 100, seed: int = 0) -> np.ndarray:
    """Random forest on the six attributes, written for data with 96 distinct input rows.

    Each tree is grown on a bootstrap sample of people (Poisson weights), which only changes
    the weight and mean of each profile cell, then fitted to the cells without a depth limit.
    """
    from sklearn.tree import DecisionTreeRegressor
    rng = np.random.default_rng(seed)
    out = np.zeros(N_PROFILES)
    for _ in range(n_trees):
        wi = w * rng.poisson(1.0, len(w))
        W, S = cell_sums(pid, wi, y)
        seen = W > 0
        tree = DecisionTreeRegressor(random_state=int(rng.integers(1 << 31)))
        tree.fit(_X[seen], S[seen] / W[seen], sample_weight=W[seen])
        out += tree.predict(_X)
    return out / n_trees


def reference_contributions(W: np.ndarray, S: np.ndarray, params: dict = None, seed: int = 0):
    """SHAP values of the reference model for each profile.

    Returns (contributions [96, 6] in the model's output unit, base value). For squared-error
    loss the unit is deliveries per 30 days and base + sum of contributions = the profile's rate.
    """
    import xgboost as xgb
    seen = W > 0
    ybar = np.divide(S, W, out=np.zeros(N_PROFILES), where=seen)
    model = xgb.XGBRegressor(**(params or Options().xgb_params), random_state=seed, n_jobs=1,
                             base_score=float(S.sum() / W.sum()))
    model.fit(_X[seen], ybar[seen], sample_weight=W[seen])
    c = model.get_booster().predict(xgb.DMatrix(_X), pred_contribs=True)
    return c[:, :-1].astype(float), float(c[0, -1])


# ---------------------------------------------------------------- metro factors

def metro_ratios(group: np.ndarray, n_groups: int, hh_code: np.ndarray, pid: np.ndarray, w: np.ndarray,
                 y: np.ndarray, ref: np.ndarray):
    """Observed over reference-expected deliveries per metro, with a household-clustered variance."""
    f = ref[pid]
    num = np.bincount(group, weights=w * y, minlength=n_groups)
    den = np.bincount(group, weights=w * f, minlength=n_groups)
    r = num / den
    resid = w * (y - r[group] * f) / den[group]              # linearised contribution of each person
    per_hh = np.bincount(hh_code, weights=resid)             # a household belongs to one metro
    hh_group = np.zeros(per_hh.size, dtype=int)
    hh_group[hh_code] = group
    n_hh = np.bincount(hh_group, minlength=n_groups).astype(float)
    n_hh_used = np.bincount(hh_group[np.unique(hh_code)], minlength=n_groups).astype(float)
    var = np.bincount(hh_group, weights=per_hh ** 2, minlength=n_groups) * n_hh_used / np.maximum(n_hh_used - 1, 1)
    return r, var, n_hh_used


def shrink(r: np.ndarray, var: np.ndarray):
    """Empirical-Bayes shrinkage of metro ratios toward their precision-weighted mean.

    Returns (mean, between-metro variance tau2, weight on the local ratio, shrunk factor).
    """
    a = 1.0 / var
    mean = float(np.sum(a * r) / np.sum(a))
    q = float(np.sum(a * (r - mean) ** 2))
    tau2 = max(0.0, (q - (len(r) - 1)) / (np.sum(a) - np.sum(a ** 2) / np.sum(a)))
    for _ in range(50):                                      # re-centre with weights that include tau2
        a2 = 1.0 / (var + tau2)
        mean = float(np.sum(a2 * r) / np.sum(a2))
    b = tau2 / (tau2 + var)
    return mean, tau2, b, mean + b * (r - mean)


# ---------------------------------------------------------------- fitted model

@dataclass
class RateModel:
    reference: np.ndarray            # [96] base-year rates, national
    cells: pd.DataFrame              # per profile: respondents, weight share, observed mean, reference
    metros: pd.DataFrame             # per identified metro: respondents, ratio, se, weight, factor
    factor_mean: float               # average factor of identified metros (used for a metro with no data)
    tau2: float                      # between-metro variance of the factor
    rest_factor: float               # factor for respondents outside identified metros
    year_ratio: dict                 # year -> ratio to base year

    def factor(self, cbsa: str = None) -> float:
        if cbsa is not None and str(cbsa) in self.metros.index:
            return float(self.metros.loc[str(cbsa), "factor"])
        return self.factor_mean

    def rates(self, cbsa: str, year: int) -> np.ndarray:
        return self.reference * self.factor(cbsa) * self.year_ratio[year]


def _prepare(df: pd.DataFrame):
    w = df["w"].values * len(df) / df["w"].sum()             # weights in respondent units
    hh_code = pd.factorize(df["hh"].values)[0]
    metros = sorted(c for c in df["cbsa"].unique() if c != "XXXXX")
    code = {c: i for i, c in enumerate(metros)}
    group = df["cbsa"].map(code).fillna(len(metros)).astype(int).values   # last group = rest of country
    return w, hh_code, metros, group


def fit(df: pd.DataFrame, year_ratio: dict, opt: Options = None, kind: str = "xgb") -> RateModel:
    opt = opt or Options()
    w, hh_code, metros, group = _prepare(df)
    pid, y = df["pid"].values, df["y"].values
    W, S = cell_sums(pid, w, y)
    ref = fit_reference(W, S, kind, opt.xgb_params, opt.seed)
    r, var, n_hh = metro_ratios(group, len(metros) + 1, hh_code, pid, w, y, ref)
    mean, tau2, b, factor = shrink(r[:-1], var[:-1])
    factor_sd = np.sqrt(b * var[:-1])
    if opt.local_adjustment == "none":       # pooled national rates: the spread between metros stays in the interval
        b, factor, factor_sd, mean = np.zeros_like(b), np.ones_like(factor), np.full_like(factor, np.sqrt(tau2 + (mean - 1.0) ** 2)), 1.0
    elif opt.local_adjustment == "raw":      # the metro's own ratio, however few respondents it has
        b, factor, factor_sd = np.ones_like(b), r[:-1].copy(), np.sqrt(var[:-1])
    elif opt.local_adjustment != "shrunk":
        raise ValueError(f"unknown local adjustment: {opt.local_adjustment}")
    n = np.bincount(group, minlength=len(metros) + 1)
    table = pd.DataFrame({"respondents": n[:-1], "households": n_hh[:-1].astype(int), "ratio": r[:-1],
                          "se": np.sqrt(var[:-1]), "weight_on_local": b, "factor": factor,
                          "factor_sd": factor_sd}, index=pd.Index(metros, name="cbsa"))
    cells = GRID.copy()
    cells["respondents"] = np.bincount(pid, minlength=N_PROFILES)
    cells["weight_share"] = W / W.sum()
    cells["observed_mean"] = np.divide(S, W, out=np.full(N_PROFILES, np.nan), where=W > 0)
    cells["reference"] = ref
    return RateModel(ref, cells, table, mean, tau2, float(r[-1]), dict(year_ratio))


@dataclass
class Draws:
    reference: np.ndarray            # [B, 96]
    factor: pd.DataFrame             # [B, metros]
    factor_new: np.ndarray           # [B] factor for a metro with no local data
    year_ratio: dict                 # year -> [B]

    def rates(self, cbsa: str, year: int) -> np.ndarray:
        f = self.factor[str(cbsa)].values if cbsa is not None and str(cbsa) in self.factor.columns else self.factor_new
        return self.reference * (f * self.year_ratio[year])[:, None]


def bootstrap(df: pd.DataFrame, model: RateModel, ratio_draws: dict, opt: Options = None, kind: str = "xgb") -> Draws:
    """Replicate the whole rate estimate `opt.n_boot` times."""
    opt = opt or Options()
    rng = np.random.default_rng(opt.seed)
    w, hh_code, metros, group = _prepare(df)
    pid, y = df["pid"].values, df["y"].values
    n_hh = hh_code.max() + 1
    b_local = model.metros["weight_on_local"].values
    var = model.metros["se"].values ** 2
    hidden_sd = np.sqrt(b_local * (1.0 - b_local) * var)     # posterior spread that shrinkage removes
    ref = np.empty((opt.n_boot, N_PROFILES))
    fac = np.empty((opt.n_boot, len(metros)))
    fac_new = np.empty(opt.n_boot)
    for i in range(opt.n_boot):
        wi = w * rng.poisson(1.0, n_hh)[hh_code]
        W, S = cell_sums(pid, wi, y)
        ref[i] = fit_reference(W, S, kind, opt.xgb_params, opt.seed)
        f = ref[i][pid]
        num = np.bincount(group, weights=wi * y, minlength=len(metros) + 1)[:-1]
        den = np.bincount(group, weights=wi * f, minlength=len(metros) + 1)[:-1]
        r = num / den
        a = 1.0 / (var + model.tau2)
        mean = np.sum(a * r) / np.sum(a)
        if opt.local_adjustment == "none":
            spread = np.sqrt(model.tau2) * rng.standard_normal(len(metros) + 1)
            fac[i], fac_new[i] = 1.0 + spread[:-1], 1.0 + spread[-1]
            continue
        fac[i] = mean + b_local * (r - mean) + hidden_sd * rng.standard_normal(len(metros))
        fac_new[i] = mean + np.sqrt(model.tau2) * rng.standard_normal()
    return Draws(ref, pd.DataFrame(fac, columns=metros), fac_new, ratio_draws)
