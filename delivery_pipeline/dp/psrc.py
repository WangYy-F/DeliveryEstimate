"""Puget Sound Regional Council Household Travel Survey: the change between years.

The online diary asks one adult per household how many packages, grocery orders and
prepared-food orders were delivered on the diary day (0 to "5 or more"). The pipeline
uses these counts only to measure how delivery activity changed from 2017 to 2019 and
2021. The change is estimated as a ratio, adjusted for the mix of respondents, with a
Poisson regression of the daily count on the six attributes and the survey year.
"""
import numpy as np
import pandas as pd

from .config import KEYS

_FREQ = {"0 (none)": 0, "1": 1, "2": 2, "3": 3, "4": 4, "5 or more": 5}
_SENIOR = ["65-74 years", "75-84 years", "85 or years older"]
_COLLEGE = ["Bachelor degree", "Graduate/post-graduate degree"]
_CHILD = ["Household includes children age 5-17", "Household includes children under 5"]
_HIGH = ["$150,000-$199,999", "$200,000-$249,999", "$250,000 or more"]
_MID = ["$75,000-$99,999", "$100,000-$149,999"]


METRO = "42660"      # the metro the diary survey lies in (Seattle-Tacoma-Bellevue)
_WEIGHTS = {2017: "day_weight_2017_v2021", 2019: "day_weight_2019_v2021", 2021: "person_weight_2021_ABS_panel_ad"}


def _puma(col: pd.Series) -> np.ndarray:
    """Home PUMA (2010 definition) as a five-digit code; the file writes it with or without the state prefix."""
    digits = col.astype(str).str.extract(r"(\d{5})(?:\.0)?$")[0]
    return digits.fillna("").values


def load(root: str, common_weekdays: bool = True) -> pd.DataFrame:
    """One row per respondent-day with a delivery count (2017, 2019, 2021).

    With `common_weekdays`, only weekdays surveyed in every year are kept (2021 added Mondays),
    so the years are compared like for like. `w` is the survey weight, scaled to average 1 within
    each year; the pipeline does not use it for the main estimate (see `ratio_sensitivity`).
    """
    day = pd.read_csv(f"{root}/Data/PSRC_day.csv", low_memory=False)
    per = pd.read_csv(f"{root}/Data/PSRC_person.csv", low_memory=False)
    d = day[day["delivery_pkgs_freq"].isin(_FREQ)].copy()
    if common_weekdays and "dayofweek" in d.columns:
        per_year = d.groupby("survey_year")["dayofweek"].agg(set)
        d = d[d["dayofweek"].isin(set.intersection(*per_year))]
    for name in ("pkgs", "grocery", "food"):
        d[name] = d[f"delivery_{name}_freq"].map(_FREQ).astype(float)
    d = d.dropna(subset=["pkgs", "grocery", "food"])
    m = d.merge(per, on=["person_id", "survey_year"], how="left", suffixes=("", "_p"))
    out = pd.DataFrame({
        "year": m["survey_year"].astype(int),
        "age": m["age"].isin(_SENIOR).astype(int),
        "sex": (m["gender"] == "Female").astype(int),
        "edu": m["education"].isin(_COLLEGE).astype(int),
        "car": (m["vehicle_count"] != "0 (no vehicles)").astype(int),
        "cyc": m["lifecycle"].isin(_CHILD).astype(int),
        "inc": np.select([m["hhincome_detailed"].isin(_HIGH), m["hhincome_detailed"].isin(_MID)], [2, 1], default=0),
        "inc_missing": (m["hhincome_detailed"] == "Prefer not to answer").astype(int),
        "pkgs": m["pkgs"], "grocery": m["grocery"], "food": m["food"],
        "hh": m["household_id"].values,
        "puma": _puma(m["final_home_puma10"]) if "final_home_puma10" in m.columns else "",
        "weekday": m["dayofweek"].values if "dayofweek" in m.columns else "",
        "date": pd.to_datetime(m["traveldate"], errors="coerce").values if "traveldate" in m.columns else pd.NaT,
    })
    out["y"] = out["pkgs"] + out["grocery"] + out["food"]
    w = pd.Series(np.nan, index=m.index)
    for year, col in _WEIGHTS.items():
        if col in m.columns:
            sel = m["survey_year"] == year
            w[sel] = pd.to_numeric(m.loc[sel, col], errors="coerce")
    out["w"] = (w / w.groupby(out["year"]).transform("mean")).values
    return out.reset_index(drop=True)


def _design(df: pd.DataFrame) -> np.ndarray:
    cols = [np.ones(len(df)), df["age"], df["sex"], df["edu"], df["car"], df["cyc"],
            (df["inc"] == 1) & (df["inc_missing"] == 0), df["inc"] == 2, df["inc_missing"],
            df["year"] == 2019, df["year"] == 2021]
    return np.column_stack([np.asarray(c, dtype=float) for c in cols])


def poisson_fit(X: np.ndarray, y: np.ndarray, w: np.ndarray = None, n_iter: int = 50) -> np.ndarray:
    """Poisson regression with log link by iteratively reweighted least squares."""
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    beta = np.zeros(X.shape[1])
    beta[0] = np.log(max(np.sum(w * y) / np.sum(w), 1e-9))
    for _ in range(n_iter):
        mu = np.exp(np.clip(X @ beta, -30, 30))
        z = X @ beta + (y - mu) / mu
        A = X.T @ (X * (w * mu)[:, None])
        step = np.linalg.lstsq(A, X.T @ (w * mu * z), rcond=None)[0]   # tolerates an unused column
        if np.max(np.abs(step - beta)) < 1e-10:
            beta = step
            break
        beta = step
    return beta


def year_ratios(df: pd.DataFrame, w: np.ndarray = None) -> dict:
    """Ratio of deliveries per diary day to 2017, adjusted for respondent mix."""
    beta = poisson_fit(_design(df), df["y"].values, w)
    return {2017: 1.0, 2019: float(np.exp(beta[-2])), 2021: float(np.exp(beta[-1]))}


def year_ratio_draws(df: pd.DataFrame, n_boot: int, rng: np.random.Generator) -> dict:
    """Bootstrap draws of the ratios (respondents resampled with Poisson weights)."""
    X, y = _design(df), df["y"].values
    draws = {2019: np.empty(n_boot), 2021: np.empty(n_boot)}
    for b in range(n_boot):
        beta = poisson_fit(X, y, rng.poisson(1.0, len(y)).astype(float))
        draws[2019][b], draws[2021][b] = np.exp(beta[-2]), np.exp(beta[-1])
    draws[2017] = np.ones(n_boot)
    return draws


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Respondents and mean deliveries per diary day, by year and type."""
    g = df.groupby("year")
    out = g.agg(respondent_days=("y", "size"), mean_total=("y", "mean"), mean_packages=("pkgs", "mean"),
                mean_groceries=("grocery", "mean"), mean_food=("food", "mean"))
    for name in ("pkgs", "grocery", "food"):
        out[f"days_with_{name}"] = g[name].apply(lambda s: int((s > 0).sum()))
    if "date" in df.columns and df["date"].notna().any():
        out["first_diary_date"] = g["date"].min().dt.strftime("%Y-%m-%d")
        out["last_diary_date"] = g["date"].max().dt.strftime("%Y-%m-%d")
        order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        out["weekdays"] = g["weekday"].agg(lambda s: ", ".join(d for d in order if d in set(s)))
    return out.reset_index()


def ratio_sensitivity(root: str, n_boot: int = 300, seed: int = 0) -> pd.DataFrame:
    """Year ratios under other reasonable choices, each with a bootstrap interval."""
    rng = np.random.default_rng(seed)
    variants = []
    main, every = load(root, True), load(root, False)
    variants.append(("used: common weekdays, adjusted for respondent mix, unweighted", main, True, False))
    variants.append(("all surveyed weekdays", every, True, False))
    variants.append(("no adjustment for respondent mix", main, False, False))
    variants.append(("survey weights, adjusted for respondent mix", main, True, True))
    variants.append(("survey weights, no adjustment", main, False, True))
    rows = []
    for name, df, adjust, weighted in variants:
        df = df[df["w"].notna() & (df["w"] > 0)] if weighted else df
        X = _design(df)
        if not adjust:
            X = X[:, [0, -2, -1]]
        y = df["y"].values
        w0 = df["w"].values if weighted else np.ones(len(df))
        est = np.exp(poisson_fit(X, y, w0)[-2:])
        draws = np.array([np.exp(poisson_fit(X, y, w0 * rng.poisson(1.0, len(y)))[-2:]) for _ in range(n_boot)])
        lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
        kish = float(w0.sum() ** 2 / np.sum(w0 ** 2))
        rows.append(dict(variant=name, diary_days=len(df), effective_days=round(kish), ratio_2019=est[0], lower_2019=lo[0],
                         upper_2019=hi[0], ratio_2021=est[1], lower_2021=lo[1], upper_2021=hi[1]))
    return pd.DataFrame(rows)
