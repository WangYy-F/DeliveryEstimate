"""Descriptive tables that reviewers asked for: who is in each sample, what each model uses,
how well each profile is supported, and how the outcome splits by delivery type."""
import numpy as np
import pandas as pd

from . import rates
from .config import BASE_YEAR, GRID, KEYS, N_PROFILES, profile_index

LEVEL_NAMES = {("age", 0): "under 65", ("age", 1): "65 or older", ("sex", 0): "male", ("sex", 1): "female",
               ("edu", 0): "no bachelor's degree", ("edu", 1): "bachelor's degree or higher",
               ("car", 0): "no vehicle", ("car", 1): "vehicle", ("cyc", 0): "no member under 18",
               ("cyc", 1): "member under 18", ("inc", 0): "under $75,000", ("inc", 1): "$75,000 to $149,999",
               ("inc", 2): "$150,000 or more"}


def _shares(df: pd.DataFrame, w=None) -> dict:
    w = np.ones(len(df)) if w is None else np.asarray(w, dtype=float)
    return {(k, v): float(w[df[k].values == v].sum() / w.sum()) for (k, v) in LEVEL_NAMES}


def _means(df: pd.DataFrame, y, w=None) -> dict:
    w = np.ones(len(df)) if w is None else np.asarray(w, dtype=float)
    y = np.asarray(y, dtype=float)
    out = {}
    for (k, v) in LEVEL_NAMES:
        sel = df[k].values == v
        out[(k, v)] = float(np.sum(w[sel] * y[sel]) / w[sel].sum()) if sel.any() else np.nan
    return out


def covariates(survey: pd.DataFrame, survey_2022, diary: pd.DataFrame, population: dict, metro: str = "42660") -> pd.DataFrame:
    """Share of each sample in every level of the six attributes.

    population: {label: [96] residents by profile} for the synthetic populations.
    Diary shares leave out respondents who did not report income. The last row gives the size
    of each sample (respondents, diary days, or synthetic residents).
    """
    cols, size = {}, {}

    def add(label, shares, n):
        cols[label], size[label] = shares, n

    ident = survey[survey["cbsa"] != "XXXXX"]
    add("travel survey 2017, United States (weighted)", _shares(survey, survey["w"]), len(survey))
    add("travel survey 2017, identified metros (weighted)", _shares(ident, ident["w"]), len(ident))
    local = survey[survey["cbsa"] == str(metro)]
    if len(local):
        add(f"travel survey 2017, metro {metro} (weighted)", _shares(local, local["w"]), len(local))
        add(f"travel survey 2017, metro {metro} (unweighted)", _shares(local), len(local))
    d = diary[diary["inc_missing"] == 0]
    for year in sorted(d["year"].unique()):
        add(f"diary survey {year} (unweighted)", _shares(d[d["year"] == year]), int((d["year"] == year).sum()))
    if survey_2022 is not None:
        add("travel survey 2022, United States (weighted)", _shares(survey_2022, survey_2022["w"]), len(survey_2022))
    for label, by_profile in population.items():
        w = np.asarray(by_profile, dtype=float)
        add(label, {(k, v): float(w[GRID[k].values == v].sum() / w.sum()) for (k, v) in LEVEL_NAMES}, float(w.sum()))
    out = pd.DataFrame(cols)
    out.insert(0, "level", [LEVEL_NAMES[i] for i in out.index])
    out.insert(0, "attribute", [i[0] for i in out.index])
    sizes = pd.DataFrame([{"attribute": "sample size", "level": "respondents, diary days or residents", **size}])
    return pd.concat([out.reset_index(drop=True), sizes], ignore_index=True)


def outcome_by_attribute(survey: pd.DataFrame, survey_2022, diary: pd.DataFrame) -> pd.DataFrame:
    """Mean of the outcome in every level of the six attributes, without adjusting for the others."""
    cols = {"travel survey 2017, per 30 days (weighted)": _means(survey, survey["y"], survey["w"])}
    if survey_2022 is not None:
        cols["travel survey 2022, per 30 days (weighted)"] = _means(survey_2022, survey_2022["y"], survey_2022["w"])
    d = diary[diary["inc_missing"] == 0]
    for year in sorted(d["year"].unique()):
        cols[f"diary survey {year}, per diary day"] = _means(d[d["year"] == year], d.loc[d["year"] == year, "y"])
    out = pd.DataFrame(cols)
    out.insert(0, "level", [LEVEL_NAMES[i] for i in out.index])
    out.insert(0, "attribute", [i[0] for i in out.index])
    return out.reset_index(drop=True)


def category_shares(survey_2022, diary: pd.DataFrame) -> pd.DataFrame:
    """How deliveries split by type in the two surveys that record types.

    In the 2022 travel survey the type questions are skipped for people with no deliveries
    (counted as zero here) and often left blank by people with deliveries. Two shares are
    given: among people who answered the type question, and with blanks counted as zero.
    The truth lies between them.
    """
    rows = []
    names = {"DELIV_GOOD": "goods", "DELIV_FOOD": "prepared food", "DELIV_GROC": "groceries", "DELIV_PERS": "services"}
    if survey_2022 is not None and all(c in survey_2022.columns for c in names):
        w = survey_2022["w"].values
        any_delivery = survey_2022["y"].values > 0
        part = []
        for col, label in names.items():
            v = survey_2022[col].values.astype(float)
            answered = (v >= 0) | (v == -1)                      # -1 = skipped because the person had no deliveries
            value = np.clip(v, 0, None)
            part.append(dict(source="travel survey 2022 (weighted), per 30 days", type=label,
                             respondents_or_days=int(answered.sum()),
                             mean_among_answered=float(np.sum(w[answered] * value[answered]) / w[answered].sum()),
                             mean_blank_as_zero=float(np.sum(w * value) / w.sum()),
                             share_not_answered_among_people_with_deliveries=float(
                                 w[any_delivery & ~answered].sum() / w[any_delivery].sum()),
                             respondents_or_days_with_any=int((v > 0).sum())))
        for key in ("mean_among_answered", "mean_blank_as_zero"):
            total = sum(r[key] for r in part)
            for r in part:
                r[key.replace("mean", "share")] = r[key] / total
        rows += part
    for year in sorted(diary["year"].unique()):
        d = diary[diary["year"] == year]
        total = d[["pkgs", "grocery", "food"]].mean().sum()
        for col, label in (("pkgs", "packages"), ("food", "prepared food"), ("grocery", "groceries")):
            m = float(d[col].mean())
            rows.append(dict(source=f"diary survey {year}, per diary day", type=label, respondents_or_days=len(d),
                             mean_among_answered=m, mean_blank_as_zero=m, share_not_answered_among_people_with_deliveries=0.0,
                             respondents_or_days_with_any=int((d[col] > 0).sum()), share_among_answered=m / total,
                             share_blank_as_zero=m / total))
    return pd.DataFrame(rows)


def profile_support(model, draws, population: dict) -> pd.DataFrame:
    """Profiles grouped by how many national respondents they have."""
    n = model.cells["respondents"].values
    lo, hi = np.quantile(draws.reference, [0.025, 0.975], axis=0)
    rel = (hi - lo) / 2 / np.maximum(model.reference, 1e-9)
    bands = [("none", n == 0), ("1 to 9", (n >= 1) & (n <= 9)), ("10 to 29", (n >= 10) & (n <= 29)),
             ("30 to 99", (n >= 30) & (n <= 99)), ("100 to 999", (n >= 100) & (n <= 999)), ("1,000 or more", n >= 1000)]
    rows = []
    for label, sel in bands:
        row = dict(national_respondents_in_profile=label, profiles=int(sel.sum()),
                   share_of_national_weight=float(model.cells["weight_share"].values[sel].sum()),
                   median_rate_interval_half_width_pct=float(100 * np.median(rel[sel])) if sel.any() else np.nan,
                   how_the_rate_is_set="tree model fitted to all profiles; no respondents of its own" if label == "none"
                   else "tree model fitted to all profiles, weighted by respondents")
        for name, by_profile in population.items():
            w = np.asarray(by_profile, dtype=float)
            row[f"share of {name}"] = float(w[sel].sum() / w.sum())
        rows.append(row)
    return pd.DataFrame(rows)


def contributions(survey: pd.DataFrame, opt, population: dict = None):
    """SHAP values of the reference model: one table by profile, one summary by attribute."""
    w = survey["w"].values * len(survey) / survey["w"].sum()
    W, S = rates.cell_sums(survey["pid"].values, w, survey["y"].values)
    c, base = rates.reference_contributions(W, S, opt.xgb_params, opt.seed)
    by_profile = GRID.copy()
    by_profile["weight_share"] = W / W.sum()
    by_profile["base_value"] = base
    for j, k in enumerate(KEYS):
        by_profile[f"contribution_{k}"] = c[:, j]
    by_profile["rate"] = base + c.sum(axis=1)
    share = W / W.sum()
    rows = []
    for j, k in enumerate(KEYS):
        row = dict(attribute=k, mean_abs_contribution=float(np.sum(share * np.abs(c[:, j]))))
        for v in sorted(GRID[k].unique()):
            sel = GRID[k].values == v
            row[f"mean_contribution_level_{v}"] = float(np.sum(share[sel] * c[sel, j]) / share[sel].sum())
        rows.append(row)
    summary = pd.DataFrame(rows).sort_values("mean_abs_contribution", ascending=False)
    summary["share_of_total_importance"] = summary["mean_abs_contribution"] / summary["mean_abs_contribution"].sum()
    return by_profile, summary


def model_table(survey: pd.DataFrame, survey_2022, diary: pd.DataFrame, model, opt, tract_counts: dict, bundle_records: dict = None) -> pd.DataFrame:
    """One row per model or input: survey, year, sample, weights and role."""
    m = model.metros
    d = diary.groupby("year").size()
    p = opt.xgb_params
    rows = [
        dict(step="Reference rates by profile", data="NHTS public file", year="2017", coverage="United States",
             sample=f"{len(survey):,} persons aged 16 or older in {survey['hh'].nunique():,} households",
             weights="person weights (WTPERFIN), as sample weights",
             method=f"gradient boosted trees (XGBoost), {opt.loss} loss, depth {p['max_depth']}, {p['n_estimators']} trees, "
                    f"learning rate {p['learning_rate']}; settings chosen by cross-validation with households held out together",
             role="rate for each of the 96 profiles, per person per 30 days"),
        dict(step="Metro factor", data="NHTS public file", year="2017", coverage=f"{len(m)} identified metros",
             sample=f"{int(m['respondents'].min()):,} to {int(m['respondents'].max()):,} respondents per metro (median {int(m['respondents'].median()):,})",
             weights="person weights",
             method={"shrunk": "observed over reference-expected deliveries, shrunk toward the average metro (empirical Bayes)",
                     "none": "not applied: reference rates are used in every metro",
                     "raw": "observed over reference-expected deliveries, without shrinkage"}[opt.local_adjustment],
             role="level of each metro relative to the reference; national data set the profile pattern"),
        dict(step="Year ratio", data="PSRC Household Travel Survey", year=", ".join(str(y) for y in d.index),
             coverage="King, Kitsap, Pierce and Snohomish counties",
             sample=", ".join(f"{int(v):,}" for v in d.values) + " person-days with a delivery count"
                    + (" on weekdays surveyed in every year" if opt.diary_weekdays == "common" else ""),
             weights="none; the regression adjusts for the six attributes (survey-weighted values are in year_ratio_sensitivity.csv)",
             method="Poisson regression of deliveries per diary day on the six attributes and survey year",
             role="change since 2017, applied to every profile and metro as a ratio: "
                  + ", ".join(f"{y}: {r:.2f}" for y, r in model.year_ratio.items() if y != BASE_YEAR)),
    ]
    if tract_counts:
        rows.append(dict(step="Synthetic population, margins", data="ACS 5-year tables B15001, B23001, B11005, B19001, B08201, B26001, B01003",
                         year=", ".join(f"{y - 4}-{y}" for y in sorted(tract_counts)), coverage="tracts of the metros run",
                         sample=", ".join(f"{tract_counts[y]:,} tracts ({y})" for y in sorted(tract_counts)),
                         weights="published estimates",
                         method="iterative proportional fitting; age by sex by education jointly, then vehicle, member under 18 and income",
                         role="household residents aged 16 or older by tract and profile"))
        rec = ""
        if bundle_records:
            rec = "; " + ", ".join(f"{int(v):,} person records ({y})" for y, v in sorted(bundle_records.items()))
        rows.append(dict(step="Synthetic population, seed", data="ACS 1-year public use microdata", year=", ".join(str(y) for y in sorted(tract_counts)),
                         coverage="states of each metro", sample="household residents aged 16 or older" + rec, weights="person and household weights",
                         method="joint distribution of the six attributes; residents aged 16+ per household in each household category",
                         role="association between attributes; conversion of household tables to residents"))
    if survey_2022 is not None:
        rows.append(dict(step="Held-out check of the change over time", data="NHTS public file", year="2022", coverage="United States (no metro identifier)",
                         sample=f"{len(survey_2022):,} persons aged 16 or older", weights="person weights",
                         method="observed 2022 profile means against 2017 reference rates", role="not used for fitting"))
    return pd.DataFrame(rows)
