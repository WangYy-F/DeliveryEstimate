"""Everything the manuscript quotes, written from a finished run.

    python make_paper_outputs.py --run results --data /path/to/project --out paper/generated

writes

    numbers.tex       one LaTeX macro per number quoted in the text (\\vMetros, \\vTransferErr, ...)
    numbers.csv       the same values with the file each one comes from
    tab_*.tex         the bodies of the generated tables
    fig*.png          the figures

so the text cannot drift from the results: change an option, run again, compile again.
"""
import json
import os

import numpy as np
import pandas as pd

from . import nhts, psrc
from .config import KEYS

LEVELS = {("age", 0): "Under 65", ("age", 1): "65 or older", ("sex", 0): "Male", ("sex", 1): "Female",
          ("edu", 0): "No bachelor's degree", ("edu", 1): "Bachelor's degree or higher",
          ("car", 0): "No vehicle in household", ("car", 1): "Vehicle in household",
          ("cyc", 0): "No household member under 18", ("cyc", 1): "Household member under 18",
          ("inc", 0): "Income under \\$75,000", ("inc", 1): "Income \\$75,000 to \\$149,999",
          ("inc", 2): "Income \\$150,000 or more"}
ATTRIBUTE = {"age": "Age", "sex": "Sex", "edu": "Education", "car": "Vehicle", "cyc": "Children", "inc": "Household income"}
YEAR_WORD = {2017: "Seventeen", 2019: "Nineteen", 2021: "TwentyOne", 2022: "TwentyTwo"}
# Bronx, Kings, New York, Queens and Richmond counties (state and county codes)
NEW_YORK_CITY_COUNTIES = ("36005", "36047", "36061", "36081", "36085")
# Residential parcels in New York City on an average working day, five working days a week,
# as published by Yang, Landes and Chow (2024), doi:10.1016/j.ijtst.2023.08.002
PUBLISHED_NYC_PARCELS_PER_WORKING_DAY = {2019: 1_357_844, 2021: 1_911_144}
PUBLISHED_NYC_WORKING_DAYS_PER_WEEK = 5


def short(area: str) -> str:
    return area.split(",")[0].split("-")[0]


def c(x) -> str:
    return f"{int(round(float(x))):,}"


def d(x, k=2) -> str:
    return f"{float(x):.{k}f}"


def pct(x, k=0) -> str:
    return f"{100 * float(x):.{k}f}"


class Numbers(dict):
    def put(self, name: str, value, source: str):
        if not name.isalpha():
            raise ValueError(f"macro names take letters only: {name}")
        if name in self:
            raise ValueError(f"defined twice: {name}")
        self[name] = (str(value), source)


def city_totals(tracts: pd.DataFrame, counties=NEW_YORK_CITY_COUNTIES) -> pd.DataFrame:
    """Tracts, residents and estimated deliveries per 30 days, by year, for the tracts of the given counties."""
    city = tracts[tracts["geoid"].astype(str).str[:5].isin(counties)]
    return city.groupby("year").agg(tracts=("geoid", "size"), residents=("residents", "sum"), estimate=("estimate", "sum"))


def _read(run: str, name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(f"{run}/{name}", **kw)


def collect(run: str, data: str) -> Numbers:
    """Every quoted number, formatted as it appears in the text."""
    N = Numbers()
    ev = "evaluation"
    man = json.load(open(f"{run}/run_manifest.json"))
    N.put("Metros", man["metros"], "run_manifest.json")
    N.put("Replicates", c(man["replicates"]), "run_manifest.json")
    N.put("Seed", man["seed"], "run_manifest.json")
    N.put("Version", man["pipeline_version"], "run_manifest.json")

    # ---- tract results
    tr = _read(run, "tracts/tract_estimates.csv", dtype={"geoid": str, "cbsa": str})
    ms = _read(run, "tracts/metro_summary.csv", dtype={"cbsa": str})
    pdg = _read(run, "tracts/population_diagnostics.csv")
    for year, g in ms.groupby("year"):
        y = YEAR_WORD[year]
        N.put(f"Tracts{y}", c(g["tracts"].sum()), "tracts/metro_summary.csv")
        N.put(f"Residents{y}", d(g["residents"].sum() / 1e6, 1), "tracts/metro_summary.csv")
        N.put(f"Total{y}", c(g["estimate"].sum() / 1e6), "tracts/metro_summary.csv")
        N.put(f"PerRes{y}", d(g["estimate"].sum() / g["residents"].sum()), "tracts/metro_summary.csv")
        N.put(f"PerResMin{y}", d(g["per_resident"].min()), "tracts/metro_summary.csv")
        N.put(f"PerResMax{y}", d(g["per_resident"].max()), "tracts/metro_summary.csv")
    N.put("TractYears", c(len(tr)), "tracts/tract_estimates.csv")
    big = tr[tr["residents"] >= 100]
    N.put("IntervalHalfWidth", d(100 * np.median((big["upper"] - big["lower"]) / (2 * big["estimate"])), 0), "tracts/tract_estimates.csv")
    N.put("TractYearsNoResidents", c((tr["residents"] <= 0).sum()), "tracts/tract_estimates.csv")
    if "group_quarters_share" in tr:
        N.put("TractYearsGroupQuarters", c((tr["group_quarters_share"] > 0.10).sum()), "tracts/tract_estimates.csv")
    N.put("SweepsMin", int(pdg["sweeps"].min()), "tracts/population_diagnostics.csv")
    N.put("SweepsMax", int(pdg["sweeps"].max()), "tracts/population_diagnostics.csv")
    N.put("RoundingMedian", d(ms["rounding_median_abs_change_pct"].median()), "tracts/metro_summary.csv")
    N.put("RoundingMax", d(ms["rounding_p99_abs_change_pct"].max(), 1), "tracts/metro_summary.csv")
    N.put("PatternTwoRank", d(ms["pattern_2022_spearman_per_resident"].median(), 3), "tracts/metro_summary.csv")
    N.put("PatternTwoRankMin", d(ms["pattern_2022_spearman_per_resident"].min(), 3), "tracts/metro_summary.csv")
    N.put("PatternTwoOverlap", pct(ms["pattern_2022_top_decile_overlap"].median()), "tracts/metro_summary.csv")
    sea = ms[ms["cbsa"] == psrc.METRO]
    for year, g in sea.groupby("year"):
        N.put(f"SeattleTracts{YEAR_WORD[year]}", c(g["tracts"].iloc[0]), "tracts/metro_summary.csv")
        N.put(f"SeattlePerRes{YEAR_WORD[year]}", d(g["per_resident"].iloc[0]), "tracts/metro_summary.csv")

    # ---- census inputs
    mt = _read(run, "evaluation/model_table.csv")
    import re
    for text in mt["sample"]:
        for count, year in re.findall(r"([\d,]+) person records \((\d{4})\)", str(text)):
            N.put(f"PumsRecords{YEAR_WORD[int(year)]}", count, "evaluation/model_table.csv")
    N.put("MisfitBound", "10^{-9}" if pdg["worst_misfit"].max() < 1e-9 else f"{pdg['worst_misfit'].max():.1e}", "tracts/population_diagnostics.csv")

    # ---- surveys (raw files)
    s17 = nhts.load_2017(data)
    w = s17["w"].values
    N.put("NhtsPersons", c(len(s17)), "Data/NHTS_person.csv")
    N.put("NhtsHouseholds", c(s17["hh"].nunique()), "Data/NHTS_person.csv")
    in_metro = s17["cbsa"] != "XXXXX"
    N.put("NhtsMetroPersons", c(in_metro.sum()), "Data/NHTS_person.csv")
    N.put("NhtsMean", d(np.sum(w * s17["y"]) / w.sum()), "Data/NHTS_person.csv")
    N.put("NhtsZeroShare", pct(np.sum(w * (s17["y"] == 0)) / w.sum()), "Data/NHTS_person.csv")
    N.put("NhtsZeroShareUnweighted", pct((s17["y"] == 0).mean()), "Data/NHTS_person.csv")
    N.put("NhtsMaxCount", c(s17["y"].max()), "Data/NHTS_person.csv")
    seattle = s17[s17["cbsa"] == psrc.METRO]
    N.put("SeattleRespondents", c(len(seattle)), "Data/NHTS_person.csv")
    N.put("SeattleHouseholds", c(seattle["hh"].nunique()), "Data/NHTS_person.csv")
    N.put("ChildShareUnweighted", pct(s17["cyc"].mean()), "Data/NHTS_person.csv")
    N.put("ChildShareWeighted", pct(np.sum(w * s17["cyc"]) / w.sum()), "Data/NHTS_person.csv")
    if os.path.exists(f"{data}/Validation/NHTS_Person_2022.csv"):
        s22 = nhts.load_2022(data)
        w2 = s22["w"].values
        N.put("NhtsTwoPersons", c(len(s22)), "Validation/NHTS_Person_2022.csv")
        N.put("NhtsTwoHouseholds", c(s22["hh"].nunique()), "Validation/NHTS_Person_2022.csv")
        N.put("NhtsTwoMean", d(np.sum(w2 * s22["y"]) / w2.sum()), "Validation/NHTS_Person_2022.csv")
        N.put("NhtsTwoZeroShare", pct(np.sum(w2 * (s22["y"] == 0)) / w2.sum()), "Validation/NHTS_Person_2022.csv")

    # ---- rates
    mf = _read(run, "rates/metro_factors.csv", dtype={"cbsa": str})
    N.put("MetroRespMin", c(mf["respondents"].min()), "rates/metro_factors.csv")
    N.put("MetroRespMax", c(mf["respondents"].max()), "rates/metro_factors.csv")
    N.put("MetroRespMedian", c(int(mf["respondents"].median())), "rates/metro_factors.csv")
    N.put("MetrosUnderThreeHundred", int((mf["respondents"] < 300).sum()), "rates/metro_factors.csv")
    N.put("MetrosAtLeastThreeHundred", int((mf["respondents"] >= 300).sum()), "rates/metro_factors.csv")
    N.put("MetrosUnderThousand", int((mf["respondents"] < 1000).sum()), "rates/metro_factors.csv")
    N.put("FactorMin", d(mf["factor"].min()), "rates/metro_factors.csv")
    N.put("FactorMax", d(mf["factor"].max()), "rates/metro_factors.csv")
    N.put("WeightMin", d(mf["weight_on_local"].min()), "rates/metro_factors.csv")
    N.put("WeightMax", d(mf["weight_on_local"].max()), "rates/metro_factors.csv")
    N.put("WeightMedian", d(mf["weight_on_local"].median()), "rates/metro_factors.csv")
    N.put("SeattleFactor", d(mf.set_index("cbsa").loc[psrc.METRO, "factor"]), "rates/metro_factors.csv")
    N.put("SeattleWeight", d(mf.set_index("cbsa").loc[psrc.METRO, "weight_on_local"]), "rates/metro_factors.csv")
    # what the two alternatives to the shrunk factor would do to a metro's total
    none = 100 * (1 / mf["factor"] - 1)
    raw = 100 * (mf["ratio"] / mf["factor"] - 1)
    N.put("ChoiceNoneMin", d(none.min(), 0), "rates/metro_factors.csv")
    N.put("ChoiceNoneMax", d(none.max(), 0), "rates/metro_factors.csv")
    N.put("ChoiceRawMin", d(raw.min(), 0), "rates/metro_factors.csv")
    N.put("ChoiceRawMax", d(raw.max(), 0), "rates/metro_factors.csv")
    fs = _read(run, "rates/factor_summary.csv").set_index("quantity")["value"]
    N.put("FactorMean", d(fs["average factor of identified metros"]), "rates/factor_summary.csv")
    N.put("FactorSd", d(fs["between-metro sd of the factor"], 3), "rates/factor_summary.csv")
    N.put("RestFactor", d(fs["ratio for respondents outside identified metros"]), "rates/factor_summary.csv")
    rr = _read(run, "rates/reference_rates.csv")
    N.put("RefMin", d(rr["reference"].min()), "rates/reference_rates.csv")
    N.put("RefMax", d(rr["reference"].max()), "rates/reference_rates.csv")
    yr = _read(run, "rates/year_ratios.csv").set_index("year")
    for year in (2019, 2021):
        y = YEAR_WORD[year]
        N.put(f"Ratio{y}", d(yr.loc[year, "ratio"]), "rates/year_ratios.csv")
        N.put(f"Ratio{y}Low", d(yr.loc[year, "lower"]), "rates/year_ratios.csv")
        N.put(f"Ratio{y}High", d(yr.loc[year, "upper"]), "rates/year_ratios.csv")
    ys = _read(run, f"{ev}/year_ratio_sensitivity.csv")
    for key, word in (("all surveyed weekdays", "AllDays"), ("no adjustment for respondent mix", "NoAdjust"),
                      ("survey weights, adjusted for respondent mix", "Weighted")):
        r = ys[ys["variant"] == key].iloc[0]
        N.put(f"Ratio{word}Nineteen", d(r["ratio_2019"]), f"{ev}/year_ratio_sensitivity.csv")
        N.put(f"Ratio{word}TwentyOne", d(r["ratio_2021"]), f"{ev}/year_ratio_sensitivity.csv")
        if word == "Weighted":
            N.put("RatioWeightedEffective", c(r["effective_days"]), f"{ev}/year_ratio_sensitivity.csv")
            N.put("RatioWeightedTwentyOneLow", d(r["lower_2021"]), f"{ev}/year_ratio_sensitivity.csv")
            N.put("RatioWeightedTwentyOneHigh", d(r["upper_2021"]), f"{ev}/year_ratio_sensitivity.csv")
    used = ys.iloc[0]
    N.put("ChoiceAllDays", d(100 * (ys.iloc[1]["ratio_2021"] / used["ratio_2021"] - 1), 1), f"{ev}/year_ratio_sensitivity.csv")
    N.put("ChoiceWeighted", d(100 * (ys.iloc[3]["ratio_2021"] / used["ratio_2021"] - 1), 0), f"{ev}/year_ratio_sensitivity.csv")

    # ---- diary survey
    dy = _read(run, f"{ev}/diary_by_year.csv").set_index("year")
    N.put("DiaryDays", c(dy["respondent_days"].sum()), f"{ev}/diary_by_year.csv")
    for year in dy.index:
        y = YEAR_WORD[year]
        N.put(f"DiaryDays{y}", c(dy.loc[year, "respondent_days"]), f"{ev}/diary_by_year.csv")
        N.put(f"DiaryMean{y}", d(dy.loc[year, "mean_total"], 3), f"{ev}/diary_by_year.csv")
        N.put(f"DiaryPkgDays{y}", c(dy.loc[year, "days_with_pkgs"]), f"{ev}/diary_by_year.csv")
        N.put(f"DiaryGroceryDays{y}", c(dy.loc[year, "days_with_grocery"]), f"{ev}/diary_by_year.csv")
        N.put(f"DiaryFoodDays{y}", c(dy.loc[year, "days_with_food"]), f"{ev}/diary_by_year.csv")
        first, last = pd.Timestamp(dy.loc[year, "first_diary_date"]), pd.Timestamp(dy.loc[year, "last_diary_date"])
        N.put(f"DiaryDates{y}", f"{first:%B} {first.day} to {last:%B} {last.day}", f"{ev}/diary_by_year.csv")
    N.put("DiaryCategoryDaysMin", c(dy[["days_with_grocery", "days_with_food"]].min().min()), f"{ev}/diary_by_year.csv")
    N.put("DiaryCategoryDaysMax", c(dy[["days_with_grocery", "days_with_food"]].max().max()), f"{ev}/diary_by_year.csv")

    # ---- held-out accuracy
    cv = _read(run, f"{ev}/cv_reference_models.csv").set_index("model")
    for key, word in (("XGBoost (used)", "Xgb"), ("Linear regression", "Linear"), ("Poisson regression", "Poisson"),
                      ("Random forest", "Forest"), ("Profile averages", "Cells"), ("Naive baseline (one rate for everyone)", "Naive")):
        N.put(f"CvRsq{word}", d(cv.loc[key, "r2"], 3), f"{ev}/cv_reference_models.csv")
        N.put(f"CvMse{word}", d(cv.loc[key, "mse"]), f"{ev}/cv_reference_models.csv")
    N.put("CvRsqXgbPct", d(100 * cv.loc["XGBoost (used)", "r2"], 1), f"{ev}/cv_reference_models.csv")
    N.put("ProfileRmse", d(cv.loc["XGBoost (used)", "profile_rmse"]), f"{ev}/cv_reference_models.csv")
    N.put("ProfileRmseNaive", d(cv.loc["Naive baseline (one rate for everyone)", "profile_rmse"]), f"{ev}/cv_reference_models.csv")
    N.put("ProfileFloor", d(cv.loc["XGBoost (used)", "profile_noise_floor"]), f"{ev}/cv_reference_models.csv")
    lc = _read(run, f"{ev}/cv_local_adjustment.csv").set_index("scheme")
    for key, word in (("shrunk metro factor", "Shrunk"), ("reference only", "Reference"), ("raw metro ratio", "Raw"),
                      ("local profile means only", "Cells")):
        N.put(f"LocalMse{word}", d(lc.loc[key, "person_mse"]), f"{ev}/cv_local_adjustment.csv")

    tf = _read(run, f"{ev}/transfer_leave_one_metro_out.csv", dtype={"cbsa": str})
    large = tf[tf["respondents"] >= 300]
    N.put("TransferErr", d(large["error_pct"].abs().mean(), 1), f"{ev}/transfer_leave_one_metro_out.csv")
    N.put("TransferFlat", d(large["flat_error_pct"].abs().mean(), 1), f"{ev}/transfer_leave_one_metro_out.csv")
    N.put("TransferErrAll", d(tf["error_pct"].abs().mean(), 1), f"{ev}/transfer_leave_one_metro_out.csv")
    N.put("TransferFlatAll", d(tf["flat_error_pct"].abs().mean(), 1), f"{ev}/transfer_leave_one_metro_out.csv")
    N.put("TransferCovered", int(tf["covered"].sum()), f"{ev}/transfer_leave_one_metro_out.csv")
    N.put("TransferWithinTen", pct((large["error_pct"].abs() <= 10).mean()), f"{ev}/transfer_leave_one_metro_out.csv")
    N.put("TransferWithinFifteen", pct((large["error_pct"].abs() <= 15).mean()), f"{ev}/transfer_leave_one_metro_out.csv")
    N.put("TransferSeattleLevel", d(large["seattle_level_error_pct"].abs().mean(), 1), f"{ev}/transfer_leave_one_metro_out.csv")
    rho = tf["profile_spearman"].dropna()
    N.put("TransferProfileRho", d(rho.median()), f"{ev}/transfer_leave_one_metro_out.csv")
    N.put("TransferProfileMetros", len(rho), f"{ev}/transfer_leave_one_metro_out.csv")
    names = ms.drop_duplicates("cbsa").set_index("cbsa")["area"].map(short)
    worst = large.reindex(large["error_pct"].abs().sort_values(ascending=False).index).head(6)
    N.put("TransferMisses", ", ".join(f"{names[r.cbsa]} ({'$+$' if r.error_pct > 0 else '$-$'}{abs(r.error_pct):.0f}\\%)"
                                       for r in worst.itertuples()), f"{ev}/transfer_leave_one_metro_out.csv")
    missed = tf[~tf["covered"]]
    N.put("TransferNotCovered", " and ".join(f"{names[r.cbsa]} ({r.respondents:,} respondents)" for r in missed.itertuples()),
          f"{ev}/transfer_leave_one_metro_out.csv")

    cu = _read(run, f"{ev}/local_data_learning_curve.csv")
    N.put("CurveMetros", int(cu["metros"].iloc[0]), f"{ev}/local_data_learning_curve.csv")
    N.put("CurveFloor", d(cu["noise_floor_pct_full_sample"].iloc[0], 1), f"{ev}/local_data_learning_curve.csv")
    words = {0: "Zero", 100: "Hundred", 250: "TwoFifty", 500: "FiveHundred", 1000: "Thousand", 2000: "TwoThousand"}
    for r in cu.itertuples():
        if r.local_respondents in words and not (r.local_respondents == 0 and r.estimator == "raw"):
            N.put(f"Curve{r.estimator.capitalize()}{words[r.local_respondents]}", d(r.rmse_pct, 1), f"{ev}/local_data_learning_curve.csv")

    if os.path.exists(f"{run}/{ev}/temporal_2022_summary.csv"):
        t2 = _read(run, f"{ev}/temporal_2022_summary.csv").iloc[0]
        src = f"{ev}/temporal_2022_summary.csv"
        N.put("GrowthTwo", d(t2["growth_same_mix"]), src)
        N.put("GrowthTwoLow", d(t2["growth_lower"]), src)
        N.put("GrowthTwoHigh", d(t2["growth_upper"]), src)
        N.put("GrowthTwoUnadjusted", d(t2["growth_unadjusted"]), src)
        N.put("TwoProfiles", int(t2["profiles_compared"]), src)
        N.put("TwoRho", d(t2["profile_spearman"]), src)
        N.put("TwoCorr", d(t2["profile_weighted_corr"]), src)
        N.put("TwoRmse", d(t2["profile_rmse"]), src)
        N.put("TwoFloor", d(t2["profile_noise_floor"]), src)
        N.put("TwoFlat", d(t2["profile_rmse_flat"]), src)
        ga = _read(run, f"{ev}/temporal_2022_growth_by_attribute.csv").set_index(["attribute", "level"])["growth"]
        for key, word in ((("age", 0), "UnderSixtyFive"), (("age", 1), "Senior"), (("edu", 0), "NoDegree"), (("edu", 1), "Degree"),
                          (("inc", 0), "LowIncome"), (("inc", 1), "MidIncome"), (("inc", 2), "HighIncome")):
            N.put(f"Growth{word}", d(ga[key]), f"{ev}/temporal_2022_growth_by_attribute.csv")

    # ---- diary survey against travel survey
    lit = _read(run, f"{ev}/diary_consistency_manuscript_test.csv").set_index("min_respondents_per_profile")
    src = f"{ev}/diary_consistency_manuscript_test.csv"
    r1 = lit.loc[1]
    N.put("ConsDiaryDays", c(r1["diary_days_2017"]), src)
    N.put("ConsProfilesDiary", int(r1["profiles_in_diary"]), src)
    N.put("ConsProfilesSurvey", int(r1["profiles_in_survey"]), src)
    N.put("ConsProfilesBoth", int(r1["profiles_in_both"]), src)
    N.put("ConsRho", d(r1["spearman_rho"]), src)
    N.put("ConsRhoP", d(r1["spearman_p"], 3), src)
    N.put("ConsTau", d(r1["kendall_tau"]), src)
    N.put("ConsTauP", d(r1["kendall_p"], 3), src)
    N.put("ConsMeanRank", d(r1["mean_abs_rank_difference"], 1), src)
    N.put("ConsMedianRank", d(r1["median_abs_rank_difference"], 1), src)
    N.put("ConsMse", d(r1["rank_mse"], 1), src)
    N.put("ConsThreshold", d(r1["rank_mse_5th_percentile_of_random"], 1), src)
    N.put("ConsP", d(r1["rank_mse_permutation_p"], 3), src)
    for k, word in ((5, "Five"), (10, "Ten")):
        N.put(f"ConsProfiles{word}", int(lit.loc[k, "profiles_in_both"]), src)
        N.put(f"ConsRho{word}", d(lit.loc[k, "spearman_rho"]), src)
    cs = _read(run, f"{ev}/diary_consistency_summary.csv").iloc[0]
    N.put("ConsPooledProfiles", int(cs["profiles_compared"]), f"{ev}/diary_consistency_summary.csv")
    N.put("ConsPooledRho", d(cs["spearman"]), f"{ev}/diary_consistency_summary.csv")
    N.put("ConsLevelRatio", d(cs["level_ratio_diary30_to_survey"], 1), f"{ev}/diary_consistency_summary.csv")

    # ---- ranking against residents
    rk = _read(run, f"{ev}/ranking_vs_residents.csv")
    src = f"{ev}/ranking_vs_residents.csv"
    for year, g in rk.groupby("year"):
        y = YEAR_WORD[year]
        N.put(f"RankRho{y}", d(g["spearman_total_vs_residents"].median()), src)
        N.put(f"RankRhoMin{y}", d(g["spearman_total_vs_residents"].min()), src)
        N.put(f"RankRhoMax{y}", d(g["spearman_total_vs_residents"].max()), src)
        N.put(f"RankOverlap{y}", pct(g["top_decile_overlap"].median()), src)
        N.put(f"RankOverlapMin{y}", pct(g["top_decile_overlap"].min()), src)
        N.put(f"RankOverlapMax{y}", pct(g["top_decile_overlap"].max()), src)
        N.put(f"RankChange{y}", pct(1 - g["top_decile_overlap"].median()), src)
        N.put(f"RankSpread{y}", d(g["p90_over_p10"].median()), src)
        N.put(f"RankMove{y}", pct(g["share_moving_a_decile_or_more"].median()), src)

    # ---- support behind the profile rates
    ps = _read(run, f"{ev}/profile_support.csv")
    src = f"{ev}/profile_support.csv"
    band = ps.set_index("national_respondents_in_profile")
    thin = ["none", "1 to 9", "10 to 29"]
    N.put("SupportNone", int(band.loc["none", "profiles"]), src)
    N.put("SupportThin", int(band.loc[["1 to 9", "10 to 29"], "profiles"].sum()), src)
    N.put("SupportThirty", int(band.loc[["30 to 99", "100 to 999", "1,000 or more"], "profiles"].sum()), src)
    for year in (2019, 2021):
        col = f"share of synthetic population {year}, all metros run"
        if col in band:
            N.put(f"SupportThinShare{YEAR_WORD[year]}", pct(band.loc[thin, col].sum(), 1), src)
            N.put(f"SupportLargeShare{YEAR_WORD[year]}", pct(band.loc["1,000 or more", col]), src)
            N.put(f"SupportNoneShare{YEAR_WORD[year]}", pct(band.loc["none", col], 2), src)
    N.put("SupportNoneHalfWidth", d(band.loc["none", "median_rate_interval_half_width_pct"], 0), src)
    N.put("SupportThinMaxShare", pct(ms["share_of_residents_in_thin_profiles"].max(), 1), "tracts/metro_summary.csv")

    # ---- attributes
    sh = _read(run, f"{ev}/shap_summary.csv").set_index("attribute")["share_of_total_importance"]
    for a in KEYS:
        N.put(f"Shap{a.capitalize()}", pct(sh[a]), f"{ev}/shap_summary.csv")
    fe = _read(run, f"{ev}/feature_effects.csv").set_index(["attribute", "level"])
    words = {("age", 0): "UnderSixtyFive", ("age", 1): "Senior", ("sex", 0): "Male", ("sex", 1): "Female", ("edu", 0): "NoDegree",
             ("edu", 1): "Degree", ("car", 0): "NoVehicle", ("car", 1): "Vehicle", ("cyc", 0): "NoChild", ("cyc", 1): "Child",
             ("inc", 0): "LowIncome", ("inc", 1): "MidIncome", ("inc", 2): "HighIncome"}
    for key, word in words.items():
        N.put(f"Rate{word}", d(fe.loc[key, "rate_other_attributes_at_national_mix"]), f"{ev}/feature_effects.csv")
    N.put("ChildEffect", d(100 * (fe.loc[("cyc", 1), "ratio_to_first_level"] - 1), 0), f"{ev}/feature_effects.csv")
    oa = _read(run, f"{ev}/outcome_by_attribute.csv").set_index(["attribute", "level"])
    col = "travel survey 2017, per 30 days (weighted)"
    N.put("RawChild", d(oa.loc[("cyc", "member under 18"), col]), f"{ev}/outcome_by_attribute.csv")
    N.put("RawNoChild", d(oa.loc[("cyc", "no member under 18"), col]), f"{ev}/outcome_by_attribute.csv")
    cd = _read(run, f"{ev}/covariate_distributions.csv").set_index(["attribute", "level"])
    src = f"{ev}/covariate_distributions.csv"
    N.put("DegreeDiarySeventeen", pct(cd.loc[("edu", "bachelor's degree or higher"), "diary survey 2017 (unweighted)"]), src)
    if "synthetic population 2019, metro 42660" in cd:
        N.put("DegreeSeattlePopulation", pct(cd.loc[("edu", "bachelor's degree or higher"), "synthetic population 2019, metro 42660"]), src)

    # ---- delivery types
    cat = _read(run, f"{ev}/category_shares.csv")
    src = f"{ev}/category_shares.csv"
    t22 = cat[cat["source"].str.startswith("travel survey 2022")].set_index("type")
    for key, word in (("goods", "Goods"), ("prepared food", "Food"), ("groceries", "Grocery"), ("services", "Service")):
        if key in t22.index:
            a, b = sorted([t22.loc[key, "share_among_answered"], t22.loc[key, "share_blank_as_zero"]])
            N.put(f"Cat{word}Low", pct(a), src)
            N.put(f"Cat{word}High", pct(b), src)
            N.put(f"Cat{word}Blank", pct(t22.loc[key, "share_not_answered_among_people_with_deliveries"]), src)
    for year in (2017, 2021):
        g = cat[cat["source"] == f"diary survey {year}, per diary day"].set_index("type")["share_among_answered"]
        for key, word in (("packages", "Packages"), ("prepared food", "Food"), ("groceries", "Grocery")):
            N.put(f"Diary{word}Share{YEAR_WORD[year]}", pct(g[key]), src)

    # ---- screening example
    if os.path.exists(f"{run}/{ev}/example_tracts.csv"):
        ex = _read(run, f"{ev}/example_tracts.csv")
        src = f"{ev}/example_tracts.csv"
        both = ex[ex["tract"] == "combined"].iloc[0]
        N.put("NyResidents", c(both["residents"]), src)
        N.put("NyEstimate", c(both["estimate"]), src)
        N.put("NyLower", c(both["lower"]), src)
        N.put("NyUpper", c(both["upper"]), src)
        N.put("NyPerRes", d(both["per_resident"], 1), src)
        N.put("NyMetroPerRes", d(both["metro_per_resident"], 1), src)
        N.put("NyRatioPct", d(100 * (both["per_resident"] / both["metro_per_resident"] - 1), 0), src)
        N.put("NyPerWeek", d(both["per_resident"] * 7 / 30, 1), src)
        N.put("NyPerDay", c(round(both["estimate"] / 30, -2)), src)
        N.put("NyPerDayLow", c(round(both["lower"] / 30, -2)), src)
        N.put("NyPerDayHigh", c(round(both["upper"] / 30, -2)), src)
        N.put("NyTracts", c(both["tracts_ranked"]), src)
        N.put("NyOldLow", c(both["old_lower"]), src)
        N.put("NyOldHigh", c(both["old_upper"]), src)
        for r in ex[ex["tract"] != "combined"].itertuples():
            word = "A" if "Tract 165" in r.tract else "B"
            N.put(f"NyRankTotal{word}", c(r.rank_by_total), src)
            N.put(f"NyRankResidents{word}", c(r.rank_by_residents), src)
            N.put(f"NyPerRes{word}", d(r.per_resident, 1), src)
            N.put(f"NyResidents{word}", c(r.residents), src)
            N.put(f"NyEstimate{word}", c(r.estimate), src)
            N.put(f"NyLower{word}", c(r.lower), src)
            N.put(f"NyUpper{word}", c(r.upper), src)
        # two profiles in the example area, as a resident-profile illustration
        cbsa = ms[ms["area"] == both["area"]]["cbsa"].iloc[0]
        level = float(mf.set_index("cbsa").loc[cbsa, "factor"]) * float(yr.loc[int(both["year"]), "ratio"])
        ref = rr.set_index(["age", "sex", "edu", "car", "cyc", "inc"])["reference"]
        N.put("NyProfileHigh", d(ref[(0, 1, 1, 0, 0, 2)] * level, 1), "rates/reference_rates.csv")
        N.put("NyProfileLow", d(ref[(1, 1, 1, 0, 0, 0)] * level, 1), "rates/reference_rates.csv")
        sl = _read(run, f"{ev}/example_shortlist.csv")
        on = sl[sl["on_estimate_shortlist"]]
        N.put("NyShortlist", len(on), f"{ev}/example_shortlist.csv")
        N.put("NyShortBoth", int(on["on_population_shortlist"].sum()), f"{ev}/example_shortlist.csv")
        N.put("NyShortMissed", int((~on["on_population_shortlist"]).sum()), f"{ev}/example_shortlist.csv")
        ny = rk[(rk["area"] == both["area"]) & (rk["year"] == both["year"])].iloc[0]
        N.put("NyRankRho", d(ny["spearman_total_vs_residents"]), f"{ev}/ranking_vs_residents.csv")
        N.put("NyRankOverlap", pct(ny["top_decile_overlap"]), f"{ev}/ranking_vs_residents.csv")

    # ---- earlier results
    if os.path.exists(f"{run}/{ev}/old_vs_new.csv"):
        ov = _read(run, f"{ev}/old_vs_new.csv")
        for year, g in ov.groupby("year"):
            y = YEAR_WORD[year]
            N.put(f"OldNewTotal{y}", d(g["new_total"].sum() / g["old_total"].sum()), f"{ev}/old_vs_new.csv")
            N.put(f"OldNewRank{y}", d(g["spearman_totals"].median()), f"{ev}/old_vs_new.csv")
        N.put("OldNewMetros", ov["area"].nunique(), f"{ev}/old_vs_new.csv")

    # ---- checks against outside observations
    if os.path.exists(f"{run}/{ev}/diary_by_home_puma_summary.csv"):
        pv = _read(run, f"{ev}/diary_by_home_puma_summary.csv")
        src = f"{ev}/diary_by_home_puma_summary.csv"
        for r, word in zip(pv.itertuples(), ("Plain", "Weighted", "Profile")):
            if word == "Plain":
                N.put("PumaCount", int(r.pumas), src)
                N.put("PumaDays", c(r.diary_days), src)
                N.put("PumaSpread", d(r.predicted_p90_over_p10), src)
                N.put("PumaTopBottomEstimated", d(r.predicted_top_vs_bottom_third), src)
            N.put(f"PumaSlope{word}", d(r.slope), src)
            N.put(f"PumaSlope{word}Low", d(r.slope_low), src)
            N.put(f"PumaSlope{word}High", d(r.slope_high), src)
            N.put(f"PumaCorr{word}", d(r.correlation), src)
            N.put(f"PumaCeiling{word}", d(r.correlation_ceiling), src)
            N.put(f"PumaSignal{word}", pct(r.share_of_observed_spread_that_is_signal), src)
            if word == "Plain":
                N.put("PumaNoiseShare", pct(1 - r.share_of_observed_spread_that_is_signal), src)
            N.put(f"PumaTopBottom{word}", d(r.observed_top_vs_bottom_third), src)
            N.put(f"PumaTopBottom{word}Low", d(r.observed_top_vs_bottom_low), src)
            N.put(f"PumaTopBottom{word}High", d(r.observed_top_vs_bottom_high), src)
            N.put(f"PumaPositive{word}", pct(r.share_of_replicates_with_positive_slope, 1), src)
            if word == "Profile":
                N.put("PumaTopBottomProfile" + "Expected", d(r.predicted_top_vs_bottom_third), src)
    if os.path.exists(f"{run}/{ev}/home_tract_class_residuals.csv"):
        tt = _read(run, f"{ev}/home_tract_class_residuals.csv")
        src = f"{ev}/home_tract_class_residuals.csv"
        a = tt[(tt["sample"] == "all respondents")]
        dens = a[a["variable"] == "popden"].sort_values("value")
        top, rest = dens.iloc[-1], dens.iloc[:-1]
        N.put("DensityTopClass", c(top["value"]), src)
        N.put("DensityTopRatio", d(top["observed_over_expected"]), src)
        N.put("DensityTopLow", d(top["low"]), src)
        N.put("DensityTopHigh", d(top["high"]), src)
        N.put("DensityTopPct", d(100 * (top["observed_over_expected"] - 1), 0), src)
        # how far the model falls short of what respondents of the densest class report
        N.put("DensityTopShortfall", d(100 * (1 - 1 / top["observed_over_expected"]), 0), src)
        N.put("DensityTopShare", pct(top["weight_share"]), src)
        N.put("DensityTopRespondents", c(top["respondents"]), src)
        N.put("DensityRestMin", d(rest["observed_over_expected"].min()), src)
        N.put("DensityRestMax", d(rest["observed_over_expected"].max()), src)
        rent = a[a["variable"] == "renter"]
        N.put("RenterMin", d(rent["observed_over_expected"].min()), src)
        N.put("RenterMax", d(rent["observed_over_expected"].max()), src)
        urb = a[a["variable"] == "urban"].set_index("value")["observed_over_expected"]
        N.put("UrbanRatio", d(urb[1]), src)
        N.put("RuralRatio", d(urb[2]), src)
    if os.path.exists(f"{run}/{ev}/cv_with_home_tract_classes.csv"):
        cc = _read(run, f"{ev}/cv_with_home_tract_classes.csv")
        src = f"{ev}/cv_with_home_tract_classes.csv"
        N.put("ClassRsqSix", d(cc["r2"].iloc[0], 3), src)
        N.put("ClassRsqDensity", d(cc["r2"].iloc[1], 3), src)
        N.put("ClassRsqAll", d(cc["r2"].iloc[2], 3), src)

    # ---- a city total to set beside a published one (New York City = its five counties)
    if os.path.exists(f"{run}/tracts/tract_estimates.csv"):
        src = "tracts/tract_estimates.csv"
        te = _read(run, src, dtype={"geoid": str}, usecols=["year", "geoid", "residents", "estimate"])
        for year, g in city_totals(te).iterrows():
            y = YEAR_WORD[year]
            N.put(f"NycTracts{y}", c(g["tracts"]), src)
            N.put(f"NycResidents{y}", d(g["residents"] / 1e6), src)
            N.put(f"NycDaily{y}", d(g["estimate"] / 30 / 1e6), src)
            N.put(f"NycPerRes{y}", d(g["estimate"] / g["residents"], 1), src)
            weekly = g["estimate"] / 30 * 7
            N.put(f"NycWeekly{y}", d(weekly / 1e6, 1), src)
            if year in PUBLISHED_NYC_PARCELS_PER_WORKING_DAY:
                published = PUBLISHED_NYC_PARCELS_PER_WORKING_DAY[year] * PUBLISHED_NYC_WORKING_DAYS_PER_WEEK
                N.put(f"NycPublishedDaily{y}", d(PUBLISHED_NYC_PARCELS_PER_WORKING_DAY[year] / 1e6), "Yang et al. (2024)")
                N.put(f"NycPublishedWeekly{y}", d(published / 1e6, 1), "Yang et al. (2024), five working days")
                N.put(f"NycRatio{y}", d(weekly / published), src + " and Yang et al. (2024)")
    return N


def write_numbers(numbers: Numbers, folder: str) -> None:
    with open(f"{folder}/numbers.tex", "w") as f:
        f.write("% Written by the pipeline (dp/paper.py). Do not edit: run the pipeline again instead.\n")
        for name, (value, source) in numbers.items():
            f.write(f"\\newcommand{{\\v{name}}}{{{value}}}% {source}\n")
    pd.DataFrame([(f"\\v{k}", v[0], v[1]) for k, v in numbers.items()], columns=["macro", "value", "source"]
                 ).to_csv(f"{folder}/numbers.csv", index=False)


# ---------------------------------------------------------------- tables

def _tabular(path: str, spec: str, header: list, rows: list, group_after: set = (), pre: list = ()) -> None:
    lines = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", *pre, " & ".join(header) + " \\\\", "\\midrule"]
    for i, r in enumerate(rows):
        lines.append(" & ".join(str(x) for x in r) + " \\\\")
        if i in group_after:
            lines.append("\\addlinespace")
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open(path, "w") as f:
        f.write("% Written by the pipeline (dp/paper.py)\n" + "\n".join(lines) + "\n")


def tables(run: str, out: str) -> None:
    ev = f"{run}/evaluation"
    cv = pd.read_csv(f"{ev}/cv_reference_models.csv")
    label = {"Naive baseline (one rate for everyone)": "One rate for everyone", "Gradient boosting (scikit-learn)": "Gradient boosting",
             "XGBoost (used)": "XGBoost (used)", "Profile averages": "Profile averages (96-cell table)"}
    _tabular(f"{out}/tab_cv.tex", "lrrrr", ["Model", "MSE", "MAE", "$R^2$", "Profile RMSE"],
             [[label.get(r.model, r.model), d(r.mse), d(r.mae), d(r.r2, 3), d(r.profile_rmse)] for r in cv.itertuples()])

    lit = pd.read_csv(f"{ev}/diary_consistency_manuscript_test.csv")
    _tabular(f"{out}/tab_consistency.tex", "rrrrrrrr",
             ["Min.\\ per profile", "Profiles", "Spearman $\\rho$", "$p$", "Kendall $\\tau$", "Rank MSE", "5th pct.\\ random", "Perm.\\ $p$"],
             [[int(r.min_respondents_per_profile), int(r.profiles_in_both), d(r.spearman_rho), d(r.spearman_p, 3), d(r.kendall_tau),
               d(r.rank_mse, 1), d(r.rank_mse_5th_percentile_of_random, 1), d(r.rank_mse_permutation_p, 3)] for r in lit.itertuples()])

    ps = pd.read_csv(f"{ev}/profile_support.csv")
    cols = [k for k in ps.columns if k.startswith("share of synthetic population") and "all metros" in k]
    _tabular(f"{out}/tab_support.tex", "lrr" + "r" * (1 + len(cols)),
             ["Respondents in profile", "Profiles", "U.S.\\ weight (\\%)", "Interval, $\\pm$\\%"]
             + [f"Residents {k.split()[4].rstrip(',')} (\\%)" for k in cols],
             [[r["national_respondents_in_profile"].replace("none", "None"), int(r["profiles"]), pct(r["share_of_national_weight"], 2),
               d(r["median_rate_interval_half_width_pct"], 0)] + [pct(r[k], 2) for k in cols] for _, r in ps.iterrows()])

    fe = pd.read_csv(f"{ev}/feature_effects.csv")
    growth = None
    if os.path.exists(f"{ev}/temporal_2022_growth_by_attribute.csv"):
        growth = pd.read_csv(f"{ev}/temporal_2022_growth_by_attribute.csv").set_index(["attribute", "level"])
    oa = pd.read_csv(f"{ev}/outcome_by_attribute.csv")
    raw_by = {}
    for a in KEYS:
        g = oa[oa["attribute"] == a].reset_index(drop=True)
        for lvl in range(len(g)):
            raw_by[(a, lvl)] = g.loc[lvl, "travel survey 2017, per 30 days (weighted)"]
    rows, breaks = [], set()
    for a in ["edu", "inc", "age", "sex", "cyc", "car"]:
        g = fe[fe["attribute"] == a]
        for r in g.itertuples():
            gr = "--" if growth is None else f"{growth.loc[(a, r.level), 'growth']:.2f} ({growth.loc[(a, r.level), 'lower']:.2f}--{growth.loc[(a, r.level), 'upper']:.2f})"
            rows.append([LEVELS[(a, r.level)], pct(r.share_of_people), d(raw_by[(a, r.level)]),
                         f"{r.rate_other_attributes_at_national_mix:.2f} ({r.lower:.2f}--{r.upper:.2f})", gr])
        breaks.add(len(rows) - 1)
    _tabular(f"{out}/tab_attributes.tex", "lrrrr",
             ["Attribute level", "Share (\\%)", "Mean 2017", "Adjusted rate (interval)", "Growth to 2022 (interval)"],
             rows, breaks - {len(rows) - 1})

    cat = pd.read_csv(f"{ev}/category_shares.csv")
    t22 = cat[cat["source"].str.startswith("travel survey 2022")]
    rows = [[r.type.capitalize(), f"{pct(min(r.share_among_answered, r.share_blank_as_zero))}--{pct(max(r.share_among_answered, r.share_blank_as_zero))}",
             pct(r.share_not_answered_among_people_with_deliveries)] for r in t22.itertuples()]
    _tabular(f"{out}/tab_category_travel.tex", "lrr", ["Type (travel survey 2022)", "Share of deliveries (\\%)", "Type left blank (\\%)"], rows)
    di = cat[cat["source"].str.startswith("diary survey")].copy()
    di["year"] = di["source"].str.extract(r"(\d{4})")[0]
    pv = di.pivot(index="type", columns="year", values="share_among_answered").reindex(["packages", "prepared food", "groceries"])
    dn = di.pivot(index="type", columns="year", values="respondents_or_days_with_any").reindex(["packages", "prepared food", "groceries"])
    _tabular(f"{out}/tab_category_diary.tex", "l" + "r" * len(pv.columns), ["Type (diary survey)"] + [f"{y} (\\%; days)" for y in pv.columns],
             [[t.capitalize()] + [f"{pct(pv.loc[t, y])}; {int(dn.loc[t, y]):,}" for y in pv.columns] for t in pv.index])

    cd = pd.read_csv(f"{ev}/covariate_distributions.csv")
    pick = [("travel survey 2017, United States (weighted)", "U.S."), ("travel survey 2017, identified metros (weighted)", "52 areas"),
            ("travel survey 2017, metro 42660 (weighted)", "Seattle"), ("travel survey 2022, United States (weighted)", "U.S.\\ 2022"),
            ("diary survey 2017 (unweighted)", "2017"), ("diary survey 2019 (unweighted)", "2019"), ("diary survey 2021 (unweighted)", "2021"),
            ("synthetic population 2019, all metros run", "All 2019"), ("synthetic population 2021, all metros run", "All 2021"),
            ("synthetic population 2019, metro 42660", "Seattle 2019")]
    pick = [(k, h) for k, h in pick if k in cd.columns]
    show = [("age", "65 or older"), ("sex", "female"), ("edu", "bachelor's degree or higher"), ("car", "vehicle"),
            ("cyc", "member under 18"), ("inc", "under $75,000"), ("inc", "$75,000 to $149,999"), ("inc", "$150,000 or more")]
    names = {"65 or older": "Aged 65 or older", "female": "Female", "bachelor's degree or higher": "Bachelor's degree or higher",
             "vehicle": "Vehicle in household", "member under 18": "Household member under 18", "under $75,000": "Income under \\$75,000",
             "$75,000 to $149,999": "Income \\$75,000--149,999", "$150,000 or more": "Income \\$150,000 or more"}
    idx = cd.set_index(["attribute", "level"])
    rows = [[names[lvl]] + [pct(idx.loc[(a, lvl), k]) for k, _ in pick] for a, lvl in show]
    n = cd[cd["attribute"] == "sample size"].iloc[0]
    rows.append(["Sample (persons, days; residents in millions)"] + [c(n[k]) if n[k] < 1e6 else d(n[k] / 1e6, 1) for k, _ in pick])
    groups, start = [], 2
    for word, title in (("travel survey", "Travel survey"), ("diary survey", "Diary survey"), ("synthetic", "Synthetic population")):
        k = sum(1 for key, _ in pick if key.startswith(word))
        if k:
            groups.append((title, start, start + k - 1))
            start += k
    pre = [" & " + " & ".join(f"\\multicolumn{{{b - a + 1}}}{{c}}{{{t}}}" for t, a, b in groups) + " \\\\",
           "".join(f"\\cmidrule(lr){{{a}-{b}}}" for _, a, b in groups)]
    _tabular(f"{out}/tab_covariates.tex", "l" + "r" * len(pick), ["Share (\\%)"] + [h for _, h in pick], rows, {len(rows) - 2}, pre)

    if os.path.exists(f"{ev}/home_tract_class_residuals.csv"):
        tt = pd.read_csv(f"{ev}/home_tract_class_residuals.csv")
        a = tt[tt["sample"] == "all respondents"]
        head = {"popden": "Density (persons per sq.\\ mi.)", "renter": "Rented homes (\\%)", "urban": "Urban or rural"}
        rows, breaks = [], set()
        for var in ("popden", "renter", "urban"):
            g = a[a["variable"] == var]
            for r in g.itertuples():
                value = {1: "Urban", 2: "Rural"}[r.value] if var == "urban" else f"{r.value:,}"
                rows.append([head[var] if r.Index == g.index[0] else "", value, c(r.respondents), pct(r.weight_share),
                             d(r.observed_mean), d(r.expected_mean), f"{r.observed_over_expected:.2f} ({r.low:.2f}--{r.high:.2f})"])
            breaks.add(len(rows) - 1)
        _tabular(f"{out}/tab_tract_classes.tex", "llrrrrr",
                 ["Home-tract class", "Value", "Respondents", "Share (\\%)", "Observed", "Expected", "Ratio (interval)"],
                 rows, breaks - {len(rows) - 1})

    # one row per metro
    ms = pd.read_csv(f"{run}/tracts/metro_summary.csv", dtype={"cbsa": str})
    mf = pd.read_csv(f"{run}/rates/metro_factors.csv", dtype={"cbsa": str}).set_index("cbsa")
    tf = pd.read_csv(f"{ev}/transfer_leave_one_metro_out.csv", dtype={"cbsa": str}).set_index("cbsa")
    rk = pd.read_csv(f"{ev}/ranking_vs_residents.csv").set_index(["area", "year"])
    years = sorted(ms["year"].unique())
    last = years[-1]
    rows = []
    for cbsa, g in ms.groupby("cbsa"):
        g = g.set_index("year")
        area = g["area"].iloc[0]
        rows.append([area.replace("&", "\\&"), c(mf.loc[cbsa, "respondents"]), d(mf.loc[cbsa, "weight_on_local"]), d(mf.loc[cbsa, "factor"]),
                     f"{tf.loc[cbsa, 'error_pct']:+.0f}".replace("-", "$-$").replace("+", "$+$"), c(g.loc[last, "tracts"])]
                    + [d(g.loc[y, "per_resident"]) for y in years]
                    + [pct(rk.loc[(area, last), "top_decile_overlap"]) if (area, last) in rk.index else "--"])
    rows.sort(key=lambda r: r[0])
    # two-line headings keep the table within the width of an upright page
    def two(top, bottom):
        return "\\shortstack[r]{" + top + "\\\\" + bottom + "}"
    head = (["Metropolitan area", "Resp.", "Weight", "Factor", two("Left-out", "error (\\%)"), two("Tracts", str(last))]
            + [two("Per resident", str(y)) for y in years] + [two("Top-decile", "overlap (\\%)")])
    with open(f"{out}/tab_metros.tex", "w") as f:
        f.write("% Written by the pipeline (dp/paper.py)\n")
        f.write("\\begin{longtable}{@{}p{5.9cm}rrrrrrrr@{}}\n\\caption{Results by metropolitan area. Resp.: travel-survey respondents aged 16 or "
                "older in the area; Weight: weight on the area's own ratio in its factor; Left-out error: error of the area's mean rate "
                "when it is predicted with the area left out of fitting (predicted minus observed, in \\% of observed); Per resident: "
                "estimated deliveries per household resident aged 16 or older per 30 days; Top-decile overlap: share of the top tenth of "
                "tracts by estimated deliveries in 2021 that is also in the top tenth by residents.}\\label{tab:metros}\\\\\n\\toprule\n")
        f.write(" & ".join(head) + " \\\\\n\\midrule\n\\endfirsthead\n\\toprule\n" + " & ".join(head) + " \\\\\n\\midrule\n\\endhead\n")
        for r in rows:
            f.write(" & ".join(r) + " \\\\\n")
        f.write("\\bottomrule\n\\end{longtable}\n")


# ---------------------------------------------------------------- figures

BLUE, ORANGE, GREEN, RED, GREY, DARK = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#6B6B6B", "#222222"
FULL_WIDTH = 6.5      # inches; text width of the single-column review layout


def plain_style() -> None:
    """The settings of the manuscript's figures.

    The font is DejaVu Sans, which Matplotlib carries, so the figures do not depend on the fonts of the machine:
    the files have a fixed size (`savefig.bbox` is "standard"), and a wider font would run labels past the edge.
    """
    import matplotlib as mpl
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                         "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "axes.linewidth": 0.6, "patch.linewidth": 0.6,
                         "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "savefig.dpi": 400, "savefig.bbox": "standard", "axes.titlelocation": "left", "axes.titleweight": "regular",
                         "xtick.direction": "out", "ytick.direction": "out"})


def _letter(ax, s, dx=-0.18, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def _at(fig, ax, s, letter, x_fig, dy=1.03):
    """Put panel letter `s` at horizontal figure position `x_fig` (0 to 1), just above the axes."""
    box = ax.get_position()
    letter(ax, s, dx=(x_fig - box.x0) / box.width, dy=dy)


def draw_workflow(fig, numbers: dict) -> None:
    """Figure 1: the pipeline as boxes and arrows. `numbers` gives the sample sizes shown."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    def box(x, y, w, h, text, face, edge=DARK, size=7.4):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.0", fc=face, ec=edge, lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, linespacing=1.3)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, lw=0.9, color=DARK, shrinkA=0, shrinkB=0))

    for x, w, title in ((1, 29, "Public data"), (36, 30, "Model components"), (72, 27, "Estimates")):
        ax.text(x + w / 2, 59.6, title, ha="center", va="center", fontsize=9, fontweight="bold")
    data_face, comp_face, out_face = "#E8F1F8", "#FBF1DC", "#E3F3EC"
    box(1, 42.5, 29, 14, "Travel survey (NHTS) 2017\nUnited States\n" + f"{numbers['NhtsPersons']} persons aged 16+\n"
        "online purchases delivered\nin the past 30 days", data_face)
    box(1, 24.5, 29, 14, "Diary survey (PSRC)\n2017, 2019 and 2021\nSeattle region\n" + f"{numbers['DiaryDays']} person-days\n"
        "deliveries on the diary day", data_face)
    box(1, 8.5, 29, 12, "Census (ACS)\n5-year tract tables and\n1-year microdata\n2019 and 2021", data_face)
    box(36, 48, 30, 8.5, "Reference rate for each\nof 96 profiles\n(gradient-boosted trees)", comp_face)
    box(36, 38.5, 30, 6.5, f"Factor for each of {numbers['Metros']} areas\n(shrunk toward the average)", comp_face)
    box(36, 28.2, 30, 6.5, "Ratio of 2019 and 2021 to 2017\n(Poisson regression)", comp_face)
    box(36, 10, 30, 9, "Residents aged 16+\nby tract and profile\n(iterative proportional fitting)", comp_face)
    box(72, 37, 27, 10, "Rate per person per 30 days\n= reference $\\times$ factor $\\times$ ratio", out_face)
    box(72, 17.5, 27, 13.5, "Tract estimate = sum over\nprofiles of residents $\\times$ rate\n95% interval from\n"
        + f"{numbers['Replicates']} replicates", out_face)
    box(72, 5.5, 27, 7, "Totals, rates per resident,\nranks and shortlists", out_face)
    arrow((30.6, 52.3), (35.4, 52.3))
    arrow((30.6, 46.5), (35.4, 42.5))
    arrow((30.6, 31.5), (35.4, 31.5))
    arrow((30.6, 14.5), (35.4, 14.5))
    arrow((66.6, 52.3), (71.4, 45.5))
    arrow((66.6, 41.7), (71.4, 42))
    arrow((66.6, 31.5), (71.4, 38.5))
    arrow((66.6, 14.5), (71.4, 21))
    arrow((85.5, 36.4), (85.5, 31.8))
    arrow((85.5, 16.9), (85.5, 13.3))
    box(1, 0.6, 65, 5.2, "Checks on data not used in fitting: households held out; each area left out;\n"
        "travel survey 2022; diary survey by home area; class of home tract", "#F2F2F2", edge=GREY, size=7.2)


def draw_samples(fig, run: str, letter=_letter) -> None:
    """Figure 2: who is in each sample (a) and how the two surveys order the profiles (b)."""
    ev = f"{run}/evaluation"
    cd = pd.read_csv(f"{ev}/covariate_distributions.csv").set_index(["attribute", "level"])
    show = [("age", "65 or older", "Aged 65 or older"), ("sex", "female", "Female"),
            ("edu", "bachelor's degree or higher", "Bachelor's degree or higher"), ("car", "vehicle", "Vehicle in household"),
            ("cyc", "member under 18", "Household member under 18"), ("inc", "$75,000 to $149,999", "Income \\$75,000 to \\$149,999"),
            ("inc", "$150,000 or more", "Income \\$150,000 or more")]
    series = [("travel survey 2017, United States (weighted)", "Travel survey 2017, United States", "o", BLUE),
              ("travel survey 2017, metro 42660 (weighted)", "Travel survey 2017, Seattle area", "s", GREEN),
              ("diary survey 2017 (unweighted)", "Diary survey 2017, Seattle region", "^", RED),
              ("synthetic population 2019, metro 42660", "Synthetic population 2019, Seattle area", "D", DARK)]
    series = [s for s in series if s[0] in cd.columns]
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1], left=0.275, right=0.985, top=0.93, bottom=0.36, wspace=0.42)
    ax = fig.add_subplot(gs[0])
    ypos = np.arange(len(show))[::-1]
    for y in ypos:
        ax.axhline(y, color="#DDDDDD", lw=0.6, zorder=0)
    handles = []
    for col, name, marker, color in series:
        handles += ax.plot([100 * cd.loc[(a, lvl), col] for a, lvl, _ in show], ypos, marker, color=color, ms=5.5,
                           mfc=color if marker != "D" else "none", mew=1.1, label=name, ls="none")
    ax.set_yticks(ypos)
    ax.set_yticklabels([s[2] for s in show])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of persons aged 16 or older (%)")
    ax.set_ylim(-0.6, len(show) - 0.4)
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.03, 0.01), ncols=2, handletextpad=0.3, columnspacing=1.2)
    _at(fig, ax, "a", letter, 0.012)

    ax = fig.add_subplot(gs[1])
    cp = pd.read_csv(f"{ev}/diary_consistency_profiles.csv")
    ax.scatter(cp["survey_rate_per_30_days"], cp["diary_per_day_2017_basis"], s=6 + cp["diary_days"] / 6, facecolor=BLUE,
               edgecolor="white", lw=0.4, alpha=0.85)
    ax.set_xlabel("Purchases delivered per person\nper 30 days (travel survey)")
    ax.set_ylabel("Deliveries per person-day\n(diary survey, 2017 basis)")
    ax.margins(0.06)
    ax.set_xlim(0, cp["survey_rate_per_30_days"].max() * 1.45)
    ax.set_ylim(bottom=0)
    for n in (50, 200, 500):
        ax.scatter([], [], s=6 + n / 6, facecolor=BLUE, edgecolor="white", lw=0.4, label=f"{n}")
    ax.legend(title="Diary days", loc="lower right", title_fontsize=8, handletextpad=0.2, borderaxespad=0.1, labelspacing=0.55)
    _at(fig, ax, "b", letter, 0.585)


def draw_attributes(fig, run: str, letter=_letter) -> None:
    """Figure 3: rate by attribute level (a) and share of the model's importance (b)."""
    ev = f"{run}/evaluation"
    fe = pd.read_csv(f"{ev}/feature_effects.csv")
    sh = pd.read_csv(f"{ev}/shap_summary.csv").sort_values("share_of_total_importance")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], left=0.3, right=0.985, top=0.93, bottom=0.2, wspace=0.42)
    ax = fig.add_subplot(gs[0])
    order = ["edu", "inc", "age", "sex", "cyc", "car"]
    labels, y = [], 0.0
    markers = {0: ("o", "white"), 1: ("o", BLUE), 2: ("s", BLUE)}
    for a in order:
        g = fe[fe["attribute"] == a].sort_values("level")
        for r in g.itertuples():
            m, face = markers[r.level]
            ax.errorbar(r.rate_other_attributes_at_national_mix, y, xerr=[[r.rate_other_attributes_at_national_mix - r.lower],
                                                                          [r.upper - r.rate_other_attributes_at_national_mix]],
                        fmt=m, color=BLUE, mfc=face, ms=5, lw=1.0, capsize=2)
            labels.append((y, LEVELS[(a, r.level)]))
            y -= 1
        y -= 0.6
    ax.set_yticks([p for p, _ in labels])
    ax.set_yticklabels([t for _, t in labels])
    ax.set_xlim(0, None)
    ax.set_xlabel("Purchases delivered per person\nper 30 days, 2017 (bars: 95% interval)")
    ax.grid(axis="x", color="#E3E3E3", lw=0.6)
    ax.set_axisbelow(True)
    _at(fig, ax, "a", letter, 0.012)

    ax = fig.add_subplot(gs[1])
    names = {"edu": "Education", "inc": "Income", "age": "Age", "sex": "Sex", "cyc": "Children", "car": "Vehicle"}
    ax.barh([names[a] for a in sh["attribute"]], 100 * sh["share_of_total_importance"], color=BLUE, height=0.62)
    ax.set_xlabel("Share of contributions\n(mean |SHAP|, %)")
    ax.grid(axis="x", color="#E3E3E3", lw=0.6)
    ax.set_axisbelow(True)
    _at(fig, ax, "b", letter, 0.63)


def draw_checks(fig, run: str, letter=_letter) -> None:
    """Figure 4: four checks on data not used for fitting."""
    ev = f"{run}/evaluation"
    gs = fig.add_gridspec(2, 2, left=0.115, right=0.985, top=0.955, bottom=0.09, wspace=0.38, hspace=0.46)

    ax = fig.add_subplot(gs[0, 0])
    tf = pd.read_csv(f"{ev}/transfer_leave_one_metro_out.csv")
    big = tf["respondents"] >= 300
    centre = (tf["interval_low"] + tf["interval_high"]) / 2
    low, high = tf["predicted_mean"] * tf["interval_low"] / centre, tf["predicted_mean"] * tf["interval_high"] / centre
    lo = min(tf["observed_mean"].min(), low.min()) * 0.95
    hi = max(tf["observed_mean"].max(), high.max()) * 1.03
    flat = tf["flat_rate_mean"].median()
    ax.plot([lo, hi], [lo, hi], color=GREY, lw=0.8, ls="--", label="Equal")
    ax.axhline(flat, color=ORANGE, lw=1.1, ls=":", label="National rate")
    ax.vlines(tf["observed_mean"], low, high, color="#B9CBD8", lw=0.6, zorder=1)
    ax.plot(tf.loc[big, "observed_mean"], tf.loc[big, "predicted_mean"], "o", color=BLUE, ms=4.5, mec="white", mew=0.4,
            label="300+ respondents")
    ax.plot(tf.loc[~big, "observed_mean"], tf.loc[~big, "predicted_mean"], "o", color=BLUE, ms=4.5, mfc="white", mew=0.9,
            label="Fewer than 300")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi + 0.26 * (hi - lo))
    ax.set_xlabel("Observed mean of the area left out\n(purchases per person per 30 days)")
    ax.set_ylabel("Predicted from all\nother respondents")
    handles, names = ax.get_legend_handles_labels()
    order = [2, 0, 3, 1]                                         # markers in the first row, lines in the second
    ax.legend([handles[i] for i in order], [names[i] for i in order], loc="upper left", ncols=2, handletextpad=0.4,
              handlelength=1.5, borderaxespad=0.1, columnspacing=0.7, labelspacing=0.3)
    _at(fig, ax, "a", letter, 0.012)

    ax = fig.add_subplot(gs[0, 1])
    cu = pd.read_csv(f"{ev}/local_data_learning_curve.csv")
    pos = {v: i for i, v in enumerate(sorted(cu["local_respondents"].unique()))}
    floor = cu["noise_floor_pct_full_sample"].iloc[0]
    for est, name, style, marker, color, dy in (("shrunk", "Shrunk area factor (used)", "-", "o", BLUE, -2.3),
                                               ("raw", "Area's own ratio", "--", "s", RED, 2.0)):
        g = cu[cu["estimator"] == est].sort_values("local_respondents")
        ax.plot([pos[v] for v in g["local_respondents"]], g["rmse_pct"], style, marker=marker, color=color, ms=4.5, lw=1.2)
        at = g.iloc[2]
        ax.text(2.15 if est == "raw" else 0.05, at["rmse_pct"] + dy, name, color="#0B4F7A" if est == "shrunk" else "#A63A00",
                fontsize=8, ha="left", va="center")
    ax.axhline(floor, color=GREY, lw=0.9, ls=":")
    ax.text(len(pos) - 1, floor - 1.6, "Sampling-noise floor", color=GREY, fontsize=8, ha="right", va="center")
    ax.set_xticks(list(pos.values()))
    ax.set_xticklabels([f"{v:,}" for v in pos])
    ax.set_ylim(0, None)
    ax.set_xlim(-0.3, len(pos) - 0.7)
    ax.set_xlabel("Local respondents used")
    ax.set_ylabel("Error of the area's\nmean rate (%)")
    _at(fig, ax, "b", letter, 0.525)

    ax = fig.add_subplot(gs[1, 0])
    if os.path.exists(f"{ev}/temporal_2022_profiles.csv"):
        tp = pd.read_csv(f"{ev}/temporal_2022_profiles.csv")
        top = tp["observed_2022"] + 1.96 * tp["se_2022"]
        lo, hi = 0, max(top.max(), tp["predicted_2022"].max()) * 1.04
        ax.plot([lo, hi], [lo, hi], color=GREY, lw=0.8, ls="--")
        ax.vlines(tp["predicted_2022"], np.maximum(tp["observed_2022"] - 1.96 * tp["se_2022"], 0), top, color="#B9CBD8", lw=0.6, zorder=1)
        ax.scatter(tp["predicted_2022"], tp["observed_2022"], s=5 + tp["respondents_2022"] / 12, facecolor=BLUE, edgecolor="white",
                   lw=0.4, alpha=0.85, zorder=3)
        for n in (100, 500, 1500):
            ax.scatter([], [], s=5 + n / 12, facecolor=BLUE, edgecolor="white", lw=0.4, label=f"{n:,}")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("2017 profile rate $\\times$ growth to 2022\n(purchases per person per 30 days)")
        ax.set_ylabel("Observed profile\nmean, 2022")
        ax.legend(title="Respondents 2022", loc="upper left", ncols=3, title_fontsize=8, handletextpad=0.1, borderaxespad=0.1,
                  columnspacing=0.7)
    _at(fig, ax, "c", letter, 0.012)

    ax = fig.add_subplot(gs[1, 1])
    if os.path.exists(f"{ev}/diary_by_home_puma_thirds.csv"):
        th = pd.read_csv(f"{ev}/diary_by_home_puma_thirds.csv")
        x = np.arange(len(th))
        ax.axhline(1, color="#CCCCCC", lw=0.7)
        ax.plot(x - 0.22, th["estimated_relative"], "D", color=DARK, mfc="white", ms=6, mew=1.2, ls="none", label="Estimated")
        ax.errorbar(x, th["observed"], yerr=[th["observed"] - th["observed_low"], th["observed_high"] - th["observed"]], fmt="o", color=BLUE,
                    ms=5, lw=1.1, capsize=2.5, label="Diary, unweighted")
        ax.errorbar(x + 0.22, th["observed_weighted"], yerr=[th["observed_weighted"] - th["observed_weighted_low"],
                                                              th["observed_weighted_high"] - th["observed_weighted"]],
                    fmt="s", color=RED, ms=5, lw=1.1, capsize=2.5, label="Diary, survey weights")
        ax.set_xticks(x)
        ax.set_xticklabels(["Lowest third", "Middle third", "Highest third"])
        ax.set_xlim(-0.6, len(th) - 0.4)
        ax.set_ylim(th["observed_weighted_low"].min() - 0.25, th["observed_weighted_high"].max() + 0.05)
        ax.set_xlabel("Home areas of the Seattle region,\nby estimated rate")
        ax.set_ylabel("Deliveries per person\n(region = 1)")
        ax.legend(loc="lower right", handletextpad=0.4, borderaxespad=0.1, labelspacing=0.3, ncols=1)
    _at(fig, ax, "d", letter, 0.525)


def draw_screening(fig, run: str, letter=_letter) -> None:
    """Figure 5: the example area. Rank by estimate against rank by residents (a); rates per resident (b)."""
    ev = f"{run}/evaluation"
    ex = pd.read_csv(f"{ev}/example_tracts.csv")
    area, year = ex["area"].iloc[0], int(ex["year"].iloc[0])
    tr = pd.read_csv(f"{run}/tracts/tract_estimates.csv", usecols=["area", "year", "tract", "residents", "estimate", "per_resident",
                                                                    "rank_by_total", "rank_by_residents"])
    t = tr[(tr["area"] == area) & (tr["year"] == year) & (tr["residents"] >= 100)]
    size = int(pd.read_csv(f"{ev}/example_shortlist.csv")["on_estimate_shortlist"].sum())
    gs = fig.add_gridspec(1, 2, left=0.125, right=0.985, top=0.9, bottom=0.2, wspace=0.36)
    ax = fig.add_subplot(gs[0])
    ax.plot(t["rank_by_residents"], t["rank_by_total"], ".", color=GREY, ms=2.2, alpha=0.45, rasterized=True)
    ax.plot([1, len(t)], [1, len(t)], color=DARK, lw=0.7, ls="--")
    ax.axhline(size, color=ORANGE, lw=1.0, ls=":")
    ax.axvline(size, color=ORANGE, lw=1.0, ls=":")
    picks = ex[ex["tract"] != "combined"].sort_values("rank_by_residents")
    ax.plot(picks["rank_by_residents"], picks["rank_by_total"], "D", color=RED, ms=5.5, mec="white", mew=0.5, zorder=4)
    # labels go in the empty corner below the shortlist line, clear of the points
    for r, (offset, ha, va) in zip(picks.itertuples(), (((30, -24), "center", "center"), ((30, -9), "left", "center"))):
        ax.annotate(r.tract.split(",")[0].replace("Census ", ""), (r.rank_by_residents, r.rank_by_total), xytext=offset,
                    textcoords="offset points", fontsize=8, color="#A63A00", ha=ha, va=va,
                    arrowprops=dict(arrowstyle="-", color="#A63A00", lw=0.6, shrinkA=3, shrinkB=3))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.8, len(t) * 1.3)
    ax.set_ylim(0.8, len(t) * 1.3)
    ticks = [1, 10, 50, 100, 1000]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{v:,}" for v in ticks])
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{v:,}" for v in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Rank by residents (1 = most)")
    ax.set_ylabel("Rank by estimated deliveries\n(1 = most)")
    ax.text(0.98, 0.03, f"Dotted lines:\nshortlist of {size}", transform=ax.transAxes, fontsize=8, color="#8A5F00", ha="right", va="bottom")
    _at(fig, ax, "a", letter, 0.012)

    ax = fig.add_subplot(gs[1])
    ax.hist(t["per_resident"], bins=40, color="#9DB9CC", edgecolor="white", lw=0.3)
    metro = float(ex["metro_per_resident"].iloc[0])
    both = ex[ex["tract"] == "combined"].iloc[0]
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.12)
    ax.axvline(metro, color=DARK, lw=1.0, ls="--")
    ax.text(metro - 0.12, top * 1.03, "Area average", fontsize=8, ha="right", va="bottom")
    ax.axvline(both["per_resident"], color=RED, lw=1.2)
    ax.text(both["per_resident"] + 0.15, top * 0.88, "The two\nexample\ntracts", fontsize=8, color="#A63A00", ha="left", va="top")
    ax.set_xlabel(f"Estimated deliveries per resident\nper 30 days, {year}")
    ax.set_ylabel("Census tracts")
    _at(fig, ax, "b", letter, 0.52)


FIGURES = {"fig1_workflow.png": (draw_workflow, (FULL_WIDTH, 4.3)), "fig2_samples.png": (draw_samples, (FULL_WIDTH, 3.4)),
           "fig3_attributes.png": (draw_attributes, (FULL_WIDTH, 3.4)), "fig4_checks.png": (draw_checks, (FULL_WIDTH, 6.2)),
           "fig5_screening.png": (draw_screening, (FULL_WIDTH, 3.2))}


def figures(run: str, out: str, numbers: Numbers) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plain_style()
    values = {k: v[0] for k, v in numbers.items()}
    for name, (draw, size) in FIGURES.items():
        if draw is draw_screening and not os.path.exists(f"{run}/evaluation/example_tracts.csv"):
            continue
        fig = plt.figure(figsize=size)
        draw(fig, values) if draw is draw_workflow else draw(fig, run)
        fig.savefig(f"{out}/{name}")
        plt.close(fig)


def build(run: str, data: str, out: str, log=print, with_figures: bool = True) -> Numbers:
    os.makedirs(out, exist_ok=True)
    numbers = collect(run, data)
    write_numbers(numbers, out)
    tables(run, out)
    if with_figures:
        figures(run, out, numbers)
    log(f"manuscript numbers ({len(numbers)}), tables and figures written to {out}")
    return numbers
