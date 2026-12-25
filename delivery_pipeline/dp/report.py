"""Evaluation tables and a plain-language summary of a run."""
import numpy as np
import pandas as pd

from . import compare, describe, evaluate, geo, nhts, psrc, validate
from .config import BASE_YEAR, Options


def write_evaluation(out, args, survey, survey_2022, diary, model, draws, tracts, metro, manifest, opt: Options, log=print,
                     by_profile=None, tract_counts=None, records=None):
    ev = f"{out}/evaluation"
    by_profile = by_profile or {}
    # the rows of the manuscript's Table 2, plus plain profile averages
    models = {"Naive baseline (one rate for everyone)": ("mean", None), "Linear regression": ("linear", None),
              "Poisson regression": ("poisson", None), "Gradient boosting (scikit-learn)": ("gbr", None),
              "Random forest": ("rf", None), "XGBoost (used)": ("xgb", opt.xgb_params),
              "Profile averages": ("cell", None)}
    cv = evaluate.cv_reference(survey, models, k=5, repeats=4, seed=opt.seed)
    cv.to_csv(f"{ev}/cv_reference_models.csv", index=False)
    local = evaluate.cv_local(survey, opt=opt, repeats=4)
    local.to_csv(f"{ev}/cv_local_adjustment.csv", index=False)
    transfer = evaluate.transfer_test(survey, opt)
    transfer.to_csv(f"{ev}/transfer_leave_one_metro_out.csv", index=False)
    curve = evaluate.learning_curve(survey, opt=opt)
    curve.to_csv(f"{ev}/local_data_learning_curve.csv", index=False)
    psrc.summary(diary).to_csv(f"{ev}/diary_by_year.csv", index=False)
    psrc.ratio_sensitivity(args.data, seed=opt.seed).to_csv(f"{ev}/year_ratio_sensitivity.csv", index=False)
    cons = evaluate.diary_consistency(diary, model, seed=opt.seed)
    literal = evaluate.diary_vs_metro_respondents(diary, survey, seed=opt.seed)
    pd.DataFrame([cons["summary"]]).to_csv(f"{ev}/diary_consistency_summary.csv", index=False)
    literal.to_csv(f"{ev}/diary_consistency_manuscript_test.csv", index=False)
    describe.covariates(survey, survey_2022, diary, by_profile).to_csv(f"{ev}/covariate_distributions.csv", index=False)
    describe.outcome_by_attribute(survey, survey_2022, diary).to_csv(f"{ev}/outcome_by_attribute.csv", index=False)
    describe.category_shares(survey_2022, diary).to_csv(f"{ev}/category_shares.csv", index=False)
    describe.profile_support(model, draws, by_profile).to_csv(f"{ev}/profile_support.csv", index=False)
    shap_profiles, shap_summary = describe.contributions(survey, opt)
    shap_profiles.to_csv(f"{ev}/shap_by_profile.csv", index=False)
    shap_summary.to_csv(f"{ev}/shap_summary.csv", index=False)
    describe.model_table(survey, survey_2022, diary, model, opt, tract_counts or {}, records).to_csv(f"{ev}/model_table.csv", index=False)
    cons["cells"].to_csv(f"{ev}/diary_consistency_profiles.csv", index=False)
    temporal = None
    if survey_2022 is not None:
        temporal = evaluate.temporal_test(survey, survey_2022, model, opt)
        pd.DataFrame([temporal["summary"]]).to_csv(f"{ev}/temporal_2022_summary.csv", index=False)
        temporal["cells"].to_csv(f"{ev}/temporal_2022_profiles.csv", index=False)
        temporal["by_attribute"].to_csv(f"{ev}/temporal_2022_growth_by_attribute.csv", index=False)
    rank = compare.ranking_vs_residents(tracts)
    rank.to_csv(f"{ev}/ranking_vs_residents.csv", index=False)
    effects = compare.feature_effects(model.reference, model.cells["weight_share"].values, draws.reference)
    effects.to_csv(f"{ev}/feature_effects.csv", index=False)
    versus = None
    if args.compare_with:
        versus = compare.old_vs_new(args.compare_with, tracts)
        versus.to_csv(f"{ev}/old_vs_new.csv", index=False)
        if args.population == "stored":
            w = survey["w"].values
            seed = np.bincount(survey["pid"].values, weights=w, minlength=96) / w.sum() + opt.seed_floor
            areas = metro[["area", "cbsa"]].drop_duplicates()
            compare.old_to_new_steps(args.compare_with, areas, sorted(metro["year"].unique()), model, seed
                                     ).to_csv(f"{ev}/old_to_new_steps.csv", index=False)
    if getattr(args, "reference", None):
        ref = pd.read_csv(args.reference, dtype={"geoid": str})
        compare.against_reference(tracts, ref, opt.level).to_csv(f"{ev}/reference_comparison.csv", index=False)
    examples, lists = [], []
    for spec in args.example:
        parts = spec.split("|")
        ex = compare.example(tracts, args.compare_with, parts[0], int(parts[1]), parts[2:])
        ex.insert(0, "year", int(parts[1])); ex.insert(0, "area", parts[0])
        examples.append(ex)
        lists.append(compare.shortlist(tracts, parts[0], int(parts[1]), getattr(args, "shortlist_size", 50)))
    if examples:
        pd.concat(examples, ignore_index=True).to_csv(f"{ev}/example_tracts.csv", index=False)
        pd.concat(lists, ignore_index=True).to_csv(f"{ev}/example_shortlist.csv", index=False)
    # checks against observations that the estimates did not use
    outside = {}
    classes = nhts.load_2017(args.data, tract_classes=True)
    outside["tract_types"] = validate.tract_type_residuals(classes, model, seed=opt.seed)
    outside["tract_types"].to_csv(f"{ev}/home_tract_class_residuals.csv", index=False)
    outside["cv_classes"] = validate.cv_with_tract_classes(classes, opt, seed=opt.seed)
    outside["cv_classes"].to_csv(f"{ev}/cv_with_home_tract_classes.csv", index=False)
    rels = geo.load_relationships(getattr(args, "geo", None))
    diary_metro = tracts[tracts["cbsa"].astype(str) == psrc.METRO] if "geoid" in tracts.columns else tracts.iloc[:0]
    if rels is not None and len(diary_metro) and "puma" in diary.columns:
        by_puma = geo.tracts_to_pumas(diary_metro, *rels)
        res = validate.puma_validation(diary, by_puma, model, seed=opt.seed)
        res["pumas"].to_csv(f"{ev}/diary_by_home_puma.csv", index=False)
        res["summary"].to_csv(f"{ev}/diary_by_home_puma_summary.csv", index=False)
        res["thirds"].to_csv(f"{ev}/diary_by_home_puma_thirds.csv", index=False)
        outside["puma"] = res
    else:
        log("diary-by-PUMA check skipped (needs the census population, the diary metro and the tract-to-PUMA files)")
    with open(f"{out}/summary.md", "w") as f:
        f.write(summary_text(model, draws, metro, cv, local, transfer, curve, cons, literal, temporal, rank, versus, examples, manifest, opt,
                             lists, shap_summary, outside))
    log(f"evaluation tables written to {ev}")


def _row(df, col, value):
    return df[df[col] == value].iloc[0]


def summary_text(model, draws, metro, cv, local, transfer, curve, cons, literal, temporal, rank, versus, examples, manifest, opt,
                 lists=(), shap_summary=None, outside=None) -> str:
    a = (1 - opt.level) / 2
    L = []
    add = L.append
    add("# Run summary\n")
    add(f"Population source: {manifest['population_source']} ({manifest['population_universe']}). "
        f"{manifest['metros']} metros, {manifest['tracts']:,} tract-years, {manifest['replicates']} replicates, seed {manifest['seed']}.\n")
    add("## Rates\n")
    c = model.cells
    add(f"- Reference rates by profile: {c['reference'].min():.2f} to {c['reference'].max():.2f} deliveries per person per 30 days "
        f"({BASE_YEAR}); weighted mean {float((c['reference'] * c['weight_share']).sum()):.2f}. "
        f"{int((c['respondents'] >= 30).sum())} of 96 profiles have 30 or more respondents; {int((c['respondents'] == 0).sum())} have none.")
    m = model.metros
    add(f"- Metro factors: {m['factor'].min():.2f} to {m['factor'].max():.2f} (average {model.factor_mean:.3f}, "
        f"between-metro sd {np.sqrt(model.tau2):.3f}). Weight on the metro's own data: {m['weight_on_local'].min():.2f} to "
        f"{m['weight_on_local'].max():.2f}, median {m['weight_on_local'].median():.2f}.")
    for y, r in model.year_ratio.items():
        if y != BASE_YEAR:
            d = draws.year_ratio[y]
            add(f"- Change {BASE_YEAR} to {y}: x{r:.2f} ({np.quantile(d, a):.2f} to {np.quantile(d, 1 - a):.2f}).")
    add("\n## Held-out checks\n")
    used, flat = _row(cv, "model", "XGBoost (used)"), _row(cv, "model", "Naive baseline (one rate for everyone)")
    add(f"- Person level (household-grouped cross-validation): R2 {used['r2']:.3f}, MSE {used['mse']:.2f}, MAE {used['mae']:.2f} "
        f"(same rate for everyone: MSE {flat['mse']:.2f}, MAE {flat['mae']:.2f}).")
    add(f"- Profile level: error of held-out profile means {used['profile_rmse']:.2f} against a sampling-noise floor of "
        f"{used['profile_noise_floor']:.2f} (same rate for everyone: {flat['profile_rmse']:.2f}).")
    s, r0, lo = _row(local, "scheme", "shrunk metro factor"), _row(local, "scheme", "reference only"), _row(local, "scheme", "local profile means only")
    add(f"- Local adjustment, held-out person MSE: shrunk metro factor {s['person_mse']:.3f}; reference only {r0['person_mse']:.3f}; "
        f"local profile means only {lo['person_mse']:.3f}.")
    big = transfer[transfer["respondents"] >= 300]
    add(f"- Leave one metro out: mean absolute error of the metro mean {transfer['error_pct'].abs().mean():.1f}% over {len(transfer)} metros "
        f"({big['error_pct'].abs().mean():.1f}% over the {len(big)} with 300+ respondents); same rate for everyone "
        f"{transfer['flat_error_pct'].abs().mean():.1f}% ({big['flat_error_pct'].abs().mean():.1f}%). "
        f"The 95% interval covered {int(transfer['covered'].sum())} of {len(transfer)}. Among the {len(big)} larger samples the error is within "
        f"10% in {100 * (big['error_pct'].abs() <= 10).mean():.0f}% and within 15% in {100 * (big['error_pct'].abs() <= 15).mean():.0f}%; "
        f"using the Seattle respondents' own level everywhere gives {big['seattle_level_error_pct'].abs().mean():.1f}%.")
    cs = curve[curve["estimator"] == "shrunk"].set_index("local_respondents")["rmse_pct"]
    cr = curve[curve["estimator"] == "raw"].set_index("local_respondents")["rmse_pct"]
    add("- Value of local data (error of the metro mean, shrunk / unshrunk): " +
        "; ".join(f"{n} respondents {cs[n]:.1f}% / {cr[n]:.1f}%" for n in cs.index) + ".")
    if temporal is not None:
        t = temporal["summary"]
        add(f"- 2022 survey: growth since {BASE_YEAR} with respondent mix held fixed x{t['growth_same_mix']:.2f} "
            f"({t['growth_lower']:.2f} to {t['growth_upper']:.2f}); profile pattern correlation {t['profile_weighted_corr']:.2f} "
            f"(rank correlation {t['profile_spearman']:.2f}, {t['profiles_compared']} profiles); error {t['profile_rmse']:.2f} "
            f"against a noise floor of {t['profile_noise_floor']:.2f} and {t['profile_rmse_flat']:.2f} for one rate for everyone.")
    k = cons["summary"]
    add(f"- Diary survey against travel survey: rank correlation across {k['profiles_compared']} profiles {k['spearman']:.2f} "
        f"(permutation p {k['permutation_p_one_sided']:.5f}); diary counts are {k['level_ratio_diary30_to_survey']:.1f} times higher per 30 days.")
    for _, t in literal.iterrows():
        add(f"- The manuscript's test, profiles with {int(t['min_respondents_per_profile'])}+ respondents in both samples: "
            f"{int(t['profiles_in_both'])} profiles, Spearman {t['spearman_rho']:.3f} (p {t['spearman_p']:.3f}), Kendall {t['kendall_tau']:.3f} "
            f"(p {t['kendall_p']:.3f}), rank MSE {t['rank_mse']:.1f} against a 5th percentile of {t['rank_mse_5th_percentile_of_random']:.1f} "
            f"(p {t['rank_mse_permutation_p']:.4f}).")
    if shap_summary is not None:
        add("- Importance of each attribute in the reference model (share of mean absolute SHAP value): " +
            ", ".join(f"{r['attribute']} {100 * r['share_of_total_importance']:.0f}%" for _, r in shap_summary.iterrows()) + ".")
    add("\n## Tract results\n")
    for y, g in metro.groupby("year"):
        add(f"- {y}: {int(g['tracts'].sum()):,} tracts, {g['residents'].sum() / 1e6:.1f} million residents, "
            f"{g['estimate'].sum() / 1e6:.0f} million deliveries per 30 days, {g['estimate'].sum() / g['residents'].sum():.2f} per resident "
            f"(metros: {g['per_resident'].min():.2f} to {g['per_resident'].max():.2f}).")
    for y, g in rank.groupby("year"):
        add(f"- {y}, ranking by estimate against ranking by residents: rank correlation median {g['spearman_total_vs_residents'].median():.2f} "
            f"({g['spearman_total_vs_residents'].min():.2f} to {g['spearman_total_vs_residents'].max():.2f}); top-decile overlap median "
            f"{100 * g['top_decile_overlap'].median():.0f}%; per-resident rate at the 90th percentile tract is "
            f"{g['p90_over_p10'].median():.2f} times the 10th (median metro).")
    if "pattern_2022_spearman_per_resident" in metro:
        add(f"- Using the 2022 survey's profile pattern instead: per-resident rank correlation with the main estimates, median "
            f"{metro['pattern_2022_spearman_per_resident'].median():.3f} (minimum {metro['pattern_2022_spearman_per_resident'].min():.3f}); "
            f"top-decile overlap median {100 * metro['pattern_2022_top_decile_overlap'].median():.0f}%.")
    if versus is not None and len(versus):
        add("\n## Compared with the earlier results\n")
        for y, g in versus.groupby("year"):
            add(f"- {y}: total over the same tracts {g['new_total'].sum() / g['old_total'].sum():.2f} times the earlier one "
                f"(metros: {g['total_new_over_old'].min():.2f} to {g['total_new_over_old'].max():.2f}); per-resident level "
                f"{g['new_over_old'].median():.2f} times (median metro; the two runs may count residents differently); "
                f"rank correlation of tract totals median "
                f"{g['spearman_totals'].median():.3f}, of per-resident rates {g['spearman_per_resident'].median():.2f}; "
                f"top-decile overlap {100 * g['top_decile_overlap'].median():.0f}%; "
                f"{100 * g['new_estimate_inside_old_band'].median():.0f}% of new estimates fall inside the earlier band.")
    for ex in examples:
        add("\n## Example tracts\n")
        add(ex.round(2).to_string(index=False))
    for sl in lists:
        if len(sl):
            both = int((sl["on_estimate_shortlist"] & sl["on_population_shortlist"]).sum())
            size = int(sl["on_estimate_shortlist"].sum())
            add(f"\nScreening shortlist, {sl['area'].iloc[0]} {int(sl['year'].iloc[0])}: of the {size} tracts with the most estimated "
                f"deliveries, {both} are also among the {size} most populous; {size - both} would be missed by a population shortlist.")
    if "rounding_p99_abs_change_pct" in metro:
        add(f"\nWhole-number rounding of the synthetic population would change tract estimates by {metro['rounding_median_abs_change_pct'].median():.2f}% "
            f"at the median and by less than {metro['rounding_p99_abs_change_pct'].max():.2f}% for 99% of tracts in every metro.")
    outside = outside or {}
    if outside:
        add("\n## Checks against observations the estimates did not use\n")
    if "puma" in outside:
        for _, r in outside["puma"]["summary"].iterrows():
            add(f"- Diary survey by home PUMA, {r['comparison']}: {int(r['pumas'])} PUMAs, {int(r['diary_days']):,} diary days; "
                f"slope of observed on estimated relative rates {r['slope']:.2f} ({r['slope_low']:.2f} to {r['slope_high']:.2f}); "
                f"correlation {r['correlation']:.2f} (ceiling from sampling noise {r['correlation_ceiling']:.2f}); top third of PUMAs "
                f"by estimate against bottom third: observed {r['observed_top_vs_bottom_third']:.2f} "
                f"({r['observed_top_vs_bottom_low']:.2f} to {r['observed_top_vs_bottom_high']:.2f}), "
                f"estimated {r['predicted_top_vs_bottom_third']:.2f}.")
    if "tract_types" in outside:
        t = outside["tract_types"]
        t = t[t["sample"] == "all respondents"]
        for var in t["variable"].unique():
            g = t[t["variable"] == var]
            add(f"- Observed over expected deliveries by {g['label'].iloc[0].lower()}: "
                + "; ".join(f"{int(v)}: {r:.2f}" for v, r in zip(g["value"], g["observed_over_expected"])) + ".")
    if "cv_classes" in outside:
        c2 = outside["cv_classes"]
        add("- Held-out R2 of the tree model at person level: "
            + "; ".join(f"{m} {r:.4f}" for m, r in zip(c2["model"], c2["r2"])) + ".")
    add("\n## What the intervals cover\n")
    add("- Included: sampling error of the reference rates (households resampled), of each metro's factor (with the spread "
        "between metros that shrinkage would otherwise hide), and of the year ratio (diary respondents resampled).")
    add("- Not included: sampling error of the census tables, the fitting of the synthetic population, differences between "
        "residents of the same profile, the use of one region's change over time for every metro, and the model form.")
    return "\n".join(L) + "\n"
