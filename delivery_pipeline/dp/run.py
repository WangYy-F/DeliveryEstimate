"""Run the pipeline end to end.

    surveys -> rates (reference, metro factors, year ratios, replicates)
            -> population by tract and profile (from census tables, or rebuilt from stored files)
            -> tract estimates with intervals -> files for the website -> evaluation tables
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd

from . import __version__, compare, estimate, metros, nhts, population, psrc, rates
from .config import BASE_YEAR, GRID, KEYS, Options


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_rates(data: str, opt: Options, log=print):
    """Fit the rate model and its replicates from the two surveys."""
    survey = nhts.load_2017(data)
    diary = psrc.load(data, common_weekdays=(opt.diary_weekdays == "common"))
    ratio = psrc.year_ratios(diary)
    model = rates.fit(survey, ratio, opt)
    ratio_draws = psrc.year_ratio_draws(diary, opt.n_boot, np.random.default_rng(opt.seed + 1))
    draws = rates.bootstrap(survey, model, ratio_draws, opt)
    log(f"rates: {len(survey):,} survey respondents, {len(diary):,} diary days; "
        f"year ratios {', '.join(f'{y}: {r:.3f}' for y, r in ratio.items() if y != BASE_YEAR)}; "
        f"metro factors {model.metros['factor'].min():.2f} to {model.metros['factor'].max():.2f}")
    return survey, diary, model, draws


def write_rates(out: str, model, draws, opt: Options):
    os.makedirs(f"{out}/rates", exist_ok=True)
    a = (1 - opt.level) / 2
    cells = model.cells.copy()
    cells["reference_lower"], cells["reference_upper"] = np.quantile(draws.reference, [a, 1 - a], axis=0)
    cells.to_csv(f"{out}/rates/reference_rates.csv", index=False)
    m = model.metros.copy()
    m["factor_lower"], m["factor_upper"] = np.quantile(draws.factor[m.index].values, [a, 1 - a], axis=0)
    m.to_csv(f"{out}/rates/metro_factors.csv")
    rows = [dict(year=y, ratio=r, lower=float(np.quantile(draws.year_ratio[y], a)),
                 upper=float(np.quantile(draws.year_ratio[y], 1 - a))) for y, r in model.year_ratio.items()]
    pd.DataFrame(rows).to_csv(f"{out}/rates/year_ratios.csv", index=False)
    pd.DataFrame([dict(quantity="average factor of identified metros", value=model.factor_mean),
                  dict(quantity="between-metro sd of the factor", value=np.sqrt(model.tau2)),
                  dict(quantity="ratio for respondents outside identified metros", value=model.rest_factor)]
                 ).to_csv(f"{out}/rates/factor_summary.csv", index=False)


def run(args, log=print):
    t0 = time.time()
    opt = Options(seed=args.seed, n_boot=args.n_boot, loss=args.loss, local_adjustment=args.local_adjustment,
                  diary_weekdays=args.diary_weekdays)
    out = args.out
    for sub in ("rates", "tracts", "site/Result", "evaluation"):
        os.makedirs(f"{out}/{sub}", exist_ok=True)

    survey, diary, model, draws = build_rates(args.data, opt, log)
    write_rates(out, model, draws, opt)

    crosswalk = metros.load_crosswalk(args.data)
    bundle = None
    if args.population == "stored":
        areas = metros.stored_areas(args.stored_dir, crosswalk)
        universe = "all residents, as in the stored population files (income margin corrected)"
    else:
        from . import census
        areas = metros.survey_areas(crosswalk, list(model.metros.index))
        universe = "household residents aged 16 or older (ACS 5-year tables)"
    if args.metros:
        areas = areas[areas["area"].isin(args.metros) | areas["cbsa"].isin(args.metros)]
        if areas.empty:
            raise SystemExit("none of the requested metros were found")
    if args.population == "census":
        folder = args.census_bundle or f"{out}/census_bundle"
        bundle = census.Bundle(folder)
        missing = [y for y in args.years if not bundle.has(y)]
        if missing:
            log(f"downloading census tables for {missing} (needs internet) ...")
            client = census.Client(key=os.environ.get("CENSUS_API_KEY"), cache_dir=args.cache or f"{out}/census_cache", log=log)
            census.fetch_bundle(client, crosswalk, list(areas["cbsa"]), missing, folder, log)
    seed_table = None
    if args.population == "stored" and args.stored_seed == "survey":
        w = survey["w"].values
        seed_table = np.bincount(survey["pid"].values, weights=w, minlength=len(GRID)) / w.sum() + opt.seed_floor

    # profiles with thin national support, and the 2022 survey's profile pattern for a sensitivity check
    thin = model.cells["respondents"].values < 30
    pattern_2022 = None
    path_2022 = f"{args.data}/Validation/NHTS_Person_2022.csv"
    survey_2022 = nhts.load_2022(args.data) if os.path.exists(path_2022) else None
    if survey_2022 is not None:
        w22 = survey_2022["w"].values * len(survey_2022) / survey_2022["w"].sum()
        pattern_2022 = rates.fit_reference(*rates.cell_sums(survey_2022["pid"].values, w22, survey_2022["y"].values),
                                           "xgb", opt.xgb_params, opt.seed)

    tract_rows, metro_rows, pop_rows = [], [], []
    by_profile, tract_counts = {}, {}                          # synthetic residents by profile, per year
    for _, a in areas.iterrows():
        for year in args.years:
            suffix = "" if year == 2019 else f"_{year}"
            if args.population == "stored":
                path = f"{args.stored_dir}/{a.area}_population{suffix}.csv"
                if not os.path.exists(path):
                    log(f"  {a.area} {year}: no stored population file, skipped")
                    continue
                names, stored = population.load_stored(path)
                built = population.from_stored(stored, seed=seed_table, tol=opt.raking_tol, max_iter=opt.raking_max_iter)
                built["names"], built["geoid"], built["flags"] = names, None, None
            else:
                try:
                    built = census.build_population(bundle, crosswalk, a.cbsa, year, opt)
                except census.CensusError as e:
                    log(f"  {a.area} {year}: skipped ({e})")
                    continue
            names, table = built["names"], built["table"]
            if args.integerize:
                table = population.integerize_trs(table, np.random.default_rng([opt.seed, int(a.cbsa), year]))
            diag = dict(sweeps=built["sweeps"], worst_misfit=float(built["misfit"].max()))
            if "income_clipped" in built:
                diag["income_clipped"] = built["income_clipped"]
            rate = model.rates(a.cbsa, year)
            rate_draws = draws.rates(a.cbsa, year)
            tracts = estimate.tract_table(names, table, rate, rate_draws, opt.level)
            summ = estimate.metro_summary(tracts, table, rate_draws, opt.level)
            by_profile[f"synthetic population {year}, all metros run"] = by_profile.get(
                f"synthetic population {year}, all metros run", 0) + table.sum(axis=0)
            if str(a.cbsa) == "42660":
                by_profile[f"synthetic population {year}, metro 42660"] = table.sum(axis=0)
            tract_counts[year] = tract_counts.get(year, 0) + len(names)
            if not args.integerize:                            # what whole-number rounding would change
                whole = population.integerize_trs(table, np.random.default_rng([opt.seed, int(a.cbsa), year])) @ rate
                big = tracts["residents"].values >= 100
                rel = np.abs(whole[big] / tracts["estimate"].values[big] - 1)
                summ["rounding_median_abs_change_pct"] = float(100 * np.median(rel))
                summ["rounding_p99_abs_change_pct"] = float(100 * np.quantile(rel, 0.99))
            if built["geoid"] is not None:
                tracts.insert(0, "geoid", built["geoid"])
            if built["flags"] is not None:
                tracts = pd.concat([tracts, built["flags"].reset_index(drop=True)], axis=1)
                diag["tracts_over_10pct_group_quarters"] = int((built["flags"]["group_quarters_share"] > 0.10).sum())
                diag["tracts_without_household_tables"] = int(built["flags"]["no_household_tables"].sum())
            tracts.insert(0, "year", year); tracts.insert(0, "cbsa", a.cbsa); tracts.insert(0, "area", a.area)
            tract_rows.append(tracts)
            summ["share_of_residents_in_thin_profiles"] = float(table[:, thin].sum() / max(table.sum(), 1e-12))
            if pattern_2022 is not None:
                ok = tracts["residents"].values >= 100
                alt = table @ pattern_2022
                summ["pattern_2022_spearman_per_resident"] = float(compare.spearmanr(
                    tracts["per_resident"].values[ok], alt[ok] / tracts["residents"].values[ok])[0])
                top_a, top_b = compare._top(tracts["estimate"].values[ok]), compare._top(alt[ok])
                summ["pattern_2022_top_decile_overlap"] = len(top_a & top_b) / len(top_a)
            metro_rows.append(dict(area=a.area, cbsa=a.cbsa, year=year, factor=model.factor(a.cbsa),
                                   year_ratio=model.year_ratio[year], **summ))
            pop_rows.append(dict(area=a.area, cbsa=a.cbsa, year=year, tracts=len(names), **diag))
            estimate.site_prediction(rate, table).to_csv(f"{out}/site/Result/{a.area}_prediction{suffix}.csv", index=False)
            estimate.site_tract_result(tracts).to_csv(f"{out}/site/Result/{a.area}_CTresult{suffix}.csv", index=False)
            if args.write_population:
                os.makedirs(f"{out}/population", exist_ok=True)
                pop = pd.concat([GRID[KEYS].copy(), pd.DataFrame(table.T, columns=names)], axis=1)
                pop.to_csv(f"{out}/population/{a.area}_population{suffix}.csv.gz", index=False)
        log(f"  {a.area}: done ({time.time() - t0:.0f}s)")

    tracts_all = pd.concat(tract_rows, ignore_index=True)
    tracts_all.to_csv(f"{out}/tracts/tract_estimates.csv", index=False)
    pd.DataFrame(metro_rows).to_csv(f"{out}/tracts/metro_summary.csv", index=False)
    pd.DataFrame(pop_rows).to_csv(f"{out}/tracts/population_diagnostics.csv", index=False)

    inputs = {name: _sha(f"{args.data}/{name}") for name in
              ("Data/NHTS_person.csv", "Data/PSRC_day.csv", "Data/PSRC_person.csv", "Data/cbsa_ct_cross.csv")}
    import xgboost
    manifest = dict(pipeline_version=__version__, population_source=args.population, population_universe=universe,
                    stored_seed=args.stored_seed if args.population == "stored" else None,
                    local_adjustment=opt.local_adjustment, diary_weekdays=opt.diary_weekdays,
                    years=list(args.years), metros=len(areas), tracts=int(len(tracts_all)), seed=opt.seed,
                    replicates=opt.n_boot, interval_level=opt.level, reference_model=opt.xgb_params,
                    integerized=bool(args.integerize),
                    replicates_with_a_rate_set_to_zero=int((draws.reference <= 0).any(axis=1).sum()),
                    inputs_sha256=inputs, python=platform.python_version(), numpy=np.__version__,
                    pandas=pd.__version__, xgboost=xgboost.__version__, seconds=round(time.time() - t0, 1))
    with open(f"{out}/run_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    if not args.skip_evaluation:
        from . import geo, report
        if args.population == "census":
            args.geo = args.geo or (args.census_bundle or f"{out}/census_bundle")
            if geo.load_relationships(args.geo) is None:
                try:
                    geo.fetch_relationships(args.geo, states=("53",), log=log)
                except Exception as e:                             # offline: the check is skipped and reported
                    log(f"tract-to-PUMA files could not be downloaded ({type(e).__name__}); the diary-by-PUMA check is skipped")
        records = {y: bundle.records(y) for y in args.years} if bundle is not None else None
        report.write_evaluation(out, args, survey, survey_2022, diary, model, draws, tracts_all,
                                pd.DataFrame(metro_rows), manifest, opt, log, by_profile=by_profile,
                                tract_counts=tract_counts if args.population == "census" else {}, records=records)
    if getattr(args, "paper_outputs", None) and not args.skip_evaluation:
        from . import paper
        paper.build(out, args.data, args.paper_outputs, log=log)
    log(f"finished: {len(areas)} metros, {len(tracts_all):,} tract-years, {time.time() - t0:.0f}s -> {out}")
    return survey, diary, model, draws, tracts_all


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Residential delivery estimates by census tract")
    p.add_argument("--data", required=True, help="folder holding Data/ and Validation/")
    p.add_argument("--out", required=True, help="folder for results (created if missing)")
    p.add_argument("--population", choices=["census", "stored"], default="census",
                   help="census: build from ACS tables (needs internet); stored: rebuild from earlier population files")
    p.add_argument("--stored-dir", help="folder with <area>_population[_2021].csv files (for --population stored)")
    p.add_argument("--stored-seed", choices=["survey", "keep"], default="survey",
                   help="association between attributes when rebuilding stored files: from the travel survey "
                        "(default), or kept as in the stored files")
    p.add_argument("--census-bundle", help="folder written by fetch_census.py (default: <out>/census_bundle, "
                                           "downloaded if missing)")
    p.add_argument("--cache", help="folder for raw census downloads (default: <out>/census_cache)")
    p.add_argument("--geo", help="folder holding the tract-to-PUMA relationship files (default: the census bundle; "
                                 "downloaded there if missing). Used only for the diary-by-PUMA check")
    p.add_argument("--paper-outputs", metavar="DIR", help="also write the manuscript's numbers, tables and figures to DIR")
    p.add_argument("--metros", nargs="*", help="area names or metro codes to run (default: all)")
    p.add_argument("--years", nargs="*", type=int, default=[2019, 2021])
    p.add_argument("--n-boot", type=int, default=1000, help="replicates used for intervals")
    p.add_argument("--seed", type=int, default=20261223)
    p.add_argument("--loss", choices=["squared", "poisson"], default="squared",
                   help="loss of the tree model: squared error (as in the manuscript) or Poisson")
    p.add_argument("--local-adjustment", choices=["shrunk", "none", "raw"], default="shrunk",
                   help="metro factor: shrunk toward the average (default), none (national rates everywhere), "
                        "or raw (the metro's own ratio)")
    p.add_argument("--diary-weekdays", choices=["common", "all"], default="common",
                   help="diary days behind the year ratio: weekdays surveyed in every year (default) or all")
    p.add_argument("--shortlist-size", type=int, default=50, help="tracts on each screening shortlist for --example")
    p.add_argument("--integerize", action="store_true",
                   help="round the synthetic population to whole residents (truncate, replicate, sample)")
    p.add_argument("--reference", help="CSV of tract-level reference values to score the estimates against "
                                       "(columns: geoid or tract, value, optional year)")
    p.add_argument("--write-population", action="store_true", help="also write the tract-by-profile tables")
    p.add_argument("--skip-evaluation", action="store_true", help="write the estimates only")
    p.add_argument("--compare-with", help="folder of earlier website result files to compare the new estimates with")
    p.add_argument("--example", nargs="*", default=[], metavar="AREA|YEAR|TRACT|TRACT...",
                   help="tracts to report in detail, for example "
                        "'New York-Newark-Jersey City, NY-NJ|2021|Census Tract 165, New York County, New York'")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.population == "stored" and not args.stored_dir:
        raise SystemExit("--population stored needs --stored-dir")
    run(args)


if __name__ == "__main__":
    main(sys.argv[1:])
