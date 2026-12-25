# Delivery estimates by census tract: pipeline v3

One command takes the survey files and census tables to tract-level estimates of online
purchases delivered to residents, with intervals, website files and the evaluation tables.
Version 3 adds two checks against outside observations and a step that writes every number,
table and figure the manuscript quotes. It replaces `research_introductory.py`, `research_introductory_nn.py`, `IPF.ipynb`,
`Modify_modeling.ipynb` and the validation notebooks with a single tested implementation.

## Run it

```bash
pip install -r requirements.txt          # or requirements-lock.txt for the exact versions of the December run

# A. Full run: census tables are downloaded once, then everything else is offline
export CENSUS_API_KEY=your_key            # needed for data requests; read from the environment, never written to a file
python run_pipeline.py --data /path/to/project_folder --out results_v3 --population census

# B. Without internet: rebuild from the population files written by the earlier scripts
python run_pipeline.py --data /path/to/project_folder --out results_v3 \
    --population stored --stored-dir /path/to/project_folder/Website/Result \
    --compare-with /path/to/project_folder/Website/Result
```

`--data` is the project folder holding `Data/` (NHTS 2017 person file, PSRC day and person
files, county-to-metro table) and `Validation/` (NHTS 2022 person file, optional).
All 52 metros and both years take about a minute and a half once the inputs are local; the one-time
census download takes about seven minutes.

In Colab: mount Drive, `%env CENSUS_API_KEY=...`, then run command A with the Drive paths.

To download the census inputs on one machine and run elsewhere:

```bash
python fetch_census.py --data /path/to/project_folder --out census_bundle     # about 250 requests
python run_pipeline.py --data ... --out results_v3 --population census --census-bundle census_bundle
```

The bundle is a few megabytes (tract counts and a 96-cell summary of the microdata per state).
The bundle from the 23 December 2026 run is delivered with the results, so command A can be
repeated offline by adding `--census-bundle census_bundle`.

To regenerate the manuscript's numbers, tables and figures from a finished run:

```bash
python make_paper_outputs.py --run results_v3 --data /path/to/project_folder --out paper/generated
```

or add `--paper-outputs paper/generated` to the run command. `numbers.tex` defines one LaTeX macro
per number quoted in the text (`\vMetros`, `\vTransferErr`, ...), `numbers.csv` lists each macro with
its value and the result file it comes from, `tab_*.tex` are the generated table bodies and
`fig*.png` the figures. The manuscript reads these files, so a changed option changes the text
after one run and one compile.

Useful options: `--metros 42660 35620` (codes or names), `--years 2019 2021`, `--n-boot 1000`,
`--seed`, `--write-population`, `--reference file.csv`, `--example "AREA|YEAR|TRACT|TRACT"`,
`--shortlist-size 50`, `--skip-evaluation`. `python run_pipeline.py --help` lists all.

Method choices, each with a switch so that the alternative can be reproduced:

| Choice | Default | Alternative | Effect of the alternative on the December run |
|---|---|---|---|
| Metro factor | `--local-adjustment shrunk` | `none` (national rates everywhere) or `raw` (each metro's own ratio) | Metro totals change by -9% to +14% (`none`) or -18% to +36% (`raw`); tract ranking within a metro does not change |
| Diary days for the year ratio | `--diary-weekdays common` | `all` | 2021 totals 2.5% lower |
| Loss of the tree model | `--loss squared` | `poisson` | Tract estimates within 0.4% |
| Whole-number rounding of the population | off | `--integerize` | Tract estimates within 0.8% |

## Method

A profile is one combination of six attributes of a person aged 16 or older: aged 65+, female,
bachelor's degree or higher, household has a vehicle, household includes a member under 18,
household income (under $75,000, $75,000 to $149,999, $150,000 or more). There are 96.

**Rates.** `rate(metro, year, profile) = reference(profile) x factor(metro) x ratio(year)`

- *Reference*: gradient boosted trees (XGBoost, squared-error loss, survey weights) on NHTS 2017,
  outcome `DELIVER` (online purchases delivered in the past 30 days). Tree depth, number of trees
  and minimum leaf size were chosen by cross-validation with households held out together.
- *Metro factor*: observed deliveries of the metro's respondents divided by what the reference
  expects for people with their profiles, shrunk toward the average of the 52 identified metros
  (empirical Bayes). A metro with few respondents stays close to the average; a metro with none
  gets the average.
- *Year ratio*: change in deliveries per diary day in the PSRC survey (2017, 2019, 2021), from a
  Poisson regression on the six attributes and year, using weekdays surveyed in every year.

**Population.** Residents by tract and profile, by iterative proportional fitting.

- `--population census`: household residents aged 16+. Age by sex by education is fitted jointly
  (ACS B15001, with B23001 for ages 16-17); vehicle (B08201), member under 18 (B11005) and income
  (B19001) are household tables converted to residents with the average number of residents aged
  16+ per household in each category, from the ACS 1-year microdata of the metro's states. The seed
  is the same microdata. Variables are located by their labels and the choice is saved in the
  bundle. Tracts where group quarters exceed 10% of the population are flagged.
- `--population stored`: margins are recovered from the earlier population files, the income margin
  is corrected, and attribute associations are taken from the travel survey. The universe stays
  all residents, as in those files.

**Estimate and interval.** Tract estimate = sum over profiles of residents x rate. For the interval,
households in NHTS and respondents in PSRC are resampled 1,000 times, every step is refitted, and
the 2.5th and 97.5th percentiles are reported. The interval covers uncertainty in the rates; the
population is taken as given.

## Outputs (`--out`)

| File | Content |
|---|---|
| `tracts/tract_estimates.csv` | One row per tract and year: residents, estimate, lower, upper, per-resident rate, ranks (and GEOID and flags in census mode) |
| `tracts/metro_summary.csv` | Metro totals with intervals, factor, year ratio, sensitivity to the 2022 profile pattern |
| `tracts/population_diagnostics.csv` | Fit of the synthetic population per metro and year |
| `rates/reference_rates.csv` | The 96 reference rates with respondents per profile and intervals |
| `rates/metro_factors.csv` | Respondents, raw ratio, weight on local data, shrunk factor per metro |
| `rates/year_ratios.csv` | Year ratios with intervals |
| `site/Result/*.csv` | The files that the website reads (`_prediction` and `_CTresult`). In census mode the third row of `_CTresult` is household residents aged 16 or older, and the page labels it so |
| `evaluation/*.csv` | Tables listed below |
| `summary.md` | The main numbers of the run in plain language |
| `run_manifest.json` | Options, seed, software versions, checksums of the input files |

Evaluation tables, by the question they answer:

| Question | Table |
|---|---|
| Which data and weights does each model use? | `model_table` |
| Who is in each sample, and in the synthetic population? | `covariate_distributions`, `outcome_by_attribute` |
| How well do the models predict held-out people and profiles? (replaces Table 2) | `cv_reference_models` |
| Which way of using local data works best? How much local data is needed? | `cv_local_adjustment`, `local_data_learning_curve` |
| Do rates carry over to a metro left out of fitting? Where do they fail? | `transfer_leave_one_metro_out` |
| Does the 2017 pattern hold in 2022? | `temporal_2022_summary`, `temporal_2022_profiles`, `temporal_2022_growth_by_attribute` |
| Do the diary survey and the travel survey agree? | `diary_consistency_manuscript_test` (the test as the manuscript words it), `diary_consistency_summary`, `diary_consistency_profiles` |
| What does the diary survey contain by year, and how sensitive is the year ratio? | `diary_by_year`, `year_ratio_sensitivity` |
| How do deliveries split by type? | `category_shares` |
| How many respondents stand behind each profile's rate? | `profile_support`, `rates/reference_rates.csv` |
| Which attributes drive the rates? | `shap_summary`, `shap_by_profile`, `feature_effects` |
| Does the ranking of tracts differ from a ranking by population? | `ranking_vs_residents` |
| Example tracts and a screening shortlist (with `--example`) | `example_tracts`, `example_shortlist` |
| Does an independent survey see more deliveries where the estimates are higher? (Seattle region, by home PUMA; needs the tract-to-PUMA files, downloaded once into the census bundle) | `diary_by_home_puma`, `diary_by_home_puma_summary`, `diary_by_home_puma_thirds` |
| What do the six attributes leave out? Observed over expected deliveries by class of the respondent's home tract | `home_tract_class_residuals`, `cv_with_home_tract_classes` |
| How do the results compare with the earlier ones? (with `--compare-with`) | `old_vs_new`, `old_to_new_steps` |
| How do estimates and intervals score against tract-level reference values? (with `--reference`) | `reference_comparison` |

## What changed from the earlier scripts

| Earlier scripts | Now |
|---|---|
| Children flag mis-coded from `LIF_CYC` (about half of respondents flagged) | Household has a member under 18, from the life-cycle code and listed ages |
| "College" meant some college in training and bachelor's in the census margin | Bachelor's or higher everywhere |
| Each metro trained almost entirely on its own respondents (119 in the smallest) | National reference with a shrunk metro factor |
| Two code paths (47 metros one way, 3 another), survey weights only in one | One path, survey weights throughout |
| Year change added to rates in mismatched units (per day added to per 30 days) | Year ratio, applied multiplicatively |
| Low-income margin equal to total minus high (middle counted twice) | Low, middle, high from the income table |
| Margins in mixed units (persons, households, workers); all ages | One unit, residents aged 16+ (census mode) |
| Microdata seed: household type used as a children flag, unweighted, all ages | Member under 18 computed from the household, person weights, ages 16+ (census mode) |
| Range = floor/ceil band around the estimate | Bootstrap interval, as the manuscript describes |
| No random seeds | Seeded and repeatable; the Census API key is read from the environment |

## Limits to state when reporting results

- The year ratio comes from one region (Seattle). Its 2021 value (2.04) is close to the national
  growth from NHTS 2017 to NHTS 2022 (2.10), which was not used for fitting.
- One ratio per year is applied to every profile. In the 2022 survey, growth was higher for people
  aged 65+, without a degree and with lower income; `tracts/metro_summary.csv` shows how little the
  tract ranking moves when the 2022 pattern is used instead.
- Survey weights are not used for the year ratio because they cut the effective diary sample from
  6,796 to about 1,000; `evaluation/year_ratio_sensitivity.csv` shows the weighted values.
- Intervals do not include census sampling error or the choice of model.
- Tract boundaries differ between the 2019 and 2021 census tables, so the two years cannot be
  compared tract by tract.
- Income tiers use the same dollar cut-offs in the 2017 survey and in the 2019 and 2021 census tables.
  Prices rose about 4% and 11% over those spans, which moves some households up a tier and raises
  the estimates slightly.
- In stored mode, residents under 16 and group-quarters residents are still counted. On the same
  tracts the census-based totals are 20% lower.
- The travel survey covers 52 metros. Census mode runs all 52; stored mode has the 50 of the earlier website files
  (Cleveland's metro code changed and Connecticut's counties were replaced, both handled in `metros.py`).

## Tests

```bash
python -m pytest tests -q                                   # 40 tests, no data needed
DP_TEST_DATA=/path/to/project_folder python -m pytest tests -q   # adds 2 end-to-end tests
```

The census code is tested against a stand-in for the Census API built from a made-up population
with known answers (`tests/fake_census.py`), including the label lookup, the cache, and a full
offline run. The census step was also run against the live API on 23 December 2026 for all 52
metros and both years; one tract was then recomputed by hand with the `ipfn` package and matched.

## Census API key

The key is read from the `CENSUS_API_KEY` environment variable and is sent only with requests to
the Census API. It is not written to this package, the results, the census bundle or the logs.
