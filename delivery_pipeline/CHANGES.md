# Changes

## 3.0.0 (23 December 2026)

Estimates are unchanged from 2.0.0: tract estimates and intervals agree to floating-point rounding, and the 24 evaluation
tables of 2.0.0 are reproduced exactly.

Added
- `dp/validate.py`: two checks against observations the estimates did not use.
  - Diary survey by home PUMA in the Seattle region against the tract estimates summed to the same PUMAs
    (`evaluation/diary_by_home_puma*.csv`).
  - Observed over expected deliveries by class of the respondent's home tract in the 2017 travel survey, and the held-out
    accuracy the classes would add to the tree model (`evaluation/home_tract_class_residuals.csv`,
    `evaluation/cv_with_home_tract_classes.csv`).
- `dp/geo.py`: Census relationship files that link 2010 and 2020 tracts to 2010 PUMAs (no key needed); `fetch_census.py`
  stores them in the census bundle.
- `dp/paper.py`, `make_paper_outputs.py` and the option `--paper-outputs DIR`: the manuscript's numbers (`numbers.tex`,
  `numbers.csv`), generated tables (`tab_*.tex`) and figures (`fig*.png`).
- `dp/paper.py`: the estimated total for New York City (its five counties) beside the published total of Yang, Landes
  and Chow (2024), as the numbers `Nyc*`.
- Loaders: `nhts.load_2017(tract_classes=True)` and a `puma` column in `psrc.load`.
- Tests: `tests/test_validate.py`, `tests/test_paper.py`.

Changed (24 December 2026, layout only)
- `dp/paper.py`: the table of results by metropolitan area (`tab_metros.tex`) is written with two-line column headings and a
  name column of fixed width, so that it fits an upright page.
- `dp/paper.py`: the figures are drawn in DejaVu Sans, the font that Matplotlib carries, with the line widths, tick sizes and
  panel-letter positions of the manuscript's figures. They no longer depend on the fonts of the machine, and the five files
  are the manuscript's figures pixel for pixel. In the earlier files a wider font ran an axis label of `fig4_checks.png`
  past the lower edge.
- No value changes: `numbers.tex`, `numbers.csv` and the other eight tables are identical.

## 2.0.0 (23 December 2026)

Rebuilt pipeline: national reference rates, shrunk metro factor, year ratio from the diary survey, census-based synthetic
population of household residents aged 16 or older, bootstrap intervals, evaluation tables.
