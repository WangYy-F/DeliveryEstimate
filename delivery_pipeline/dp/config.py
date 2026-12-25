"""Shared definitions: the 96 profiles, their order, and run options.

A profile is one combination of six attributes of a person aged 16 or older:

    age  1 = aged 65 or older
    sex  1 = female
    edu  1 = bachelor's degree or higher
    car  1 = household has at least one vehicle
    cyc  1 = household includes a member under 18
    inc  0 = household income under $75,000, 1 = $75,000 to $149,999, 2 = $150,000 or more

The short names and the row order are those of the files the website reads
(`*_prediction.csv`), so the outputs can replace those files directly.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

KEYS = ["age", "sex", "edu", "car", "cyc", "inc"]
N_LEVELS = (2, 2, 2, 2, 2, 3)
SHAPE = N_LEVELS                      # tensor layout used for raking
N_PROFILES = int(np.prod(N_LEVELS))   # 96
YEARS = (2019, 2021)
BASE_YEAR = 2017                      # year of the NHTS rates


def profile_grid() -> pd.DataFrame:
    """The 96 profiles in website order: binary attributes run 1 then 0, income runs 0, 1, 2."""
    rows = [(a, s, e, c, y, i)
            for a in (1, 0) for s in (1, 0) for e in (1, 0) for c in (1, 0) for y in (1, 0) for i in (0, 1, 2)]
    return pd.DataFrame(rows, columns=KEYS)


GRID = profile_grid()


def profile_index(age, sex, edu, car, cyc, inc) -> np.ndarray:
    """Row number (0..95) of each record's profile in `GRID`."""
    idx = (1 - np.asarray(age))
    for v in (sex, edu, car, cyc):
        idx = idx * 2 + (1 - np.asarray(v))
    return (idx * 3 + np.asarray(inc)).astype(int)


def level_positions(dim: int) -> list:
    """For attribute number `dim`, the profile rows that fall in each tensor slot.

    Slot 0 of a binary attribute is value 1 (as in `GRID`); income slots are 0, 1, 2.
    """
    key = KEYS[dim]
    values = (1, 0) if N_LEVELS[dim] == 2 else (0, 1, 2)
    return [np.where(GRID[key].values == v)[0] for v in values]


@dataclass
class Options:
    seed: int = 20261223
    n_boot: int = 1000
    # reference (national) rate model, fitted on the 96 profile cells
    # Settings chosen by household-grouped cross-validation (evaluation/cv_reference_models.csv).
    # "squared" is the squared-error loss described in the manuscript; "poisson" scores the same
    # and keeps rates positive by construction. With squared error, a negative rate (possible
    # only for profiles with almost no respondents) is set to zero and counted in the manifest.
    loss: str = "squared"
    n_estimators: int = 100
    max_depth: int = 4
    learning_rate: float = 0.05
    min_child_weight: float = 100.0

    @property
    def xgb_params(self) -> dict:
        objective = {"squared": "reg:squarederror", "poisson": "count:poisson"}[self.loss]
        return dict(n_estimators=self.n_estimators, max_depth=self.max_depth, learning_rate=self.learning_rate,
                    min_child_weight=self.min_child_weight, reg_lambda=1.0, objective=objective, tree_method="exact")

    level: float = 0.95               # coverage of the reported intervals
    # How a metro's rates relate to the national reference:
    #   "shrunk"  reference x metro factor shrunk toward the average (default; lowest held-out error)
    #   "none"    reference rates everywhere (pooled national rates)
    #   "raw"     reference x the metro's own ratio, without shrinkage
    local_adjustment: str = "shrunk"
    # Diary days used for the year ratio: "common" = weekdays surveyed in every year; "all" = every surveyed day
    diary_weekdays: str = "common"
    raking_tol: float = 1e-9
    raking_max_iter: int = 500
    seed_floor: float = 1e-6          # keeps empty seed cells from blocking the fit
