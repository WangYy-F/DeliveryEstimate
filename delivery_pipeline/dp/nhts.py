"""National Household Travel Survey: load respondents and code the six attributes.

Outcome: DELIVER, the number of times the respondent purchased something online for
delivery in the past 30 days. It is asked of persons aged 16 or older.

The children flag follows the paper's definition (household includes a member under 18).
It is built from the household life-cycle code and the ages of listed members:
  codes 3-6 (youngest child 0-15)            -> 1
  codes 7-8 (youngest child 16-21)           -> 1 only if a listed member is 16 or 17
  codes 1, 2, 9, 10 (no children)            -> 0
"""
import numpy as np
import pandas as pd

from .config import KEYS, profile_index

_COLS = ["HOUSEID", "PERSONID", "R_AGE", "R_SEX", "EDUC", "HHVEHCNT", "HHFAMINC", "LIF_CYC", "DELIVER", "WTPERFIN"]


def _child_flag(per: pd.DataFrame) -> pd.Series:
    under18 = per.loc[per["R_AGE"].between(0, 17)].groupby("HOUSEID").size()
    any_u18 = per["HOUSEID"].map(under18).fillna(0).gt(0)
    return (per["LIF_CYC"].isin([3, 4, 5, 6]) | (per["LIF_CYC"].isin([7, 8]) & any_u18)).astype(int)


def _code(per: pd.DataFrame, college_min: int, extra=()) -> pd.DataFrame:
    """Keep respondents aged 16+ with a valid count and complete attributes."""
    per = per.copy()
    per["cyc"] = _child_flag(per)
    ok = ((per["R_AGE"] >= 16) & (per["DELIVER"] >= 0) & per["R_SEX"].isin([1, 2]) & (per["EDUC"] >= 1)
          & (per["HHFAMINC"] >= 1) & (per["LIF_CYC"] >= 1) & (per["HHVEHCNT"] >= 0) & (per["WTPERFIN"] > 0))
    d = per.loc[ok]
    out = pd.DataFrame({
        "age": (d["R_AGE"] >= 65).astype(int),
        "sex": (d["R_SEX"] == 2).astype(int),
        "edu": (d["EDUC"] >= college_min).astype(int),
        "car": (d["HHVEHCNT"] >= 1).astype(int),
        "cyc": d["cyc"].astype(int),
        "inc": np.select([d["HHFAMINC"] <= 6, d["HHFAMINC"] <= 9], [0, 1], default=2),
        "y": d["DELIVER"].astype(float),
        "w": d["WTPERFIN"].astype(float),
        "hh": d["HOUSEID"].values,
    })
    for c in extra:
        out[c] = d[c].values
    out["pid"] = profile_index(*[out[k].values for k in KEYS])
    return out.reset_index(drop=True)


# Class of the respondent's home census tract, as coded in the public file (-9 = not ascertained)
TRACT_CLASSES = {"HTPPOPDN": "popden",     # persons per square mile (class value)
                 "HTHTNRNT": "renter",     # percent of homes that are rented (class value)
                 "HTEEMPDN": "empden",     # workers per square mile (class value)
                 "URBRUR": "urban"}        # 1 = urban, 2 = rural


def load_2017(root: str, tract_classes: bool = False) -> pd.DataFrame:
    """NHTS 2017 public file. Adds `cbsa` (metro code, 'XXXXX' where suppressed).

    With `tract_classes`, the same respondents also carry the class of their home tract
    (`popden`, `renter`, `empden`, `urban`); these are used for a diagnostic only, never for rates.
    """
    extra = ["HH_CBSA"] + (list(TRACT_CLASSES) if tract_classes else [])
    per = pd.read_csv(f"{root}/Data/NHTS_person.csv", usecols=_COLS + extra, low_memory=False)
    out = _code(per, college_min=4, extra=tuple(extra))          # 4 = bachelor's, 5 = graduate degree
    return out.rename(columns={"HH_CBSA": "cbsa", **TRACT_CLASSES}).astype({"cbsa": str})


def load_2022(root: str) -> pd.DataFrame:
    """NHTS 2022 public file (no metro identifier). Education codes: 6 = bachelor's, 7-8 = higher."""
    cats = ["DELIV_GOOD", "DELIV_FOOD", "DELIV_GROC", "DELIV_PERS"]
    per = pd.read_csv(f"{root}/Validation/NHTS_Person_2022.csv", usecols=_COLS + cats, low_memory=False)
    return _code(per, college_min=6, extra=tuple(cats))


def weighted_mean(y, w) -> float:
    return float(np.sum(np.asarray(y) * np.asarray(w)) / np.sum(w))
