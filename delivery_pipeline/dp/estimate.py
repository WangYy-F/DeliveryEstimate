"""Tract totals with intervals, and files in the layout the website reads."""
import numpy as np
import pandas as pd

from .config import GRID, KEYS


def tract_table(names: list, table: np.ndarray, rate: np.ndarray, rate_draws: np.ndarray, level: float = 0.95) -> pd.DataFrame:
    """One row per tract.

    estimate      expected deliveries to residents in 30 days: sum over profiles of residents x rate
    lower, upper  interval for that expected total from the rate replicates; the population is
                  taken as given, so the interval does not include census sampling error
    """
    residents = table.sum(axis=1)
    est = table @ rate
    draws = table @ rate_draws.T
    a = (1.0 - level) / 2.0
    lo, hi = np.quantile(draws, [a, 1.0 - a], axis=1)
    per = np.divide(est, residents, out=np.full(len(est), np.nan), where=residents > 0)
    out = pd.DataFrame({"tract": names, "residents": residents, "estimate": est, "lower": lo, "upper": hi,
                        "per_resident": per})
    out["rank_by_total"] = out["estimate"].rank(ascending=False, method="min").astype(int)
    out["rank_by_residents"] = out["residents"].rank(ascending=False, method="min").astype(int)
    out["rank_per_resident"] = out["per_resident"].rank(ascending=False, method="min", na_option="bottom").astype(int)
    return out


def metro_summary(tracts: pd.DataFrame, table: np.ndarray, rate_draws: np.ndarray, level: float = 0.95) -> dict:
    total_draws = table.sum(axis=0) @ rate_draws.T
    a = (1.0 - level) / 2.0
    res, est = tracts["residents"].sum(), tracts["estimate"].sum()
    return {"tracts": len(tracts), "residents": res, "estimate": est,
            "lower": float(np.quantile(total_draws, a)), "upper": float(np.quantile(total_draws, 1 - a)),
            "per_resident": est / res,
            "per_resident_p10": float(tracts["per_resident"].quantile(0.10)),
            "per_resident_p90": float(tracts["per_resident"].quantile(0.90))}


def site_prediction(rate: np.ndarray, table: np.ndarray) -> pd.DataFrame:
    """`<area>_prediction.csv`: rate per profile and metro-wide residents in the profile."""
    out = GRID[KEYS].copy()
    out["result"] = rate
    out["total"] = table.sum(axis=0)
    return out


def site_tract_result(tracts: pd.DataFrame) -> pd.DataFrame:
    """`<area>_CTresult.csv`: one column per tract; rows are lower, upper, residents.

    The page splits lines on commas, so commas in tract names become hyphens (as in the earlier files).
    """
    cols = [n.replace(", ", "-").replace(",", "-") for n in tracts["tract"]]
    return pd.DataFrame([tracts["lower"].values, tracts["upper"].values, tracts["residents"].values], columns=cols)
