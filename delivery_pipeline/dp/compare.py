"""Checks that use the tract results themselves."""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .config import GRID, KEYS, N_PROFILES, profile_index


def _top(values: np.ndarray, share: float = 0.10) -> set:
    k = max(1, int(round(len(values) * share)))
    return set(np.argsort(-values)[:k])


def ranking_vs_residents(tracts: pd.DataFrame, min_residents: float = 100) -> pd.DataFrame:
    """Does ranking tracts by estimated deliveries differ from ranking them by population?"""
    rows = []
    for (area, year), t in tracts.groupby(["area", "year"]):
        t = t[t["residents"] >= min_residents]
        est, res, per = t["estimate"].values, t["residents"].values, t["per_resident"].values
        a, b = _top(est), _top(res)
        dec_e = pd.qcut(pd.Series(est).rank(method="first"), 10, labels=False)
        dec_r = pd.qcut(pd.Series(res).rank(method="first"), 10, labels=False)
        rows.append(dict(area=area, year=year, tracts=len(t), spearman_total_vs_residents=spearmanr(est, res)[0],
                         top_decile_overlap=len(a & b) / len(a),
                         share_moving_a_decile_or_more=float(np.mean(np.abs(dec_e - dec_r) >= 1)),
                         per_resident_p10=np.quantile(per, 0.10), per_resident_median=np.median(per),
                         per_resident_p90=np.quantile(per, 0.90),
                         p90_over_p10=np.quantile(per, 0.90) / np.quantile(per, 0.10)))
    return pd.DataFrame(rows)


def feature_effects(reference: np.ndarray, weight_share: np.ndarray, draws: np.ndarray = None) -> pd.DataFrame:
    """Rate for each level of each attribute with the other five held at their national mix."""
    rows = []
    for k in KEYS:
        for v in sorted(GRID[k].unique()):
            g = GRID.copy()
            g[k] = v
            idx = profile_index(*[g[c].values for c in KEYS])
            row = dict(attribute=k, level=int(v), rate_other_attributes_at_national_mix=float(reference[idx] @ weight_share),
                       share_of_people=float(weight_share[GRID[k].values == v].sum()))
            if draws is not None:
                d = draws[:, idx] @ weight_share
                row["lower"], row["upper"] = float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))
            rows.append(row)
    out = pd.DataFrame(rows)
    base = out.groupby("attribute")["rate_other_attributes_at_national_mix"].transform("first")
    out["ratio_to_first_level"] = out["rate_other_attributes_at_national_mix"] / base
    return out


def load_earlier(stored_dir: str, area: str, year: int):
    """Earlier point estimates and bands for one metro -> DataFrame indexed by tract name."""
    suffix = "" if year == 2019 else f"_{year}"
    paths = [f"{stored_dir}/{area}_{kind}{suffix}.csv" for kind in ("population", "prediction", "CTresult")]
    if not all(os.path.exists(p) for p in paths):
        return None
    pop = pd.read_csv(paths[0]).drop(columns=KEYS)
    rate = pd.read_csv(paths[1])["result"].values
    band = pd.read_csv(paths[2])
    out = pd.DataFrame({"old_residents": pop.sum(axis=0).values, "old_estimate": pop.values.T @ rate}, index=pop.columns)
    key = pd.Index([c.replace(", ", "-").replace(",", "-") for c in pop.columns])
    b = band.T
    b.columns = ["old_lower", "old_upper", "band_residents"]
    b = b[~b.index.duplicated()]
    out["old_lower"] = b["old_lower"].reindex(key).values.astype(float)
    out["old_upper"] = b["old_upper"].reindex(key).values.astype(float)
    return out


def old_vs_new(stored_dir: str, tracts: pd.DataFrame, min_residents: float = 100) -> pd.DataFrame:
    rows = []
    for (area, year), t in tracts.groupby(["area", "year"]):
        old = load_earlier(stored_dir, area, year)
        if old is None:
            continue
        m = t.set_index("tract").join(old, how="inner")
        m = m[m["residents"] >= min_residents]
        oe, ne = m["old_estimate"].values, m["estimate"].values
        op, npr = oe / m["old_residents"].values, m["per_resident"].values
        a, b = _top(oe), _top(ne)
        has_band = m["old_lower"].notna() & m["old_upper"].notna()
        mb = m[has_band]
        rows.append(dict(area=area, year=year, tracts=len(m), old_total=oe.sum(), new_total=ne.sum(),
                         total_new_over_old=ne.sum() / oe.sum(),
                         old_per_resident=oe.sum() / m["old_residents"].sum(), new_per_resident=ne.sum() / m["residents"].sum(),
                         new_over_old=(ne.sum() / m["residents"].sum()) / (oe.sum() / m["old_residents"].sum()),
                         spearman_totals=spearmanr(oe, ne)[0], spearman_per_resident=spearmanr(op, npr)[0],
                         top_decile_overlap=len(a & b) / len(a),
                         old_band_halfwidth_pct=100 * float(np.median((mb["old_upper"] - mb["old_lower"]) / 2 / mb["old_estimate"])),
                         new_interval_halfwidth_pct=100 * float(np.median((m["upper"] - m["lower"]) / 2 / m["estimate"])),
                         new_estimate_inside_old_band=float(((mb["estimate"] >= mb["old_lower"]) & (mb["estimate"] <= mb["old_upper"])).mean())))
    return pd.DataFrame(rows)


def example(tracts: pd.DataFrame, stored_dir: str, area: str, year: int, names: list, min_residents: float = 100) -> pd.DataFrame:
    """Old and new numbers for named tracts, each and combined, with their ranks in the metro."""
    t = tracts[(tracts["area"] == area) & (tracts["year"] == year)]
    t = t[t["residents"] >= min_residents].copy()
    old = load_earlier(stored_dir, area, year) if stored_dir else None
    rows = []
    sel = t[t["tract"].isin(names)]
    for _, r in sel.iterrows():
        row = dict(tract=r["tract"], residents=r["residents"], estimate=r["estimate"], lower=r["lower"], upper=r["upper"],
                   per_resident=r["per_resident"], rank_by_total=int((t["estimate"] > r["estimate"]).sum()) + 1,
                   rank_by_residents=int((t["residents"] > r["residents"]).sum()) + 1,
                   rank_per_resident=int((t["per_resident"] > r["per_resident"]).sum()) + 1, tracts_ranked=len(t))
        if old is not None and r["tract"] in old.index:
            o = old.loc[r["tract"]]
            row.update(old_estimate=o["old_estimate"], old_lower=o["old_lower"], old_upper=o["old_upper"])
        rows.append(row)
    if len(sel) > 1:
        tot = dict(tract="combined", residents=sel["residents"].sum(), estimate=sel["estimate"].sum(),
                   lower=sel["lower"].sum(), upper=sel["upper"].sum(),
                   per_resident=sel["estimate"].sum() / sel["residents"].sum(), tracts_ranked=len(t))
        if old is not None:
            o = old.reindex(sel["tract"])
            tot.update(old_estimate=o["old_estimate"].sum(), old_lower=o["old_lower"].sum(), old_upper=o["old_upper"].sum())
        rows.append(tot)
    out = pd.DataFrame(rows)
    out["metro_per_resident"] = t["estimate"].sum() / t["residents"].sum()
    return out


def old_to_new_steps(stored_dir: str, areas: pd.DataFrame, years: list, model, survey_seed: np.ndarray) -> pd.DataFrame:
    """Where the change from the earlier results comes from, one correction at a time.

    Totals for each metro and year under: the earlier files; re-estimated rates without any year
    change; with the year ratio; with the income margin corrected; with attribute associations
    taken from the travel survey. Each step keeps everything before it.
    """
    from . import population
    rows = []
    for _, a in areas.iterrows():
        for year in years:
            suffix = "" if year == 2019 else f"_{year}"
            path = f"{stored_dir}/{a.area}_population{suffix}.csv"
            rate_path = f"{stored_dir}/{a.area}_prediction{suffix}.csv"
            if not (os.path.exists(path) and os.path.exists(rate_path)):
                continue
            _, stored = population.load_stored(path)
            old_rate = pd.read_csv(rate_path)["result"].values
            base = model.reference * model.factor(a.cbsa)
            new_rate = base * model.year_ratio[year]
            fixed = population.from_stored(stored)["table"]
            reseeded = population.from_stored(stored, seed=survey_seed)["table"]
            rows.append(dict(area=a.area, cbsa=a.cbsa, year=year, residents=stored.sum(),
                             earlier=float((stored @ old_rate).sum()),
                             rates_re_estimated=float((stored @ base).sum()),
                             with_year_ratio=float((stored @ new_rate).sum()),
                             with_income_margin=float((fixed @ new_rate).sum()),
                             with_survey_associations=float((reseeded @ new_rate).sum())))
    return pd.DataFrame(rows)


def against_reference(tracts: pd.DataFrame, reference: pd.DataFrame, level: float = 0.95) -> pd.DataFrame:
    """Score the estimates against tract-level reference values supplied by the user.

    reference  columns `geoid` or `tract`, `value`, and optionally `year`
    Also scores a baseline that spreads each metro's reference total over tracts by residents.
    The interval score (Gneiting and Raftery, 2007) is lower for intervals that are narrow and
    contain the reference value.
    """
    key = "geoid" if "geoid" in reference.columns and "geoid" in tracts.columns else "tract"
    on = [key] + (["year"] if "year" in reference.columns else [])
    m = tracts.merge(reference[on + ["value"]], on=on, how="inner")
    alpha = 1 - level
    rows = []
    for (area, year), g in m.groupby(["area", "year"]):
        v, e = g["value"].values.astype(float), g["estimate"].values
        base = v.sum() * g["residents"].values / g["residents"].sum()
        lo, hi = g["lower"].values, g["upper"].values
        score = (hi - lo) + (2 / alpha) * np.clip(lo - v, 0, None) + (2 / alpha) * np.clip(v - hi, 0, None)
        res = g["residents"].values
        ok = res > 0
        per_e, per_v = e[ok] / res[ok], v[ok] / res[ok]
        top_v, top_e, top_b = _top(v), _top(e), _top(base)
        rows.append(dict(area=area, year=year, tracts_matched=len(g), reference_total=v.sum(), estimate_total=e.sum(),
                         spearman=spearmanr(e, v)[0], mae=np.mean(np.abs(e - v)), rmse=np.sqrt(np.mean((e - v) ** 2)),
                         top_decile_overlap=len(top_e & top_v) / len(top_v),
                         baseline_top_decile_overlap=len(top_b & top_v) / len(top_v),
                         per_resident_spearman=spearmanr(per_e, per_v)[0],
                         per_resident_top_decile_overlap=len(_top(per_e) & _top(per_v)) / len(_top(per_v)),
                         interval_coverage=float(np.mean((v >= lo) & (v <= hi))), mean_interval_score=float(score.mean()),
                         baseline_spearman=spearmanr(base, v)[0], baseline_mae=np.mean(np.abs(base - v)),
                         baseline_rmse=np.sqrt(np.mean((base - v) ** 2)),
                         # shares remove the level difference between the two sources
                         share_mae_model=np.mean(np.abs(e / e.sum() - v / v.sum())),
                         share_mae_baseline=np.mean(np.abs(base / base.sum() - v / v.sum()))))
    return pd.DataFrame(rows)


def shortlist(tracts: pd.DataFrame, area: str, year: int, size: int = 50, min_residents: float = 100) -> pd.DataFrame:
    """Screening shortlist for one metro: the `size` tracts with the most estimated deliveries,
    beside the `size` tracts with the most residents. Rows are tracts on either list."""
    t = tracts[(tracts["area"] == area) & (tracts["year"] == year) & (tracts["residents"] >= min_residents)].copy()
    t["rank_by_total"] = t["estimate"].rank(ascending=False, method="min").astype(int)
    t["rank_by_residents"] = t["residents"].rank(ascending=False, method="min").astype(int)
    t["on_estimate_shortlist"] = t["rank_by_total"] <= size
    t["on_population_shortlist"] = t["rank_by_residents"] <= size
    keep = t[t["on_estimate_shortlist"] | t["on_population_shortlist"]].sort_values("rank_by_total")
    cols = [c for c in ("geoid", "tract") if c in keep.columns] + ["residents", "estimate", "lower", "upper", "per_resident",
            "rank_by_total", "rank_by_residents", "on_estimate_shortlist", "on_population_shortlist"]
    out = keep[cols].copy()
    out.insert(0, "year", year); out.insert(0, "area", area)
    return out
