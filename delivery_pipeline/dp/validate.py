"""Two checks against observations that the estimates did not use.

1. `puma_validation`. In the Seattle region the diary survey records each respondent's home
   PUMA. Deliveries per person-day by PUMA are compared with the estimated deliveries per
   resident, summed from tracts to the same PUMAs. The estimates take one number per year
   from the diary (the year ratio) and nothing about where its respondents live, so the
   spatial pattern of the diary is an outside observation. The two sources count different
   things (deliveries per day; purchases per 30 days), so each is expressed relative to its
   regional mean.

2. `tract_type_residuals`. The travel survey reports the class of each respondent's home tract
   (population density, share of rented homes, worker density, urban or rural). These classes
   are not among the six attributes. Observed deliveries divided by the model's expectation,
   by class, show what the attributes leave out. `cv_with_tract_classes` adds the classes to
   the tree model to measure how much held-out accuracy they would buy.
"""
import numpy as np
import pandas as pd

from . import evaluate, rates
from .config import KEYS, N_PROFILES, Options, profile_index

MODEL_YEAR = {2017: 2019, 2019: 2019, 2021: 2021}     # estimate year compared with each diary year


def _wcorr(x, y, w):
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    cov = np.sum(w * (x - mx) * (y - my))
    den = np.sqrt(np.sum(w * (x - mx) ** 2) * np.sum(w * (y - my) ** 2))
    return cov / den if den > 0 else np.nan


def _wslope(x, y, w):
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    den = np.sum(w * (x - mx) ** 2)
    return np.sum(w * (x - mx) * (y - my)) / den if den > 0 else np.nan


def _relative(values, year, puma_code, n_puma, weight):
    """PUMA means of `values`, each observation first divided by its year's regional mean."""
    num = np.bincount(year, weights=weight * values, minlength=3)
    den = np.bincount(year, weights=weight, minlength=3)
    z = values / np.where(den > 0, num / np.maximum(den, 1e-300), 1.0)[year]
    return (np.bincount(puma_code, weights=weight * z, minlength=n_puma)
            / np.maximum(np.bincount(puma_code, weights=weight, minlength=n_puma), 1e-300))


def puma_validation(diary: pd.DataFrame, puma_estimates: pd.DataFrame, model, n_boot: int = 2000, seed: int = 0) -> dict:
    """Compare the diary survey with the estimates by home PUMA.

    diary            rows of `psrc.load` (person-days, with `puma`, `hh`, `year`, `y`, `w`)
    puma_estimates   output of `geo.tracts_to_pumas` for the diary's metro
    Returns `pumas` (one row per PUMA) and `summary` (one row per comparison).
    """
    rng = np.random.default_rng(seed)
    est = puma_estimates.assign(rate=puma_estimates["estimate"] / puma_estimates["residents"])
    pumas = sorted(set(est["puma"]) & set(diary["puma"]))
    d = diary[diary["puma"].isin(pumas)].reset_index(drop=True)
    code = {p: i for i, p in enumerate(pumas)}
    pc = d["puma"].map(code).values
    years = sorted(d["year"].unique())
    yc = d["year"].map({y: i for i, y in enumerate(years)}).values
    n_p = len(pumas)
    y = d["y"].values.astype(float)
    ones = np.ones(len(d))

    # the estimates' per-resident rate, relative to the region, for the model year of each diary year
    rel_model = np.empty((len(years), n_p))
    for i, yr in enumerate(years):
        e = est[est["year"] == MODEL_YEAR.get(int(yr), int(yr))].set_index("puma").reindex(pumas)
        rel_model[i] = e["rate"].values / (e["estimate"].sum() / e["residents"].sum())
    days = np.stack([np.bincount(pc[yc == i], minlength=n_p) for i in range(len(years))]).astype(float)
    model_rel = (days * rel_model).sum(0) / days.sum(0)
    obs_rel = _relative(y, yc, pc, n_p, ones)
    w = d["w"].fillna(0).values
    obs_rel_w = _relative(y, yc, pc, n_p, w)

    # what the respondents' own profiles would predict (income not reported: left out)
    has = d["inc_missing"].values == 0
    pid = profile_index(*[d[k].values for k in KEYS])
    ref = model.reference[pid]
    prof_rel = _relative(ref[has], yc[has], pc[has], n_p, ones[has])
    obs_rel_has = _relative(y[has], yc[has], pc[has], n_p, ones[has])
    days_has = np.bincount(pc[has], minlength=n_p).astype(float)

    hh = pd.factorize(d["hh"].values)[0]
    n_hh = hh.max() + 1
    third = np.argsort(np.argsort(model_rel)) * 3 // n_p               # 0 = lowest third of PUMAs by estimated rate

    def stats(pred, obs, wt):
        top, bottom = third == 2, third == 0
        return (_wcorr(pred, obs, wt), _wslope(pred, obs, wt),
                np.average(obs[top], weights=wt[top]) / np.average(obs[bottom], weights=wt[bottom]))

    comps = {
        "tract estimates summed to PUMAs vs diary, unweighted": (model_rel, obs_rel, days.sum(0)),
        "tract estimates summed to PUMAs vs diary, survey weights": (model_rel, obs_rel_w, days.sum(0)),
        "respondents' own profiles vs diary, unweighted": (prof_rel, obs_rel_has, days_has),
    }
    point = {k: stats(*v) for k, v in comps.items()}
    names = list(comps)
    boot = {k: np.empty((n_boot, 3)) for k in comps}
    obs_draws = {k: np.empty((n_boot, n_p)) for k in comps}
    for b in range(n_boot):
        m = rng.poisson(1.0, n_hh)[hh].astype(float)
        dd = np.stack([np.bincount(pc[yc == i], weights=m[yc == i], minlength=n_p) for i in range(len(years))])
        mr = (dd * rel_model).sum(0) / np.maximum(dd.sum(0), 1e-300)
        mh = m[has]
        draws = {names[0]: (mr, _relative(y, yc, pc, n_p, m), dd.sum(0)),
                 names[1]: (mr, _relative(y, yc, pc, n_p, m * w), dd.sum(0)),
                 names[2]: (_relative(ref[has], yc[has], pc[has], n_p, mh), _relative(y[has], yc[has], pc[has], n_p, mh),
                            np.bincount(pc[has], weights=mh, minlength=n_p))}
        for k, v in draws.items():
            boot[k][b] = stats(*v)
            obs_draws[k][b] = v[1]

    rows = []
    for k, (pred, obs, wgt) in comps.items():
        lo, hi = np.quantile(boot[k], [0.025, 0.975], axis=0)
        top, bottom = third == 2, third == 0
        # how much of the spread of the observed PUMA means is more than sampling noise
        noise = np.average(obs_draws[k].var(axis=0, ddof=1), weights=wgt)
        total = np.average((obs - np.average(obs, weights=wgt)) ** 2, weights=wgt)
        reliability = float(max(0.0, 1.0 - noise / total))
        rows.append(dict(comparison=k, pumas=n_p, diary_days=int(wgt.sum()),
                         correlation=point[k][0], correlation_low=lo[0], correlation_high=hi[0],
                         slope=point[k][1], slope_low=lo[1], slope_high=hi[1],
                         observed_top_vs_bottom_third=point[k][2], observed_top_vs_bottom_low=lo[2],
                         observed_top_vs_bottom_high=hi[2],
                         predicted_top_vs_bottom_third=float(np.average(pred[top], weights=wgt[top])
                                                             / np.average(pred[bottom], weights=wgt[bottom])),
                         predicted_p90_over_p10=float(np.quantile(pred, 0.9) / np.quantile(pred, 0.1)),
                         share_of_observed_spread_that_is_signal=reliability,
                         correlation_ceiling=float(np.sqrt(reliability)),
                         share_of_replicates_with_positive_slope=float((boot[k][:, 1] > 0).mean())))
    table = pd.DataFrame({"puma": pumas, "diary_days": days.sum(0).astype(int),
                          "households": pd.Series(d["hh"].values).groupby(pc).nunique().reindex(range(n_p)).values,
                          "observed_relative": obs_rel,
                          "observed_low": np.quantile(obs_draws[names[0]], 0.025, axis=0),
                          "observed_high": np.quantile(obs_draws[names[0]], 0.975, axis=0),
                          "observed_relative_weighted": obs_rel_w,
                          "observed_weighted_low": np.quantile(obs_draws[names[1]], 0.025, axis=0),
                          "observed_weighted_high": np.quantile(obs_draws[names[1]], 0.975, axis=0),
                          "estimated_relative": model_rel, "profile_relative": prof_rel,
                          "third_by_estimate": third + 1})
    for i, yr in enumerate(years):
        table[f"diary_days_{yr}"] = days[i].astype(int)
    # the same comparison in three groups of PUMAs, ordered by the estimated rate
    wt = days.sum(0)
    groups = []
    for t in range(3):
        g = third == t
        row = dict(third=t + 1, pumas=int(g.sum()), diary_days=int(wt[g].sum()),
                   estimated_relative=float(np.average(model_rel[g], weights=wt[g])))
        for label, key, obs in (("observed", names[0], obs_rel), ("observed_weighted", names[1], obs_rel_w)):
            d_b = (obs_draws[key][:, g] * wt[g]).sum(1) / wt[g].sum()
            row[label] = float(np.average(obs[g], weights=wt[g]))
            row[f"{label}_low"], row[f"{label}_high"] = (float(v) for v in np.quantile(d_b, [0.025, 0.975]))
        groups.append(row)
    return dict(pumas=table, summary=pd.DataFrame(rows), thirds=pd.DataFrame(groups))


# ---------------------------------------------------------------- home-tract classes

CLASS_LABELS = {"popden": "Population density of home tract (persons per square mile, class value)",
                "renter": "Rented homes in home tract (percent, class value)",
                "empden": "Worker density of home tract (workers per square mile, class value)",
                "urban": "Urban (1) or rural (2)"}
# Classes with few respondents are merged with their neighbour so every row has a usable sample
_MERGE = {"renter": {0: 5, 95: 90}}


def tract_type_residuals(survey: pd.DataFrame, model, n_boot: int = 500, seed: int = 0) -> pd.DataFrame:
    """Observed deliveries over the model's expectation, by class of the respondent's home tract.

    The expectation is reference(profile) x factor(metro), exactly what the estimates use, so a
    ratio away from 1 is variation that the six attributes and the metro factor do not capture.
    Intervals resample households; the fitted model is held fixed.
    """
    rng = np.random.default_rng(seed)
    w, hh_code, metros, group = rates._prepare(survey)
    factor = np.append(model.metros["factor"].values, model.rest_factor)
    pred = model.reference[survey["pid"].values] * factor[group]
    y = survey["y"].values
    in_metro = group < len(metros)
    n_hh = hh_code.max() + 1
    mult = rng.poisson(1.0, (n_boot, n_hh)).astype(np.float32)
    rows = []
    for sample, keep in (("all respondents", np.ones(len(survey), bool)), ("respondents in the identified metros", in_metro)):
        for var, label in CLASS_LABELS.items():
            v = survey[var].replace(_MERGE.get(var, {})).values
            for value in sorted(set(v[keep & (v >= 0)])):
                sel = keep & (v == value)
                ws, ys, ps, hs = w[sel], y[sel], pred[sel], hh_code[sel]
                ratio = np.sum(ws * ys) / np.sum(ws * ps)
                m = mult[:, hs]
                draws = (m @ (ws * ys)) / (m @ (ws * ps))
                rows.append(dict(sample=sample, variable=var, label=label, value=int(value), respondents=int(sel.sum()),
                                 weight_share=float(ws.sum() / w[keep].sum()),
                                 observed_mean=float(np.sum(ws * ys) / ws.sum()),
                                 expected_mean=float(np.sum(ws * ps) / ws.sum()),
                                 observed_over_expected=float(ratio),
                                 low=float(np.quantile(draws, 0.025)), high=float(np.quantile(draws, 0.975))))
    return pd.DataFrame(rows)


def cv_with_tract_classes(survey: pd.DataFrame, opt: Options = None, k: int = 5, repeats: int = 2, seed: int = 0) -> pd.DataFrame:
    """Held-out accuracy of the tree model with and without the home-tract classes.

    Person-level fits with households held out together, same tree settings as the reference
    model. The first row repeats the six-attribute model so the gain can be read directly.
    """
    import xgboost as xgb
    opt = opt or Options()
    w = survey["w"].values * len(survey) / survey["w"].sum()
    y = survey["y"].values
    hh_code = pd.factorize(survey["hh"].values)[0]
    sets = {"six attributes": list(KEYS),
            "six attributes + population density class": list(KEYS) + ["popden"],
            "six attributes + density, rented share, worker density, urban/rural": list(KEYS) + ["popden", "renter", "empden", "urban"]}
    acc = {name: [] for name in sets}
    base = []
    for r in range(repeats):
        fold = evaluate.household_folds(hh_code, k, seed + r)
        for f in range(k):
            tr, te = fold != f, fold == f
            mean = np.sum(w[tr] * y[tr]) / np.sum(w[tr])
            base.append(np.sum(w[te] * (y[te] - mean) ** 2) / np.sum(w[te]))
            for name, cols in sets.items():
                X = survey[cols].values.astype(float)
                m = xgb.XGBRegressor(**opt.xgb_params, random_state=opt.seed, n_jobs=2)
                m.fit(X[tr], y[tr], sample_weight=w[tr])
                p = m.predict(X[te])
                acc[name].append(np.sum(w[te] * (y[te] - p) ** 2) / np.sum(w[te]))
    naive = float(np.mean(base))
    return pd.DataFrame([dict(model=name, mse=float(np.mean(v)), r2=float(1 - np.mean(v) / naive), naive_mse=naive,
                              folds=k, repeats=repeats) for name, v in acc.items()])
