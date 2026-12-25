"""Checks on held-out data. Every number here comes from respondents the model did not see."""
import numpy as np
import pandas as pd

from . import rates
from .config import GRID, KEYS, N_PROFILES, Options


def household_folds(hh_code: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Assign each household (and so all its members) to one of k folds."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, k, hh_code.max() + 1)[hh_code]


def cv_reference(df: pd.DataFrame, models: dict, k: int = 5, repeats: int = 2, seed: int = 0) -> pd.DataFrame:
    """Household-grouped k-fold cross-validation of reference models at person and profile level.

    models: name -> (kind, params). Returns one row per model with weighted errors.
    """
    w, hh_code, _, _ = rates._prepare(df)
    pid, y = df["pid"].values, df["y"].values
    acc = {name: dict(sse=0.0, sae=0.0, cell_se=0.0) for name in models}
    sst = wsum = cell_w = noise = 0.0
    for rep in range(repeats):
        fold = household_folds(hh_code, k, seed + rep)
        for j in range(k):
            te = fold == j
            W, S = rates.cell_sums(pid[~te], w[~te], y[~te])
            Wt, St = rates.cell_sums(pid[te], w[te], y[te])
            nt = np.bincount(pid[te], minlength=N_PROFILES)
            St2 = np.bincount(pid[te], weights=w[te] * y[te] ** 2, minlength=N_PROFILES)
            ok = nt >= 30
            ybar_t = np.divide(St, Wt, out=np.zeros(N_PROFILES), where=Wt > 0)
            var_t = np.divide(St2, Wt, out=np.zeros(N_PROFILES), where=Wt > 0) - ybar_t ** 2
            # design effect of unequal weights within a cell: sum(w^2) / (sum w)^2
            w2 = np.bincount(pid[te], weights=w[te] ** 2, minlength=N_PROFILES)
            se2 = var_t * np.divide(w2, Wt ** 2, out=np.zeros(N_PROFILES), where=Wt > 0)
            noise += float(np.sum(Wt[ok] * se2[ok])); cell_w += float(Wt[ok].sum())
            wsum += w[te].sum()
            sst += float(np.sum(w[te] * (y[te] - S.sum() / W.sum()) ** 2))
            for name, (kind, params) in models.items():
                if kind == "rf":
                    f = rates.fit_forest(pid[~te], w[~te], y[~te], seed=seed + 100 * rep + j)
                else:
                    f = rates.fit_reference(W, S, kind, params, seed)
                pred = f[pid[te]]
                acc[name]["sse"] += float(np.sum(w[te] * (y[te] - pred) ** 2))
                acc[name]["sae"] += float(np.sum(w[te] * np.abs(y[te] - pred)))
                acc[name]["cell_se"] += float(np.sum(Wt[ok] * (f[ok] - ybar_t[ok]) ** 2))
    rows = []
    for name, a in acc.items():
        rows.append(dict(model=name, mse=a["sse"] / wsum, mae=a["sae"] / wsum, r2=1 - a["sse"] / sst,
                         profile_rmse=np.sqrt(a["cell_se"] / cell_w)))
    out = pd.DataFrame(rows)
    out["profile_noise_floor"] = np.sqrt(noise / cell_w)
    return out


def cv_local(df: pd.DataFrame, kappas=(25, 50, 100, 200, 500, 1000), k: int = 5, repeats: int = 2,
             opt: Options = None, kind: str = "xgb") -> pd.DataFrame:
    """Compare ways of adjusting the reference to a metro, scored on held-out metro respondents.

    Schemes: no adjustment; raw metro ratio; shrunk metro factor; shrunk factor plus profile-level
    shrinkage with prior strength kappa; local profile means only.
    Scores: person-level MSE, error of the held-out metro mean, error of held-out metro-by-profile means.
    """
    opt = opt or Options()
    w, hh_code, metros, group = rates._prepare(df)
    pid, y = df["pid"].values, df["y"].values
    n_m = len(metros)
    in_metro = group < n_m
    names = ["reference only", "raw metro ratio", "shrunk metro factor"] + [f"shrunk factor + profile shrinkage (kappa={q})" for q in kappas] + ["local profile means only"]
    acc = {name: dict(sse=0.0, mean_se=0.0, cell_se=0.0) for name in names}
    wsum = mean_w = cell_w = mean_noise = 0.0
    for rep in range(repeats):
        fold = household_folds(hh_code, k, opt.seed + rep)
        for j in range(k):
            te = (fold == j) & in_metro
            tr = fold != j
            W, S = rates.cell_sums(pid[tr], w[tr], y[tr])
            ref = rates.fit_reference(W, S, kind, opt.xgb_params, opt.seed)
            r, var, _ = rates.metro_ratios(group[tr], n_m + 1, hh_code[tr], pid[tr], w[tr], y[tr], ref)
            _, _, _, factor = rates.shrink(r[:-1], var[:-1])
            key_tr = group[tr & in_metro] * N_PROFILES + pid[tr & in_metro]
            Wmp = np.bincount(key_tr, weights=w[tr & in_metro], minlength=n_m * N_PROFILES).reshape(n_m, N_PROFILES)
            Smp = np.bincount(key_tr, weights=(w * y)[tr & in_metro], minlength=n_m * N_PROFILES).reshape(n_m, N_PROFILES)
            g, p, wt, yt = group[te], pid[te], w[te], y[te]
            key_te = g * N_PROFILES + p
            Wt = np.bincount(key_te, weights=wt, minlength=n_m * N_PROFILES).reshape(n_m, N_PROFILES)
            St = np.bincount(key_te, weights=wt * yt, minlength=n_m * N_PROFILES).reshape(n_m, N_PROFILES)
            nt = np.bincount(key_te, minlength=n_m * N_PROFILES).reshape(n_m, N_PROFILES)
            ok = nt >= 30
            obs_cell = np.divide(St, Wt, out=np.zeros_like(St), where=Wt > 0)
            Wm, obs_mean = Wt.sum(axis=1), St.sum(axis=1) / Wt.sum(axis=1)
            # sampling variance of the held-out metro mean (household clusters)
            resid = wt * (yt - obs_mean[g]) / Wm[g]
            per_hh = np.bincount(hh_code[te], weights=resid, minlength=hh_code.max() + 1)
            hh_g = np.zeros(hh_code.max() + 1, dtype=int); hh_g[hh_code[te]] = g
            used = np.zeros(hh_code.max() + 1, dtype=bool); used[hh_code[te]] = True
            mean_noise += float(np.sum(Wm * np.bincount(hh_g[used], weights=per_hh[used] ** 2, minlength=n_m)))
            wsum += wt.sum(); mean_w += Wm.sum(); cell_w += Wt[ok].sum()
            local = np.divide(Smp, Wmp, out=np.tile(ref, (n_m, 1)), where=Wmp > 0)
            preds = {"reference only": np.tile(ref, (n_m, 1)),
                     "raw metro ratio": r[:-1, None] * ref[None, :],
                     "shrunk metro factor": factor[:, None] * ref[None, :],
                     "local profile means only": local}
            for q in kappas:
                prior = factor[:, None] * ref[None, :]
                preds[f"shrunk factor + profile shrinkage (kappa={q})"] = (q * prior + Smp) / (q + Wmp)
            for name, table in preds.items():
                pred = table[g, p]
                acc[name]["sse"] += float(np.sum(wt * (yt - pred) ** 2))
                pm = np.bincount(g, weights=wt * pred, minlength=n_m) / Wm
                acc[name]["mean_se"] += float(np.sum(Wm * (pm - obs_mean) ** 2))
                acc[name]["cell_se"] += float(np.sum(Wt[ok] * (table[ok] - obs_cell[ok]) ** 2))
    rows = [dict(scheme=name, person_mse=a["sse"] / wsum, metro_mean_rmse=np.sqrt(a["mean_se"] / mean_w),
                 metro_profile_rmse=np.sqrt(a["cell_se"] / cell_w)) for name, a in acc.items()]
    out = pd.DataFrame(rows)
    out["metro_mean_noise_floor"] = np.sqrt(mean_noise / mean_w)
    return out


def transfer_test(df: pd.DataFrame, opt: Options = None, kind: str = "xgb") -> pd.DataFrame:
    """Leave one metro out: predict its mean deliveries from every other respondent.

    For each identified metro the reference model and the factor distribution are refitted
    without that metro's respondents. The prediction for the left-out metro is
    (average factor of the other metros) x (reference rates for its respondents' profiles).
    The 95% interval combines the between-metro spread of the factor with the sampling error
    of the left-out metro's own mean, so `covered` says whether the observed mean fell inside.
    """
    opt = opt or Options()
    w, hh_code, metros, group = rates._prepare(df)
    pid, y = df["pid"].values, df["y"].values
    n_m = len(metros)
    rows = []
    for m, code in enumerate(metros):
        tr = group != m
        te = ~tr
        W, S = rates.cell_sums(pid[tr], w[tr], y[tr])
        ref = rates.fit_reference(W, S, kind, opt.xgb_params, opt.seed)
        r, var, _ = rates.metro_ratios(group, n_m + 1, hh_code, pid, w, y, ref)
        others = np.arange(n_m) != m
        mean, tau2, _, _ = rates.shrink(r[:-1][others], var[:-1][others])
        obs = np.sum(w[te] * y[te]) / np.sum(w[te])
        expected = np.sum(w[te] * ref[pid[te]]) / np.sum(w[te])
        pred = mean * expected
        flat = S.sum() / W.sum()
        half = 1.96 * np.sqrt(tau2 + var[m])
        Wt, St = rates.cell_sums(pid[te], w[te], y[te])
        nt = np.bincount(pid[te], minlength=N_PROFILES)
        ok = nt >= 30
        rho = np.nan
        if ok.sum() >= 5:
            from scipy.stats import spearmanr
            rho = spearmanr(ref[ok], St[ok] / Wt[ok])[0]
        seattle = metros.index("42660") if "42660" in metros else None
        seattle_err = np.nan if seattle in (None, m) else 100 * (r[seattle] * expected / obs - 1)
        rows.append(dict(cbsa=code, respondents=int(te.sum()), observed_mean=obs, predicted_mean=pred,
                         flat_rate_mean=flat, error_pct=100 * (pred / obs - 1), flat_error_pct=100 * (flat / obs - 1),
                         seattle_level_error_pct=seattle_err,
                         ratio=r[m], ratio_se=np.sqrt(var[m]), interval_low=mean - half, interval_high=mean + half,
                         covered=bool(mean - half <= r[m] <= mean + half), profiles_compared=int(ok.sum()),
                         profile_spearman=rho))
    return pd.DataFrame(rows)


def learning_curve(df: pd.DataFrame, sizes=(0, 100, 250, 500, 1000, 2000), min_respondents: int = 3000,
                   repeats: int = 40, opt: Options = None, kind: str = "xgb") -> pd.DataFrame:
    """How much local data helps: error of a metro's predicted mean against held-out respondents.

    For each large metro, a random set of households totalling about n respondents is treated as
    the only local data; the metro factor is estimated from them (shrunk, or raw) and the
    prediction is scored on the metro's remaining respondents.
    """
    opt = opt or Options()
    rng = np.random.default_rng(opt.seed + 7)
    w, hh_code, metros, group = rates._prepare(df)
    pid, y = df["pid"].values, df["y"].values
    n_m = len(metros)
    counts = np.bincount(group, minlength=n_m + 1)[:-1]
    big = [m for m in range(n_m) if counts[m] >= min_respondents]
    acc = {(n, s): [0.0, 0.0] for n in sizes for s in ("shrunk", "raw")}
    noise = [0.0, 0.0]
    for m in big:
        idx = np.where(group == m)[0]
        tr_other = group != m
        W, S = rates.cell_sums(pid[tr_other], w[tr_other], y[tr_other])
        ref = rates.fit_reference(W, S, kind, opt.xgb_params, opt.seed)
        r, var, _ = rates.metro_ratios(group, n_m + 1, hh_code, pid, w, y, ref)
        others = np.arange(n_m) != m
        mean, tau2, _, _ = rates.shrink(r[:-1][others], var[:-1][others])
        hh_m = np.unique(hh_code[idx])
        size_of = np.bincount(hh_code[idx], minlength=hh_code.max() + 1)
        f = ref[pid]
        for _ in range(repeats):
            order = rng.permutation(hh_m)
            cum = np.cumsum(size_of[order])
            for n in sizes:
                local_hh = order[cum <= n] if n > 0 else order[:0]
                is_local = np.zeros(hh_code.max() + 1, dtype=bool); is_local[local_hh] = True
                loc = idx[is_local[hh_code[idx]]]
                hold = idx[~is_local[hh_code[idx]]]
                obs = np.sum(w[hold] * y[hold]) / np.sum(w[hold])
                exp_hold = np.sum(w[hold] * f[hold]) / np.sum(w[hold])
                if n == 0 or len(loc) < 10:
                    fac_s = fac_r = mean
                else:
                    num, den = np.sum(w[loc] * y[loc]), np.sum(w[loc] * f[loc])
                    r_loc = num / den
                    e = w[loc] * (y[loc] - r_loc * f[loc]) / den
                    per_hh = np.bincount(pd.factorize(hh_code[loc])[0], weights=e)
                    v_loc = np.sum(per_hh ** 2) * len(per_hh) / max(len(per_hh) - 1, 1)
                    b = tau2 / (tau2 + v_loc)
                    fac_s, fac_r = mean + b * (r_loc - mean), r_loc
                for s, fac in (("shrunk", fac_s), ("raw", fac_r)):
                    acc[(n, s)][0] += (fac * exp_hold / obs - 1) ** 2
                    acc[(n, s)][1] += 1
            # sampling noise of the held-out mean itself (relative), at the largest holdout
            e = w[idx] * (y[idx] - np.sum(w[idx] * y[idx]) / np.sum(w[idx])) / np.sum(w[idx])
            per_hh = np.bincount(pd.factorize(hh_code[idx])[0], weights=e)
            noise[0] += np.sum(per_hh ** 2) / (np.sum(w[idx] * y[idx]) / np.sum(w[idx])) ** 2
            noise[1] += 1
    rows = [dict(local_respondents=n, estimator=s, rmse_pct=100 * np.sqrt(a[0] / a[1])) for (n, s), a in acc.items()]
    out = pd.DataFrame(rows)
    out["metros"] = len(big)
    out["noise_floor_pct_full_sample"] = 100 * np.sqrt(noise[0] / noise[1])
    return out


def temporal_test(df17: pd.DataFrame, df22: pd.DataFrame, model, opt: Options = None, n_boot: int = 500) -> dict:
    """Does the 2017 profile pattern, scaled by one growth ratio, describe the 2022 survey?"""
    from scipy.stats import spearmanr
    opt = opt or Options()
    rng = np.random.default_rng(opt.seed + 3)
    ref = model.reference
    w = df22["w"].values * len(df22) / df22["w"].sum()
    pid, y = df22["pid"].values, df22["y"].values
    hh = pd.factorize(df22["hh"].values)[0]
    growth = np.sum(w * y) / np.sum(w * ref[pid])               # change holding respondent mix fixed
    raw = (np.sum(w * y) / np.sum(w)) / float(np.sum(model.cells["reference"] * model.cells["weight_share"]))
    g_draws = np.empty(n_boot)
    for i in range(n_boot):
        wi = w * rng.poisson(1.0, hh.max() + 1)[hh]
        g_draws[i] = np.sum(wi * y) / np.sum(wi * ref[pid])
    W, S = rates.cell_sums(pid, w, y)
    n = np.bincount(pid, minlength=N_PROFILES)
    ok = n >= 30
    obs = S[ok] / W[ok]
    pred = growth * ref[ok]
    S2 = np.bincount(pid, weights=w * y ** 2, minlength=N_PROFILES)
    w2 = np.bincount(pid, weights=w ** 2, minlength=N_PROFILES)
    se2 = (S2[ok] / W[ok] - obs ** 2) * w2[ok] / W[ok] ** 2
    cells = GRID[ok].copy()
    cells["respondents_2022"], cells["observed_2022"], cells["predicted_2022"] = n[ok], obs, pred
    cells["se_2022"] = np.sqrt(se2)
    # growth by attribute level: observed 2022 over reference for respondents with that level
    by_attr = []
    for k in KEYS:
        for v in sorted(df22[k].unique()):
            sel = df22[k].values == v
            g = np.sum(w[sel] * y[sel]) / np.sum(w[sel] * ref[pid[sel]])
            d = np.empty(200)
            for i in range(200):
                wi = w * rng.poisson(1.0, hh.max() + 1)[hh]
                d[i] = np.sum(wi[sel] * y[sel]) / np.sum(wi[sel] * ref[pid[sel]])
            by_attr.append(dict(attribute=k, level=int(v), respondents=int(sel.sum()), growth=g,
                                lower=float(np.quantile(d, 0.025)), upper=float(np.quantile(d, 0.975))))
    summary = dict(respondents_2022=int(len(df22)), growth_same_mix=float(growth),
                   growth_lower=float(np.quantile(g_draws, 0.025)), growth_upper=float(np.quantile(g_draws, 0.975)),
                   growth_unadjusted=float(raw), profiles_compared=int(ok.sum()),
                   share_of_2022_weight_in_compared_profiles=float(W[ok].sum() / W.sum()),
                   profile_spearman=float(spearmanr(ref[ok], obs)[0]),
                   profile_weighted_corr=float(np.cov(ref[ok], obs, aweights=W[ok])[0, 1] / np.sqrt(
                       np.cov(ref[ok], ref[ok], aweights=W[ok])[0, 1] * np.cov(obs, obs, aweights=W[ok])[0, 1])),
                   profile_rmse=float(np.sqrt(np.sum(W[ok] * (pred - obs) ** 2) / W[ok].sum())),
                   profile_noise_floor=float(np.sqrt(np.sum(W[ok] * se2) / W[ok].sum())),
                   profile_rmse_flat=float(np.sqrt(np.sum(W[ok] * (np.sum(w * y) / np.sum(w) - obs) ** 2) / W[ok].sum())))
    return dict(summary=summary, cells=cells, by_attribute=pd.DataFrame(by_attr))


def diary_consistency(diary: pd.DataFrame, model, cbsa: str = "42660", min_days: int = 20, n_perm: int = 20000,
                      seed: int = 0) -> dict:
    """Do the diary survey and the travel survey order the profiles the same way?

    Diary counts are divided by their year's ratio so the three diary years can be pooled.
    The two surveys count different things (packages arriving at a household per day; one
    person's purchases per 30 days), so only the ordering and the level ratio are compared.
    """
    from scipy.stats import kendalltau, spearmanr
    from .config import profile_index
    rng = np.random.default_rng(seed)
    d = diary[diary["inc_missing"] == 0]
    pid = profile_index(*[d[k].values for k in KEYS])
    y = d["y"].values / d["year"].map(model.year_ratio).values
    n = np.bincount(pid, minlength=N_PROFILES)
    s = np.bincount(pid, weights=y, minlength=N_PROFILES)
    ok = n >= min_days
    obs, ref = s[ok] / n[ok], model.rates(cbsa, 2017)[ok]
    rho = spearmanr(ref, obs)[0]
    perm = np.array([spearmanr(ref, rng.permutation(obs))[0] for _ in range(n_perm)])
    cells = GRID[ok].copy()
    cells["diary_days"], cells["diary_per_day_2017_basis"], cells["survey_rate_per_30_days"] = n[ok], obs, ref
    return dict(summary=dict(profiles_compared=int(ok.sum()), diary_days_in_compared=int(n[ok].sum()),
                             diary_days_total=int(len(d)), spearman=float(rho),
                             kendall=float(kendalltau(ref, obs)[0]),
                             permutation_p_one_sided=float((np.sum(perm >= rho) + 1) / (n_perm + 1)),
                             level_ratio_diary30_to_survey=float(30 * np.sum(n[ok] * obs) / np.sum(n[ok] * ref))),
                cells=cells)


def diary_vs_metro_respondents(diary: pd.DataFrame, survey: pd.DataFrame, cbsa: str = "42660",
                               min_per_profile=(1, 5, 10), n_perm: int = 10000, seed: int = 0) -> pd.DataFrame:
    """The comparison as the manuscript words it: 2017 diary profile means against the profile
    means of the travel survey's respondents in the same metro, both from raw data.

    Profiles are ranked from highest to lowest mean in each sample. One row per minimum number
    of respondents required in both samples: profile counts, rank differences, Kendall and
    Spearman coefficients, and the mean squared difference of ranks against 10,000 random
    orderings (the 5th percentile is the manuscript's threshold).
    """
    from scipy.stats import kendalltau, rankdata, spearmanr
    from .config import profile_index
    rng = np.random.default_rng(seed)
    d = diary[(diary["year"] == 2017) & (diary["inc_missing"] == 0)]
    pid_d = profile_index(*[d[k].values for k in KEYS])
    n_d = np.bincount(pid_d, minlength=N_PROFILES)
    m_d = np.divide(np.bincount(pid_d, weights=d["y"].values, minlength=N_PROFILES), n_d, out=np.zeros(N_PROFILES), where=n_d > 0)
    s = survey[survey["cbsa"] == str(cbsa)]
    n_s = np.bincount(s["pid"].values, minlength=N_PROFILES)
    w_s = np.bincount(s["pid"].values, weights=s["w"].values, minlength=N_PROFILES)
    m_s = np.divide(np.bincount(s["pid"].values, weights=(s["w"] * s["y"]).values, minlength=N_PROFILES), w_s,
                    out=np.zeros(N_PROFILES), where=w_s > 0)
    rows = []
    for k in min_per_profile:
        ok = (n_d >= k) & (n_s >= k)
        a, b = m_d[ok], m_s[ok]
        ra, rb = rankdata(-a), rankdata(-b)                      # rank 1 = highest mean, in both samples
        diff = np.abs(ra - rb)
        rho, p_rho = spearmanr(a, b)
        tau, p_tau = kendalltau(a, b)
        mse = float(np.mean((ra - rb) ** 2))
        perm = np.array([np.mean((ra - rng.permutation(rb)) ** 2) for _ in range(n_perm)])
        rows.append(dict(min_respondents_per_profile=k, diary_days_2017=int(len(d)), survey_respondents_in_metro=int(len(s)),
                         profiles_in_diary=int((n_d >= k).sum()), profiles_in_survey=int((n_s >= k).sum()),
                         profiles_in_both=int(ok.sum()), mean_abs_rank_difference=float(diff.mean()),
                         median_abs_rank_difference=float(np.median(diff)), within_1_rank=int((diff <= 1).sum()),
                         within_5_ranks=int((diff <= 5).sum()), kendall_tau=float(tau), kendall_p=float(p_tau),
                         spearman_rho=float(rho), spearman_p=float(p_rho), rank_mse=mse,
                         rank_mse_5th_percentile_of_random=float(np.quantile(perm, 0.05)),
                         rank_mse_permutation_p=float((np.sum(perm <= mse) + 1) / (n_perm + 1))))
    return pd.DataFrame(rows)
