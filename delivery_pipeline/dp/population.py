"""Synthetic population: residents by tract and profile, fitted to tract margins by raking.

`rake` is iterative proportional fitting, run for all tracts of a metro at once. A margin
may cover one attribute or several jointly (for example age by sex by education).

Two sources of margins are supported:

* `from_census`  margins built from ACS tables on one unit (residents aged 16 or older);
                 see `census.py`.
* `from_stored`  margins recovered from population files written by the earlier scripts.
                 Raking a table that was itself produced by raking the original seed gives
                 the same answer as raking the original seed, so the earlier seed is kept
                 while the income margin is corrected.
"""
import numpy as np
import pandas as pd

from .config import GRID, KEYS, N_LEVELS, N_PROFILES, SHAPE


def _expand(a: np.ndarray, axes: tuple) -> np.ndarray:
    """Give a [T, levels...] margin array the shape needed to multiply a [T, *SHAPE] table."""
    shape = [a.shape[0]] + [1] * len(SHAPE)
    for k, ax in enumerate(axes):
        shape[ax + 1] = SHAPE[ax]
    return a.reshape(shape)


def rake(seed: np.ndarray, margins: list, tol: float = 1e-9, max_iter: int = 500):
    """Fit `seed` to `margins` for every tract.

    seed     array [T, 96] or [96] (same seed for all tracts), non-negative
    margins  list of (axes, target): axes is a tuple of attribute numbers (0=age ... 5=inc),
             target has shape [T, levels of those attributes] and the same total per tract
             for every margin
    Returns (table [T, 96], worst relative misfit per tract, sweeps used).
    """
    n_tracts = margins[0][1].shape[0]
    seed = np.asarray(seed, dtype=float)
    if seed.ndim == 1:
        seed = np.broadcast_to(seed, (n_tracts, N_PROFILES))
    tab = seed.reshape((n_tracts,) + SHAPE).copy()
    totals = margins[0][1].reshape(n_tracts, -1).sum(axis=1)
    for axes, target in margins:
        t = target.reshape(n_tracts, -1).sum(axis=1)
        if not np.allclose(t, totals, rtol=1e-6, atol=1e-6):
            raise ValueError(f"margin on attributes {axes} has a different total from the first margin")
    scale = np.maximum(totals, 1e-12)
    misfit = np.zeros(n_tracts)
    for sweep in range(1, max_iter + 1):
        for axes, target in margins:
            other = tuple(i + 1 for i in range(len(SHAPE)) if i not in axes)
            cur = tab.sum(axis=other)
            factor = np.divide(target, cur, out=np.zeros_like(target, dtype=float), where=cur > 0)
            tab *= _expand(factor, axes)
        misfit[:] = 0.0
        for axes, target in margins:
            other = tuple(i + 1 for i in range(len(SHAPE)) if i not in axes)
            dev = np.abs(tab.sum(axis=other) - target).reshape(n_tracts, -1).max(axis=1) / scale
            misfit = np.maximum(misfit, dev)
        if misfit.max() < tol:
            break
    return tab.reshape(n_tracts, N_PROFILES), misfit, sweep


def one_way_shares(table: np.ndarray) -> list:
    """Share of each tract's residents in each level of each attribute: six arrays [T, levels]."""
    n_tracts = table.shape[0]
    tab = table.reshape((n_tracts,) + SHAPE)
    tot = np.maximum(table.sum(axis=1), 1e-12)[:, None]
    out = []
    for d in range(len(SHAPE)):
        other = tuple(i + 1 for i in range(len(SHAPE)) if i != d)
        out.append(tab.sum(axis=other) / tot)
    return out


def integerize_trs(table: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Whole-number residents by "truncate, replicate, sample" (Lovelace and Ballas, 2013).

    Keep the integer part of every cell, then place the remaining residents of each tract in
    cells drawn without replacement with probability proportional to the fractional parts.
    Tract totals are kept to the nearest whole number. Drawing without replacement favours cells
    with large fractional parts slightly, so cell averages over many draws differ from the
    fractional table by up to a few tenths of a resident. Estimates do not need this step; it is
    offered because the manuscript describes it.
    """
    base = np.floor(table)
    frac = table - base
    need = np.rint(frac.sum(axis=1)).astype(int)
    out = base.copy()
    for t in np.where(need > 0)[0]:
        positive = np.where(frac[t] > 0)[0]
        k = min(need[t], len(positive))
        out[t, rng.choice(positive, size=k, replace=False, p=frac[t, positive] / frac[t, positive].sum())] += 1
    return out


# ---------------------------------------------------------------- stored populations

def load_stored(path: str):
    """Read a `<area>_population[_2021].csv` file -> (tract names, table [T, 96] in GRID order)."""
    df = pd.read_csv(path)
    keys = df[KEYS].replace({"T": 1, "F": 0, "L": 0, "M": 1, "H": 2}).astype(int)
    if not (keys.values == GRID.values).all():
        raise ValueError(f"{path}: profile rows are not in the expected order")
    body = df.drop(columns=KEYS).astype(float)
    return list(body.columns), np.nan_to_num(body.values.T.copy(), nan=0.0)


def correct_income_shares(stored: np.ndarray):
    """Undo the income-margin error of the earlier scripts.

    The earlier margin was (low + middle, middle, high) instead of (low, middle, high), so the
    stored shares are s = (tL + tM, tM, tH) / (1 + tM). Solving for the true shares t:
        tM = sM / (1 - sM),  tH = sH * (1 + tM),  tL = 1 - tM - tH.
    Returns (corrected shares [T, 3], number of tracts where tL had to be set to zero).
    """
    s_mid, s_high = stored[:, 1], stored[:, 2]
    t_mid = s_mid / np.maximum(1.0 - s_mid, 1e-12)
    t_high = s_high * (1.0 + t_mid)
    t_low = 1.0 - t_mid - t_high
    clipped = int((t_low < -1e-9).sum())
    t = np.clip(np.column_stack([t_low, t_mid, t_high]), 0.0, None)
    t /= np.maximum(t.sum(axis=1, keepdims=True), 1e-12)
    return t, clipped


def from_stored(table: np.ndarray, seed: np.ndarray = None, fix_income: bool = True,
                tol: float = 1e-9, max_iter: int = 500) -> dict:
    """Rebuild tract populations from a stored table, with the income margin corrected.

    seed  None keeps the association structure of the stored table (the original seed);
          a [96] array replaces it (all six margins are still taken from the stored table).
    """
    totals = table.sum(axis=1)
    shares = one_way_shares(table)
    clipped = 0
    if fix_income:
        shares[5], clipped = correct_income_shares(shares[5])
    margins = [((d,), shares[d] * totals[:, None]) for d in range(len(SHAPE))]
    start = table if seed is None else seed
    fitted, misfit, sweeps = rake(start, margins, tol=tol, max_iter=max_iter)
    return {"table": fitted, "misfit": misfit, "sweeps": sweeps, "income_clipped": clipped,
            "margin_shares": shares, "totals": totals}


# ---------------------------------------------------------------- census tables

def _person_shares(households: np.ndarray, per_household: np.ndarray):
    """Household counts by category [T, L] -> shares of residents aged 16+ [T, L].

    Each household category is weighted by its average number of residents aged 16+.
    Tracts with no households take the shares of all tracts pooled.
    """
    persons = households * np.asarray(per_household)[None, :]
    tot = persons.sum(axis=1, keepdims=True)
    pooled = persons.sum(axis=0) / max(persons.sum(), 1e-12)
    empty = tot[:, 0] <= 0
    shares = np.divide(persons, tot, out=np.tile(pooled, (len(persons), 1)), where=tot > 0)
    return shares, empty


def from_census(tracts: pd.DataFrame, micro: dict, seed_floor: float = 1e-6, tol: float = 1e-9,
                max_iter: int = 500) -> dict:
    """Residents aged 16+ in households, by tract and profile, from ACS tables.

    tracts  bundle columns (see `census.TRACT_COLUMNS`), one row per tract
    micro   {"seed": [96], "per_household_car": [2], "per_household_cyc": [2], "per_household_inc": [3]}
            with index 0 = no vehicle / no child / low income

    Margins: age by sex by education jointly (published for the population 18 and over; residents
    aged 16-17 are added as under 65 without a degree), then vehicle, child and income one at a time.
    """
    t = tracts
    n16 = (t["m16"] + t["f16"]).values.astype(float)
    residents = np.clip(n16 - t["gq"].values, 0.0, None)        # group-quarters residents are treated as 16+
    joint = np.zeros((len(t), 2, 2, 2))                         # slots: [65+, under 65] x [female, male] x [degree, none]
    for s, tag in ((0, "f"), (1, "m")):
        n65 = t[f"{tag}65"].values.astype(float)
        n_u65 = np.clip(t[f"{tag}18"].values - n65, 0, None) + np.clip(t[f"{tag}16"].values - t[f"{tag}18"].values, 0, None)
        c65 = np.minimum(t[f"{tag}col_65"].values, n65)
        c_u65 = np.minimum(t[f"{tag}col_u65"].values, n_u65)
        joint[:, 0, s, 0], joint[:, 0, s, 1] = c65, n65 - c65
        joint[:, 1, s, 0], joint[:, 1, s, 1] = c_u65, n_u65 - c_u65
    jt = joint.reshape(len(t), -1).sum(axis=1)
    pooled = joint.sum(axis=0) / max(joint.sum(), 1e-12)
    joint = np.where((jt > 0)[:, None, None, None], joint / np.maximum(jt, 1e-12)[:, None, None, None], pooled[None])
    car, e1 = _person_shares(np.column_stack([t["hh_noveh"], t["hh_veh_total"] - t["hh_noveh"]]).clip(min=0),
                             micro["per_household_car"])
    cyc, e2 = _person_shares(np.column_stack([t["hh_total"] - t["hh_child"], t["hh_child"]]).clip(min=0),
                             micro["per_household_cyc"])
    inc, e3 = _person_shares(np.column_stack([t["hh_low"], t["hh_mid"], t["hh_high"]]).clip(min=0),
                             micro["per_household_inc"])
    n = residents[:, None]
    margins = [((0, 1, 2), joint * residents[:, None, None, None]),
               ((3,), car[:, ::-1] * n),                         # tensor slot 0 = has a vehicle
               ((4,), cyc[:, ::-1] * n),                         # tensor slot 0 = has a child
               ((5,), inc * n)]
    seed = np.asarray(micro["seed"], dtype=float)
    seed = seed / seed.sum() + seed_floor
    table, misfit, sweeps = rake(seed, margins, tol=tol, max_iter=max_iter)
    pop = np.maximum(t["pop_total"].values.astype(float), 1e-12)
    flags = pd.DataFrame({
        "group_quarters_share": np.where(t["pop_total"].values > 0, t["gq"].values / pop, 0.0),
        "no_household_tables": e1 | e2 | e3,
        "no_age_sex_education_table": jt <= 0,
        "bad_values": t["bad_values"].values if "bad_values" in t else 0})
    return {"table": table, "misfit": misfit, "sweeps": sweeps, "totals": residents, "flags": flags}
