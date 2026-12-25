import numpy as np
import pytest

from dp import population as P
from dp.config import GRID, N_PROFILES, SHAPE, level_positions, profile_index


def _random_margins(rng, n_tracts, totals):
    out = []
    for d, levels in enumerate(SHAPE):
        shares = rng.dirichlet(np.ones(levels) * 3, n_tracts)
        out.append(((d,), shares * totals[:, None]))
    return out


def test_grid_and_tensor_layout_agree():
    idx = profile_index(*[GRID[k].values for k in GRID.columns])
    assert (idx == np.arange(N_PROFILES)).all()
    t = np.arange(N_PROFILES).reshape(SHAPE)
    for d in range(len(SHAPE)):
        for slot, rows in enumerate(level_positions(d)):
            assert set(np.take(t, slot, axis=d).ravel()) == set(rows)


def test_rake_matches_every_margin():
    rng = np.random.default_rng(0)
    totals = rng.uniform(500, 6000, 40)
    margins = _random_margins(rng, 40, totals)
    table, misfit, _ = P.rake(rng.uniform(0.1, 1, N_PROFILES), margins)
    assert misfit.max() < 1e-8
    assert np.allclose(table.sum(axis=1), totals)
    for d, shares in enumerate(P.one_way_shares(table)):
        assert np.allclose(shares * totals[:, None], margins[d][1], atol=1e-5)


def test_raking_a_raked_table_equals_raking_the_seed():
    rng = np.random.default_rng(1)
    totals = rng.uniform(500, 6000, 25)
    seed = rng.uniform(0.1, 1, N_PROFILES)
    first, _, _ = P.rake(seed, _random_margins(rng, 25, totals))
    new_margins = _random_margins(rng, 25, totals)
    a, _, _ = P.rake(first, new_margins)
    b, _, _ = P.rake(seed, new_margins)
    assert np.allclose(a, b, rtol=1e-6, atol=1e-6)


def test_joint_margin_is_matched():
    rng = np.random.default_rng(2)
    totals = rng.uniform(500, 6000, 10)
    joint = rng.dirichlet(np.ones(8), 10).reshape(10, 2, 2, 2) * totals[:, None, None, None]
    margins = [((0, 1, 2), joint)] + _random_margins(rng, 10, totals)[3:]
    table, misfit, _ = P.rake(rng.uniform(0.1, 1, N_PROFILES), margins)
    assert misfit.max() < 1e-8
    assert np.allclose(table.reshape((10,) + SHAPE).sum(axis=(4, 5, 6)), joint, atol=1e-5)


def test_margins_with_different_totals_are_rejected():
    rng = np.random.default_rng(3)
    totals = rng.uniform(500, 6000, 5)
    margins = _random_margins(rng, 5, totals)
    margins[2] = (margins[2][0], margins[2][1] * 1.2)
    with pytest.raises(ValueError):
        P.rake(np.ones(N_PROFILES), margins)


def test_income_correction_inverts_the_earlier_error():
    rng = np.random.default_rng(4)
    true = rng.dirichlet([4, 3, 2], 200)
    stored = np.column_stack([true[:, 0] + true[:, 1], true[:, 1], true[:, 2]]) / (1 + true[:, [1]])
    fixed, clipped = P.correct_income_shares(stored)
    assert clipped == 0 and np.allclose(fixed, true, atol=1e-12)


def test_from_stored_recovers_the_table_the_earlier_scripts_should_have_made():
    """Replay the earlier procedure (margins with different totals, low income = total - high),
    then check that the rebuild equals a correct fit of the same seed."""
    rng = np.random.default_rng(5)
    n = 30
    totals = rng.uniform(800, 5000, n)
    seed = rng.uniform(0.05, 1, N_PROFILES)
    margins = _random_margins(rng, n, totals)
    correct, _, _ = P.rake(seed, margins)
    inc = margins[5][1] / totals[:, None]
    wrong_inc = np.column_stack([inc[:, 0] + inc[:, 1], inc[:, 1], inc[:, 2]])
    unit = [1.0, 2.6, 2.0, 2.6, 1.3, 1.0]                      # households, persons, adults, persons, workers, households
    tab = np.tile(seed, (n, 1)).reshape((n,) + SHAPE)
    order = [4, 0, 2, 1, 3, 5]                                 # child, age, education, sex, vehicle, income (income last)
    for _ in range(300):
        for d in order:
            target = (wrong_inc if d == 5 else margins[d][1] / totals[:, None]) * (totals * unit[d])[:, None]
            other = tuple(i + 1 for i in range(6) if i != d)
            cur = tab.sum(axis=other)
            tab *= P._expand(target / cur, (d,))
    stored = tab.reshape(n, N_PROFILES)
    stored *= (totals * 2.6 / stored.sum(axis=1))[:, None]     # the scripts rescaled to total population
    rebuilt = P.from_stored(stored)
    assert rebuilt["income_clipped"] == 0
    assert np.allclose(rebuilt["table"] / 2.6, correct, rtol=1e-5, atol=1e-5)


def test_whole_number_rounding_keeps_totals_and_expectation():
    rng = np.random.default_rng(6)
    table = rng.gamma(0.5, 20, (50, N_PROFILES))
    out = P.integerize_trs(table, np.random.default_rng(0))
    assert np.allclose(out, np.round(out)) and (out >= np.floor(table)).all() and (out <= np.floor(table) + 1).all()
    assert np.abs(out.sum(axis=1) - table.sum(axis=1)).max() <= 0.5 + 1e-9
    many = np.mean([P.integerize_trs(table[:3], np.random.default_rng(i)) for i in range(400)], axis=0)
    assert np.abs(many - table[:3]).max() < 0.35                 # close to the fractional table on average
    assert np.abs(many - table[:3]).mean() < 0.08
