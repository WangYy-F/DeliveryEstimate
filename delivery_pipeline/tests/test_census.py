import glob
import gzip
import os

import numpy as np
import pandas as pd
import pytest

from dp import census, population
from dp.config import GRID, Options, profile_index
from fake_census import FakeAPI, make_world

KEY = "not-a-real-key-123"


@pytest.fixture(scope="module")
def world():
    return make_world()


@pytest.fixture(scope="module")
def crosswalk():
    return pd.DataFrame({"cbsa": ["42660", "42660", "38900"], "area": ["Seattle", "Seattle", "Portland"],
                         "state": ["53", "53", "41"], "county": ["033", "061", "051"]})


def test_variables_are_found_by_label(world):
    cols = census.resolve_variables(census.Client(opener=FakeAPI(world)), 2019)
    assert cols["m16"] == ["B23001_002E"] and cols["f16"] == ["B23001_088E"]
    assert cols["m18"] == ["B15001_002E"] and cols["f18"] == ["B15001_043E"]
    assert cols["m65"] == ["B15001_035E"] and cols["f65"] == ["B15001_076E"]
    assert sorted(cols["mcol_65"]) == ["B15001_041E", "B15001_042E"]
    assert sorted(cols["fcol_65"]) == ["B15001_082E", "B15001_083E"]
    assert sorted(cols["mcol_u65"]) == ["B15001_009E", "B15001_010E", "B15001_017E", "B15001_018E", "B15001_025E",
                                        "B15001_026E", "B15001_033E", "B15001_034E"]
    assert cols["hh_child"] == ["B11005_002E"] and cols["hh_noveh"] == ["B08201_002E"]
    assert sorted(cols["hh_low"]) == [f"B19001_{i:03d}E" for i in range(2, 13)]
    assert sorted(cols["hh_mid"]) == ["B19001_013E", "B19001_014E", "B19001_015E"]
    assert sorted(cols["hh_high"]) == ["B19001_016E", "B19001_017E"]


def test_a_missing_label_stops_the_run_with_a_clear_message(world):
    api = FakeAPI(world, drop_label=("B11005", "Estimate!!Total:!!Households with one or more people under 18 years:"))
    with pytest.raises(census.CensusError, match="one or more people under 18"):
        census.resolve_variables(census.Client(opener=api), 2019)


def _truth(world, counties):
    d = world[(world.state + world.county).isin(counties)]
    hh = d[~d.gq]
    kid = hh.groupby("hh")["age"].transform("min") < 18
    a = hh[hh.age >= 16].assign(cyc=kid[hh.age >= 16].astype(int))
    pid = profile_index((a.age >= 65).astype(int), (a.sex == 2).astype(int), (a.schl >= 21).astype(int),
                        (a.veh >= 1).astype(int), a.cyc, np.select([a.income < 75000, a.income < 150000], [0, 1], 2))
    return d, np.bincount(pid, minlength=96).astype(float)


def test_bundle_round_trip_and_population(world, crosswalk, tmp_path):
    api = FakeAPI(world)
    client = census.Client(key=KEY, cache_dir=str(tmp_path / "cache"), opener=api, pause=0, log=lambda *_: None)
    census.fetch_bundle(client, crosswalk, ["42660", "38900"], [2019], str(tmp_path / "bundle"), log=lambda *_: None)
    calls = api.calls
    assert all("key=" + KEY in u for u in api.urls)

    # the key is sent with requests but never stored
    for path in glob.glob(str(tmp_path / "**" / "*"), recursive=True):
        if os.path.isfile(path):
            raw = gzip.open(path, "rb").read() if path.endswith(".gz") else open(path, "rb").read()
            assert KEY.encode() not in raw

    # a second download is served from the cache
    census.fetch_bundle(client, crosswalk, ["42660", "38900"], [2019], str(tmp_path / "bundle2"), log=lambda *_: None)
    assert api.calls == calls

    bundle = census.Bundle(str(tmp_path / "bundle"))
    assert bundle.has(2019) and not bundle.has(2021)
    t = bundle.tracts(2019, "42660")
    d, truth_joint = _truth(world, ["53033", "53061"])
    assert len(t) == d.groupby(["county", "tract"]).ngroups
    assert t["pop_total"].sum() == len(d) and t["gq"].sum() == d.gq.sum()
    assert (t["m16"] + t["f16"]).sum() == (d.age >= 16).sum()
    assert t["hh_total"].sum() == d[~d.gq].hh.nunique()
    assert (t["hh_low"] + t["hh_mid"] + t["hh_high"] == t["hh_inc_total"]).all()

    built = census.build_population(bundle, crosswalk, "42660", 2019, Options())
    table = built["table"]
    assert built["misfit"].max() < 1e-8
    # universe: residents aged 16+ minus group quarters
    assert np.allclose(table.sum(axis=1), (t["m16"] + t["f16"] - t["gq"]).clip(lower=0))
    assert abs(table.sum() - truth_joint.sum()) / truth_joint.sum() < 1e-9
    # the dormitory tracts are flagged
    assert (built["flags"]["group_quarters_share"] > 0.10).sum() == 2
    # one-attribute shares of the fitted metro population are close to the truth
    # (not exact: the dormitory residents are spread over profiles like everyone else)
    fit_metro = table.sum(axis=0)
    for k in GRID.columns:
        for v in sorted(GRID[k].unique()):
            sel = GRID[k].values == v
            assert abs(fit_metro[sel].sum() / fit_metro.sum() - truth_joint[sel].sum() / truth_joint.sum()) < 0.03, (k, v)
    assert np.corrcoef(fit_metro, truth_joint)[0, 1] > 0.98


def test_household_tables_are_converted_to_residents(world, crosswalk, tmp_path):
    client = census.Client(opener=FakeAPI(world), log=lambda *_: None)
    census.fetch_bundle(client, crosswalk, ["38900"], [2019], str(tmp_path / "b"), log=lambda *_: None)
    bundle = census.Bundle(str(tmp_path / "b"))
    t, micro = bundle.tracts(2019, "38900"), bundle.microdata(2019, ["41"])
    built = population.from_census(t, micro)
    shares = population.one_way_shares(built["table"])
    k = micro["per_household_cyc"]
    expect = t["hh_child"] * k[1] / (t["hh_child"] * k[1] + (t["hh_total"] - t["hh_child"]) * k[0])
    assert np.allclose(shares[4][:, 0], expect, atol=1e-8)
    # the conversion matters: households with a child hold more residents aged 16+
    assert k[1] > k[0] and (expect > t["hh_child"] / t["hh_total"]).all()
    # microdata factors equal the made-up truth
    d = world[(world.state == "41") & ~world.gq]
    per_hh = d[d.age >= 16].groupby("hh").size()
    kid = d.groupby("hh")["age"].min() < 18
    assert np.isclose(k[1], per_hh[kid[per_hh.index]].mean()) and np.isclose(k[0], per_hh[~kid[per_hh.index]].mean())


def test_one_call_per_county_when_statewide_queries_are_refused(world, crosswalk, tmp_path):
    api = FakeAPI(world, statewide_ok=False)
    client = census.Client(opener=api, pause=0, log=lambda *_: None)
    census.fetch_bundle(client, crosswalk, ["42660"], [2019], str(tmp_path / "b"), log=lambda *_: None)
    t = census.Bundle(str(tmp_path / "b")).tracts(2019, "42660")
    assert sorted(set(t["geoid"].str[:5])) == ["53033", "53061"]


@pytest.mark.parametrize("adjinc", ["1.010145", "1010145"])
def test_income_adjustment_factor_is_read_in_either_form(world, adjinc):
    client = census.Client(opener=FakeAPI(world, adjinc=adjinc), log=lambda *_: None)
    p = census.fetch_pums(client, 2019, "41")
    d = world[(world.state == "41") & ~world.gq].drop_duplicates("hh")
    truth = np.array([(d.income < 75000).sum(), ((d.income >= 75000) & (d.income < 150000)).sum(), (d.income >= 150000).sum()]) * 20.0
    assert np.allclose(p["households_inc"], truth)


def test_a_refused_key_is_reported_plainly_and_not_retried(world):
    calls = []

    def opener(url):
        calls.append(url)
        if "/groups/" in url:
            return FakeAPI(world)(url)
        raise census.CensusError("the Census API did not accept the request without a valid key; set the CENSUS_API_KEY environment variable")

    client = census.Client(opener=opener, pause=0, log=lambda *_: None)
    cols = census.resolve_variables(client, 2019)
    n = len(calls)
    with pytest.raises(census.CensusError, match="valid key"):
        census.fetch_tracts(client, 2019, "53", ["033"], cols)
    assert len(calls) == n + 1                                   # one attempt, no per-county fallback
