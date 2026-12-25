"""Runs the whole pipeline on the real survey files. Set DP_TEST_DATA to the project folder
(the one holding Data/, Validation/ and Website/Result/) to enable these tests."""
import hashlib
import os
import shutil

import numpy as np
import pandas as pd
import pytest

from dp import census, run
from fake_census import FakeAPI, make_world

DATA = os.environ.get("DP_TEST_DATA")
pytestmark = pytest.mark.skipif(not DATA, reason="DP_TEST_DATA is not set")


def _args(out, *extra):
    return run.parser().parse_args(["--data", DATA, "--out", str(out), "--n-boot", "40", *extra])


def _digest(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def test_stored_mode_runs_and_repeats_exactly(tmp_path):
    stored = f"{DATA}/Website/Result"
    extra = ["--population", "stored", "--stored-dir", stored, "--metros", "42660", "--skip-evaluation"]
    run.run(_args(tmp_path / "a", *extra), log=lambda *_: None)
    run.run(_args(tmp_path / "b", *extra), log=lambda *_: None)
    a, b = tmp_path / "a" / "tracts" / "tract_estimates.csv", tmp_path / "b" / "tracts" / "tract_estimates.csv"
    assert _digest(a) == _digest(b)
    t = pd.read_csv(a)
    assert set(t["year"]) == {2019, 2021} and (t["estimate"] >= 0).all()
    assert ((t["lower"] <= t["estimate"] + 1e-6) & (t["estimate"] <= t["upper"] + 1e-6)).all()
    old = pd.read_csv(f"{stored}/Seattle-Tacoma-Bellevue, WA_CTresult.csv")
    new = pd.read_csv(tmp_path / "a" / "site" / "Result" / "Seattle-Tacoma-Bellevue, WA_CTresult.csv")
    assert set(old.columns) == set(new.columns) and new.shape[0] == 3


def test_census_mode_runs_offline_from_a_bundle(tmp_path):
    """Census path end to end, with the stand-in API in place of the internet."""
    data = tmp_path / "data"
    (data / "Data").mkdir(parents=True)
    for name in ("NHTS_person.csv", "PSRC_day.csv", "PSRC_person.csv"):
        os.symlink(f"{DATA}/Data/{name}", data / "Data" / name)
    pd.DataFrame({"cbsacode": [42660, 42660, 38900], "cbsatitle": ["Seattle-Tacoma-Bellevue, WA"] * 2 + ["Portland-Vancouver-Hillsboro, OR-WA"],
                  "fipsstatecode": [53, 53, 41], "fipscountycode": [33, 61, 51]}).to_csv(data / "Data" / "cbsa_ct_cross.csv", index=False)
    from dp import metros
    crosswalk = metros.load_crosswalk(str(data))
    client = census.Client(opener=FakeAPI(make_world()), log=lambda *_: None)
    census.fetch_bundle(client, crosswalk, ["42660", "38900"], [2019], str(tmp_path / "bundle"), log=lambda *_: None)
    args = run.parser().parse_args(["--data", str(data), "--out", str(tmp_path / "out"), "--n-boot", "40", "--population", "census",
                                    "--census-bundle", str(tmp_path / "bundle"), "--years", "2019", "--skip-evaluation"])
    run.run(args, log=lambda *_: None)
    t = pd.read_csv(tmp_path / "out" / "tracts" / "tract_estimates.csv", dtype={"geoid": str})
    assert set(t["cbsa"].astype(str)) == {"42660", "38900"} and t["geoid"].str.len().eq(11).all()
    assert {"group_quarters_share", "no_household_tables"} <= set(t.columns)
    assert np.isfinite(t["estimate"]).all() and (t["per_resident"].dropna() > 0).all()
