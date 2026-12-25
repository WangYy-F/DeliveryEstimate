"""Census inputs: tract tables (ACS 5-year) and microdata (ACS 1-year PUMS).

Two stages, so the download can run on any computer and the rest can run offline:

    fetch_bundle(...)      needs internet; writes a small folder (the "bundle")
    load_bundle(...)       reads the bundle; no internet

Everything is put on one unit: household residents aged 16 or older.

Tract tables used (variables are found by their labels, not by position, and the labels
are written to `variables_<year>.json` so the choice can be audited):

    B23001  population 16 and over by sex
    B15001  population 18 and over by sex, age group and educational attainment
    B11005  households with one or more people under 18
    B19001  households by income bracket
    B08201  households with no vehicle available
    B26001  group quarters population;  B01003 total population

Household tables are converted to residents aged 16+ with the average number of such
residents per household in each category, taken from the microdata of the metro's states.
"""
import gzip
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from .config import N_PROFILES, profile_index

BASE = "https://api.census.gov/data"
TRACT_COLUMNS = ["pop_total", "gq", "m16", "f16", "m18", "f18", "m65", "f65", "mcol_u65", "mcol_65", "fcol_u65",
                 "fcol_65", "hh_total", "hh_child", "hh_inc_total", "hh_low", "hh_mid", "hh_high", "hh_veh_total",
                 "hh_noveh"]
PUMS_VARS = ["SERIALNO", "PWGTP", "WGTP", "AGEP", "SEX", "SCHL", "VEH", "HINCP", "ADJINC"]
_COLLEGE = {"bachelor's degree", "graduate or professional degree"}
_SENIOR = "65 years and over"


class CensusError(RuntimeError):
    pass


class Client:
    """Minimal Census Data API client with an on-disk cache and retries.

    The API key is read from the environment by the caller and is never written to the
    cache, the bundle or the logs.
    """

    def __init__(self, key: str = None, cache_dir: str = None, opener=None, retries: int = 4, pause: float = 2.0,
                 timeout: int = 300, log=print):
        self.key, self.cache_dir, self.retries, self.pause, self.timeout, self.log = key, cache_dir, retries, pause, timeout, log
        self._open = opener or self._http
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

    def _http(self, url: str) -> bytes:
        with urllib.request.urlopen(url, timeout=self.timeout) as r:
            if "key" in r.geturl().rsplit("/", 1)[-1] and r.geturl().endswith(".html"):
                # the API redirects to missing_key.html / invalid_key.html instead of answering
                raise CensusError("the Census API did not accept the request without a valid key; "
                                  "set the CENSUS_API_KEY environment variable")
            return r.read()

    def get(self, path: str, params: list = None):
        """GET `<BASE>/<path>` with query `params` (list of pairs); returns parsed JSON."""
        query = urllib.parse.urlencode(params or [], safe="*:,()")
        ident = hashlib.sha1(f"{path}?{query}".encode()).hexdigest()
        cached = f"{self.cache_dir}/{ident}.json.gz" if self.cache_dir else None
        if cached and os.path.exists(cached):
            with gzip.open(cached, "rt") as f:
                return json.load(f)
        url = f"{BASE}/{path}" + (f"?{query}" if query else "")
        if self.key:
            url += ("&" if query else "?") + "key=" + urllib.parse.quote(self.key)
        last = None
        for attempt in range(self.retries):
            try:
                data = json.loads(self._open(url).decode("utf-8"))
                if cached:
                    with gzip.open(cached, "wt") as f:
                        json.dump(data, f)
                return data
            except CensusError:
                raise
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}"
                if e.code in (400, 404):                       # a wrong request will not improve on retry
                    break
            except Exception as e:                             # timeouts, resets, bad JSON
                last = f"{type(e).__name__}: {e}"
            time.sleep(self.pause * (attempt + 1))
        raise CensusError(f"request failed ({last}): {path}?{query}")


# ---------------------------------------------------------------- variables by label

def _path(label: str) -> tuple:
    parts = [p.strip().rstrip(":").strip().lower() for p in label.split("!!")]
    return tuple(parts[1:] if parts and parts[0] == "estimate" else parts)


def group_paths(client: Client, year: int, group: str) -> dict:
    """label path -> variable code, for the estimate variables of one table."""
    meta = client.get(f"{year}/acs/acs5/groups/{group}.json")
    out = {}
    for code, info in meta.get("variables", {}).items():
        if re.fullmatch(rf"{group}_\d{{3}}E", code):
            out[_path(info.get("label", ""))] = code
    if not out:
        raise CensusError(f"table {group} has no estimate variables for {year}")
    return out


def _need(paths: dict, group: str, path: tuple) -> str:
    if path not in paths:
        near = [" > ".join(p) for p in paths if len(p) == len(path)][:12]
        raise CensusError(f"table {group}: no variable labelled {' > '.join(path)}. Labels at that level: {near}")
    return paths[path]


def _income_floor(text: str) -> int:
    if text.startswith("less than"):
        return 0
    m = re.match(r"\$([\d,]+)", text)
    if not m:
        raise CensusError(f"cannot read an income bracket from: {text}")
    return int(m.group(1).replace(",", ""))


def resolve_variables(client: Client, year: int) -> dict:
    """Bundle column -> list of variable codes to add up."""
    cols = {}
    b = group_paths(client, year, "B23001")
    cols["m16"] = [_need(b, "B23001", ("total", "male"))]
    cols["f16"] = [_need(b, "B23001", ("total", "female"))]
    e = group_paths(client, year, "B15001")
    for sex, tag in (("male", "m"), ("female", "f")):
        cols[f"{tag}18"] = [_need(e, "B15001", ("total", sex))]
        cols[f"{tag}65"] = [_need(e, "B15001", ("total", sex, _SENIOR))]
        ages = sorted({p[2] for p in e if len(p) == 4 and p[1] == sex})
        if _SENIOR not in ages or len(ages) < 2:
            raise CensusError(f"table B15001: unexpected age groups for {sex}: {ages}")
        cols[f"{tag}col_65"] = [_need(e, "B15001", ("total", sex, _SENIOR, a)) for a in sorted(_COLLEGE)]
        cols[f"{tag}col_u65"] = [_need(e, "B15001", ("total", sex, age, a)) for age in ages if age != _SENIOR
                                 for a in sorted(_COLLEGE)]
    h = group_paths(client, year, "B11005")
    cols["hh_total"] = [_need(h, "B11005", ("total",))]
    cols["hh_child"] = [_need(h, "B11005", ("total", "households with one or more people under 18 years"))]
    i = group_paths(client, year, "B19001")
    cols["hh_inc_total"] = [_need(i, "B19001", ("total",))]
    brackets = {p[1]: c for p, c in i.items() if len(p) == 2}
    floors = {name: _income_floor(name) for name in brackets}
    cols["hh_low"] = [brackets[n] for n in brackets if floors[n] < 75000]
    cols["hh_mid"] = [brackets[n] for n in brackets if 75000 <= floors[n] < 150000]
    cols["hh_high"] = [brackets[n] for n in brackets if floors[n] >= 150000]
    if 75000 not in floors.values() or 150000 not in floors.values():
        raise CensusError(f"table B19001: brackets do not break at $75,000 and $150,000: {sorted(floors.values())}")
    v = group_paths(client, year, "B08201")
    cols["hh_veh_total"] = [_need(v, "B08201", ("total",))]
    cols["hh_noveh"] = [_need(v, "B08201", ("total", "no vehicle available"))]
    cols["gq"] = [_need(group_paths(client, year, "B26001"), "B26001", ("total",))]
    cols["pop_total"] = [_need(group_paths(client, year, "B01003"), "B01003", ("total",))]
    return cols


# ---------------------------------------------------------------- downloads

def _rows(data) -> pd.DataFrame:
    if not isinstance(data, list) or len(data) < 1:
        raise CensusError("unexpected response from the Census API")
    return pd.DataFrame(data[1:], columns=data[0])


def fetch_tracts(client: Client, year: int, state: str, counties: list, columns: dict) -> pd.DataFrame:
    """Tract counts for the listed counties of one state, in bundle columns."""
    codes = sorted({c for group in columns.values() for c in group})
    frames = []
    for k in range(0, len(codes), 45):                         # the API takes at most 50 variables per call
        chunk = codes[k:k + 45]
        get = ",".join((["NAME"] if k == 0 else []) + chunk)
        try:
            df = _rows(client.get(f"{year}/acs/acs5", [("get", get), ("for", "tract:*"), ("in", f"state:{state}"),
                                                         ("in", "county:*")]))
            df = df[df["county"].isin(counties)]
        except CensusError as e:                               # older vintages need one call per county
            if "valid key" in str(e):
                raise
            parts = [_rows(client.get(f"{year}/acs/acs5", [("get", get), ("for", "tract:*"),
                                                             ("in", f"state:{state} county:{c}")])) for c in counties]
            df = pd.concat(parts, ignore_index=True)
        df["geoid"] = df["state"] + df["county"] + df["tract"]
        frames.append(df.set_index("geoid").drop(columns=["state", "county", "tract"]))
    raw = pd.concat(frames, axis=1)
    out = pd.DataFrame({"name": raw["NAME"]}, index=raw.index)
    values = raw[codes].apply(pd.to_numeric, errors="coerce")
    out["bad_values"] = (values.isna() | (values < 0)).sum(axis=1)
    values = values.where(values >= 0).fillna(0.0)
    for col in TRACT_COLUMNS:
        out[col] = values[columns[col]].sum(axis=1)
    return out.reset_index()


def reduce_pums(df: pd.DataFrame) -> dict:
    """Microdata of one state -> what the pipeline needs.

    seed        weighted residents aged 16+ in households, by profile [96]
    households  weighted households by vehicle (0/1), child (0/1) and income tier (0/1/2)
    persons16   weighted residents aged 16+ in those same categories
    """
    d = df[PUMS_VARS].copy()
    for c in PUMS_VARS[1:]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[(d["WGTP"] > 0) & d["AGEP"].notna()]                 # WGTP is zero for group-quarters residents
    d = d[d["VEH"] >= 0]
    child = d.groupby("SERIALNO")["AGEP"].transform("min") < 18
    # ADJINC brings income to the survey year's dollars. The API returns it as a factor (1.010145);
    # the downloadable files store the same number without the decimal point (1010145).
    factor = np.where(d["ADJINC"] > 100, d["ADJINC"] / 1e6, d["ADJINC"])
    income = d["HINCP"] * factor
    d = d.assign(cyc=child.astype(int), car=(d["VEH"] >= 1).astype(int),
                 inc=np.select([income < 75000, income < 150000], [0, 1], default=2))
    hh = d.drop_duplicates("SERIALNO")
    adults = d[d["AGEP"] >= 16]
    pid = profile_index((adults["AGEP"] >= 65).astype(int), (adults["SEX"] == 2).astype(int),
                        (adults["SCHL"] >= 21).astype(int), adults["car"], adults["cyc"], adults["inc"])
    out = {"seed": np.bincount(pid, weights=adults["PWGTP"], minlength=N_PROFILES), "records": int(len(adults))}
    for name, levels in (("car", 2), ("cyc", 2), ("inc", 3)):
        out[f"households_{name}"] = np.bincount(hh[name], weights=hh["WGTP"], minlength=levels)
        out[f"persons16_{name}"] = np.bincount(adults[name], weights=adults["PWGTP"], minlength=levels)
    return out


def fetch_pums(client: Client, year: int, state: str) -> dict:
    data = client.get(f"{year}/acs/acs1/pums", [("get", ",".join(PUMS_VARS)), ("for", f"state:{state}")])
    return reduce_pums(_rows(data))


def fetch_bundle(client: Client, crosswalk: pd.DataFrame, cbsa_codes: list, years: list, out_dir: str, log=print):
    """Download everything the pipeline needs for these metros and years into `out_dir`."""
    from . import metros
    os.makedirs(out_dir, exist_ok=True)
    wanted = metros.county_table(crosswalk, cbsa_codes)
    if wanted.empty:
        raise CensusError("none of the requested metros are in the county-to-metro table")
    for year in years:
        columns = resolve_variables(client, year)
        with open(f"{out_dir}/variables_{year}.json", "w") as f:
            json.dump(columns, f, indent=1)
        frames = []
        for state, part in wanted.groupby("state"):
            t = fetch_tracts(client, year, state, sorted(part["county"].unique()), columns)
            county_to_cbsa = dict(zip(part["state"] + part["county"], part["cbsa"]))
            t.insert(1, "cbsa", t["geoid"].str[:5].map(county_to_cbsa))
            frames.append(t)
            log(f"  {year} tracts, state {state}: {len(t):,}")
        pd.concat(frames, ignore_index=True).to_csv(f"{out_dir}/tracts_{year}.csv.gz", index=False)
        rows = []
        for state in sorted(wanted["state"].unique()):
            p = fetch_pums(client, year, state)
            rows.append(dict(state=state, kind="records", level=0, households=np.nan, persons16=p["records"]))
            for i, v in enumerate(p["seed"]):
                rows.append(dict(state=state, kind="seed", level=i, households=np.nan, persons16=v))
            for name in ("car", "cyc", "inc"):
                for i, (a, b) in enumerate(zip(p[f"households_{name}"], p[f"persons16_{name}"])):
                    rows.append(dict(state=state, kind=name, level=i, households=a, persons16=b))
            log(f"  {year} microdata, state {state}: {p['records']:,} residents aged 16+")
        pd.DataFrame(rows).to_csv(f"{out_dir}/microdata_{year}.csv", index=False)
    log(f"bundle written to {out_dir}")


# ---------------------------------------------------------------- offline use

class Bundle:
    def __init__(self, folder: str):
        self.folder = folder
        self._tracts, self._micro = {}, {}

    def has(self, year: int) -> bool:
        return os.path.exists(f"{self.folder}/tracts_{year}.csv.gz") and os.path.exists(f"{self.folder}/microdata_{year}.csv")

    def tracts(self, year: int, cbsa: str) -> pd.DataFrame:
        if year not in self._tracts:
            self._tracts[year] = pd.read_csv(f"{self.folder}/tracts_{year}.csv.gz", dtype={"geoid": str, "cbsa": str})
        t = self._tracts[year]
        return t[t["cbsa"] == str(cbsa)].reset_index(drop=True)

    def records(self, year: int) -> float:
        """Person records (residents aged 16+ in households) behind the microdata summaries."""
        if year not in self._micro:
            self._micro[year] = pd.read_csv(f"{self.folder}/microdata_{year}.csv", dtype={"state": str})
        m = self._micro[year]
        return float(m.loc[m["kind"] == "records", "persons16"].sum())

    def microdata(self, year: int, states: list) -> dict:
        if year not in self._micro:
            self._micro[year] = pd.read_csv(f"{self.folder}/microdata_{year}.csv", dtype={"state": str})
        m = self._micro[year]
        m = m[m["state"].isin(states)]
        if m.empty:
            raise CensusError(f"no microdata in the bundle for states {states}, {year}")
        agg = m.groupby(["kind", "level"])[["households", "persons16"]].sum()
        out = {"seed": agg.loc["seed", "persons16"].sort_index().values}
        for name in ("car", "cyc", "inc"):
            a = agg.loc[name].sort_index()
            out[f"per_household_{name}"] = (a["persons16"] / a["households"]).values
        return out


def build_population(bundle: Bundle, crosswalk: pd.DataFrame, cbsa: str, year: int, opt) -> dict:
    """Tract-by-profile table for one metro and year from the bundle."""
    from . import population
    t = bundle.tracts(year, cbsa)
    if t.empty:
        raise CensusError(f"no tracts in the bundle for metro {cbsa}, {year}")
    states = sorted(set(t["geoid"].str[:2]))
    built = population.from_census(t, bundle.microdata(year, states), opt.seed_floor, opt.raking_tol, opt.raking_max_iter)
    built["names"], built["geoid"] = list(t["name"]), list(t["geoid"])
    return built
