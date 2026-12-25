"""Which metros to run, and which counties they contain."""
import os

import pandas as pd


# The travel survey uses older metro codes than the county-to-metro table for one area.
SURVEY_TO_TABLE = {"17460": "17410"}            # Cleveland-Elyria, OH -> Cleveland, OH
# Connecticut replaced counties with planning regions in 2022; ACS tables up to 2021 need the old counties.
COUNTY_OVERRIDES = {"25540": [("09", "003"), ("09", "007"), ("09", "013")]}   # Hartford: Hartford, Middlesex, Tolland


def _safe(title: str) -> str:
    return title.replace("/", " ")


def load_crosswalk(root: str) -> pd.DataFrame:
    """County-to-metro table (`Data/cbsa_ct_cross.csv`)."""
    cw = pd.read_csv(f"{root}/Data/cbsa_ct_cross.csv", encoding="latin-1")
    cw = cw.dropna(subset=["cbsacode", "fipsstatecode", "fipscountycode"])
    return pd.DataFrame({"cbsa": cw["cbsacode"].astype(int).astype(str), "area": cw["cbsatitle"].map(_safe),
                         "state": cw["fipsstatecode"].astype(int).map("{:02d}".format),
                         "county": cw["fipscountycode"].astype(int).map("{:03d}".format)})


def stored_areas(stored_dir: str, crosswalk: pd.DataFrame) -> pd.DataFrame:
    """Areas that have a stored population file, with their metro code."""
    names = sorted(f[:-len("_population.csv")] for f in os.listdir(stored_dir) if f.endswith("_population.csv"))
    code = crosswalk.drop_duplicates("area").set_index("area")["cbsa"]
    missing = [n for n in names if n not in code.index]
    if missing:
        raise ValueError(f"no metro code found for: {missing}")
    return pd.DataFrame({"area": names, "cbsa": [code[n] for n in names]})


def survey_areas(crosswalk: pd.DataFrame, cbsa_codes) -> pd.DataFrame:
    """Areas for a list of metro codes (for example the metros identified in the travel survey)."""
    t = crosswalk.drop_duplicates("cbsa").set_index("cbsa")["area"]
    keep = [c for c in cbsa_codes if SURVEY_TO_TABLE.get(c, c) in t.index]
    return pd.DataFrame({"area": [t[SURVEY_TO_TABLE.get(c, c)] for c in keep], "cbsa": keep})


def counties(crosswalk: pd.DataFrame, cbsa: str) -> list:
    """(state, county) pairs of a metro, given its travel-survey code."""
    cbsa = str(cbsa)
    if cbsa in COUNTY_OVERRIDES:
        return list(COUNTY_OVERRIDES[cbsa])
    rows = crosswalk[crosswalk["cbsa"] == SURVEY_TO_TABLE.get(cbsa, cbsa)]
    return sorted(set(zip(rows["state"], rows["county"])))


def county_table(crosswalk: pd.DataFrame, cbsa_codes) -> pd.DataFrame:
    """One row per (metro, state, county) for the listed travel-survey codes."""
    rows = [dict(cbsa=str(c), state=s, county=k) for c in cbsa_codes for s, k in counties(crosswalk, c)]
    return pd.DataFrame(rows, columns=["cbsa", "state", "county"])
