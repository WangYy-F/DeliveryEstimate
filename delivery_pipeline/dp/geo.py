"""Census relationship files that link tracts to Public Use Microdata Areas (PUMAs).

They are needed only for the check against the diary survey, whose respondents are located
by home PUMA (2010 definition). Estimates for 2019 use 2010 tract boundaries and map to PUMAs
directly. Estimates for 2021 use 2020 boundaries, so each 2020 tract is first split over the
2010 tracts it overlaps, by land area.

The files are public and need no key. `fetch_relationships` stores the rows of the requested
states next to the census bundle, so later runs are offline.
"""
import io
import os
import urllib.request

import pandas as pd

REL_TRACT10_PUMA10 = "https://www2.census.gov/geo/docs/maps-data/data/rel/2010_Census_Tract_to_2010_PUMA.txt"
REL_TRACT20_TRACT10 = "https://www2.census.gov/geo/docs/maps-data/data/rel2020/tract/tab20_tract20_tract10_st{state}.txt"
FILE10, FILE20 = "tract10_puma10.csv.gz", "tract20_tract10.csv.gz"
# Tract boundaries behind each estimate year (ACS 5-year files ending in 2020 or later use 2020 tracts)
TRACT_VINTAGE = {2019: 2010, 2021: 2020}


def _get(url: str, timeout: int = 300) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def parse_tract10_puma10(raw: bytes, states) -> pd.DataFrame:
    d = pd.read_csv(io.BytesIO(raw), dtype=str)
    d = d[d["STATEFP"].isin(set(states))]
    return pd.DataFrame({"geoid10": d["STATEFP"] + d["COUNTYFP"] + d["TRACTCE"], "puma": d["PUMA5CE"]})


def parse_tract20_tract10(raw: bytes) -> pd.DataFrame:
    """Share of each 2020 tract's land area that lies in each 2010 tract."""
    d = pd.read_csv(io.BytesIO(raw), sep="|", dtype=str, encoding="utf-8-sig")
    out = pd.DataFrame({"geoid20": d["GEOID_TRACT_20"], "geoid10": d["GEOID_TRACT_10"],
                        "part": pd.to_numeric(d["AREALAND_PART"], errors="coerce").fillna(0.0)})
    out = out.dropna(subset=["geoid20", "geoid10"])
    total = out.groupby("geoid20")["part"].transform("sum")
    count = out.groupby("geoid20")["part"].transform("size")
    out["share"] = (out["part"] / total).where(total > 0, 1.0 / count)      # water-only tracts: equal split
    return out[["geoid20", "geoid10", "share"]]


def fetch_relationships(folder: str, states=("53",), opener=None, log=print) -> None:
    """Download the two relationship files for `states` (FIPS codes) into `folder`."""
    get = opener or _get
    os.makedirs(folder, exist_ok=True)
    parse_tract10_puma10(get(REL_TRACT10_PUMA10), states).to_csv(f"{folder}/{FILE10}", index=False)
    parts = [parse_tract20_tract10(get(REL_TRACT20_TRACT10.format(state=s))) for s in states]
    pd.concat(parts, ignore_index=True).to_csv(f"{folder}/{FILE20}", index=False)
    log(f"tract-to-PUMA relationship files written to {folder}")


def load_relationships(folder: str):
    """(tract10 -> puma, tract20 -> tract10 shares), or None when the files are not there."""
    a, b = f"{folder}/{FILE10}", f"{folder}/{FILE20}"
    if not (folder and os.path.exists(a) and os.path.exists(b)):
        return None
    return pd.read_csv(a, dtype=str), pd.read_csv(b, dtype={"geoid20": str, "geoid10": str})


def tracts_to_pumas(tracts: pd.DataFrame, rel10: pd.DataFrame, rel20: pd.DataFrame, vintage: dict = None) -> pd.DataFrame:
    """Residents and estimated deliveries by year and 2010 PUMA.

    `tracts` needs columns geoid, year, residents, estimate. A tract that straddles PUMAs
    (only possible for 2020 tracts) is divided by land area.
    """
    vintage = vintage or TRACT_VINTAGE
    puma_of = rel10.set_index("geoid10")["puma"]
    rows = []
    for year, t in tracts.groupby("year"):
        t = t[["geoid", "residents", "estimate"]].astype({"geoid": str})
        if vintage.get(int(year), 2010) == 2010:
            t = t.assign(geoid10=t["geoid"], share=1.0)
        else:
            t = t.merge(rel20, left_on="geoid", right_on="geoid20", how="left")
        t["puma"] = t["geoid10"].map(puma_of)
        t = t.dropna(subset=["puma"])
        g = (t.assign(residents=t["residents"] * t["share"], estimate=t["estimate"] * t["share"])
              .groupby("puma")[["residents", "estimate"]].sum().reset_index())
        g.insert(0, "year", int(year))
        rows.append(g)
    return pd.concat(rows, ignore_index=True)
