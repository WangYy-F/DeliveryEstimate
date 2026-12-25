"""A stand-in for the Census Data API, built from a made-up population with known answers.

Response shapes follow the real API: JSON arrays of string values with a header row, and
group metadata keyed by variable code with `Estimate!!Total:!!...` labels.
"""
import json
import urllib.error
import urllib.parse

import numpy as np
import pandas as pd

AGES_15001 = ["18 to 24 years", "25 to 34 years", "35 to 44 years", "45 to 64 years", "65 years and over"]
ATTAIN = ["Less than 9th grade", "9th to 12th grade, no diploma", "High school graduate (includes equivalency)",
          "Some college, no degree", "Associate's degree", "Bachelor's degree", "Graduate or professional degree"]
AGES_23001 = ["16 to 19 years", "20 and 21 years", "22 to 24 years", "25 to 29 years", "30 to 34 years", "35 to 44 years",
              "45 to 54 years", "55 to 59 years", "60 and 61 years", "62 to 64 years", "65 to 69 years", "70 to 74 years",
              "75 years and over"]
INCOME = ["Less than $10,000", "$10,000 to $14,999", "$15,000 to $19,999", "$20,000 to $24,999", "$25,000 to $29,999",
          "$30,000 to $34,999", "$35,000 to $39,999", "$40,000 to $44,999", "$45,000 to $49,999", "$50,000 to $59,999",
          "$60,000 to $74,999", "$75,000 to $99,999", "$100,000 to $124,999", "$125,000 to $149,999",
          "$150,000 to $199,999", "$200,000 or more"]
INCOME_FLOOR = [0, 10000, 15000, 20000, 25000, 30000, 35000, 40000, 45000, 50000, 60000, 75000, 100000, 125000, 150000, 200000]


def _labels():
    """group -> ordered list of labels, numbered from 001 as in the published tables."""
    g = {}
    b = ["Estimate!!Total:"]
    for sex in ("Male", "Female"):
        b.append(f"Estimate!!Total:!!{sex}:")
        for i, age in enumerate(AGES_23001):
            head = f"Estimate!!Total:!!{sex}:!!{age}:"
            b.append(head)
            b.append(head + "!!In labor force:")
            if i < 10:
                b += [head + "!!In labor force:!!In Armed Forces", head + "!!In labor force:!!Civilian:",
                      head + "!!In labor force:!!Civilian:!!Employed", head + "!!In labor force:!!Civilian:!!Unemployed"]
            else:
                b += [head + "!!In labor force:!!Employed", head + "!!In labor force:!!Unemployed"]
            b.append(head + "!!Not in labor force")
    g["B23001"] = b
    e = ["Estimate!!Total:"]
    for sex in ("Male", "Female"):
        e.append(f"Estimate!!Total:!!{sex}:")
        for age in AGES_15001:
            e.append(f"Estimate!!Total:!!{sex}:!!{age}:")
            e += [f"Estimate!!Total:!!{sex}:!!{age}:!!{a}" for a in ATTAIN]
    g["B15001"] = e
    g["B11005"] = ["Estimate!!Total:", "Estimate!!Total:!!Households with one or more people under 18 years:",
                   "Estimate!!Total:!!Households with one or more people under 18 years:!!Family households:",
                   "Estimate!!Total:!!Households with no people under 18 years:"]
    g["B19001"] = ["Estimate!!Total:"] + [f"Estimate!!Total:!!{x}" for x in INCOME]
    g["B08201"] = ["Estimate!!Total:", "Estimate!!Total:!!No vehicle available", "Estimate!!Total:!!1 vehicle available",
                   "Estimate!!Total:!!2 vehicles available", "Estimate!!Total:!!3 vehicles available",
                   "Estimate!!Total:!!4 or more vehicles available", "Estimate!!Total:!!1-person household:",
                   "Estimate!!Total:!!1-person household:!!No vehicle available"]
    g["B26001"] = ["Estimate!!Total:"]
    g["B01003"] = ["Estimate!!Total"]
    return g


def make_world(seed=1, tracts_per_county=6):
    """Households and people for 2 states / 3 counties, with attributes that depend on each other."""
    rng = np.random.default_rng(seed)
    geo = [("53", "033"), ("53", "061"), ("41", "051")]
    rows, hh_id = [], 0
    for state, county in geo:
        for t in range(tracts_per_county):
            tract = f"{100 * (t + 1):06d}"
            rich, family = rng.uniform(0.1, 0.6), rng.uniform(0.15, 0.55)
            for _ in range(rng.integers(150, 320)):
                hh_id += 1
                income = float(rng.choice([20000, 60000, 90000, 130000, 180000, 260000],
                                          p=np.array([.25, .25, .15, .15, .1, .1]) * (1 - rich) + np.array([.05, .1, .15, .2, .25, .25]) * rich))
                has_kids = rng.random() < family * (1.2 if income > 75000 else 0.8)
                veh = int(rng.random() < (0.97 if income > 75000 else 0.8)) * int(rng.integers(1, 4))
                adults = int(rng.integers(1, 4)) if has_kids else int(rng.integers(1, 3))
                senior_hh = (not has_kids) and rng.random() < 0.3
                for _ in range(adults):
                    age = int(rng.integers(66, 90)) if senior_hh else int(rng.integers(18, 65))
                    college = rng.random() < (0.6 if income > 100000 else 0.25) * (0.8 if age >= 65 else 1.0)
                    rows.append(dict(state=state, county=county, tract=tract, hh=hh_id, gq=False, age=age,
                                     sex=int(rng.integers(1, 3)), schl=21 if college else int(rng.choice([12, 16, 19, 20])),
                                     veh=veh, income=income))
                if has_kids:
                    for _ in range(int(rng.integers(1, 4))):
                        rows.append(dict(state=state, county=county, tract=tract, hh=hh_id, gq=False,
                                         age=int(rng.integers(0, 18)), sex=int(rng.integers(1, 3)), schl=5,
                                         veh=veh, income=income))
            for _ in range(int(rng.integers(0, 25)) if t else 180):          # first tract of each county has a dormitory
                rows.append(dict(state=state, county=county, tract=tract, hh=0, gq=True, age=int(rng.integers(18, 23)),
                                 sex=int(rng.integers(1, 3)), schl=19, veh=-1, income=-60000.0))
    return pd.DataFrame(rows)


def _tract_values(world):
    """Published-style counts for every tract: {geoid: {code: value}}, plus names."""
    labels = _labels()
    code = {g: {lab: f"{g}_{i + 1:03d}E" for i, lab in enumerate(labs)} for g, labs in labels.items()}
    out, names = {}, {}
    for (s, c, t), d in world.groupby(["state", "county", "tract"]):
        v = {}
        p16 = d[d.age >= 16]
        v[code["B01003"]["Estimate!!Total"]] = len(d)
        v[code["B26001"]["Estimate!!Total:"]] = int(d.gq.sum())
        v[code["B23001"]["Estimate!!Total:"]] = len(p16)
        v[code["B23001"]["Estimate!!Total:!!Male:"]] = int((p16.sex == 1).sum())
        v[code["B23001"]["Estimate!!Total:!!Female:"]] = int((p16.sex == 2).sum())
        p18 = d[d.age >= 18]
        v[code["B15001"]["Estimate!!Total:"]] = len(p18)
        bins = [(18, 24), (25, 34), (35, 44), (45, 64), (65, 200)]
        for sex, name in ((1, "Male"), (2, "Female")):
            ps = p18[p18.sex == sex]
            v[code["B15001"][f"Estimate!!Total:!!{name}:"]] = len(ps)
            for (lo, hi), age in zip(bins, AGES_15001):
                pa = ps[ps.age.between(lo, hi)]
                v[code["B15001"][f"Estimate!!Total:!!{name}:!!{age}:"]] = len(pa)
                for a in ATTAIN:
                    n = int((pa.schl == 21).sum()) if a == "Bachelor's degree" else (len(pa) - int((pa.schl == 21).sum()) if a == "Some college, no degree" else 0)
                    v[code["B15001"][f"Estimate!!Total:!!{name}:!!{age}:!!{a}"]] = n
        hh = d[~d.gq].groupby("hh").agg(kid=("age", lambda a: (a < 18).any()), veh=("veh", "first"), income=("income", "first"))
        v[code["B11005"]["Estimate!!Total:"]] = len(hh)
        v[code["B11005"]["Estimate!!Total:!!Households with one or more people under 18 years:"]] = int(hh.kid.sum())
        v[code["B19001"]["Estimate!!Total:"]] = len(hh)
        for lab, lo, hi in zip(INCOME, INCOME_FLOOR, INCOME_FLOOR[1:] + [10 ** 9]):
            v[code["B19001"][f"Estimate!!Total:!!{lab}"]] = int(((hh.income >= lo) & (hh.income < hi)).sum())
        v[code["B08201"]["Estimate!!Total:"]] = len(hh)
        v[code["B08201"]["Estimate!!Total:!!No vehicle available"]] = int((hh.veh == 0).sum())
        out[s + c + t] = v
        names[s + c + t] = f"Census Tract {int(t) / 100:g}, County {c}, State {s}"
    return out, names


class FakeAPI:
    """Callable used as `Client(opener=...)`. Counts calls; can refuse state-wide tract queries."""

    def __init__(self, world, statewide_ok=True, drop_label=None, adjinc="1.010145"):
        self.world, self.statewide_ok, self.calls, self.urls = world, statewide_ok, 0, []
        self.adjinc = adjinc                                     # the live API sends the factor with a decimal point
        self.labels = _labels()
        if drop_label:
            g, lab = drop_label
            self.labels[g] = [x for x in self.labels[g] if x != lab]
        self.values, self.names = _tract_values(world)

    def __call__(self, url):
        self.calls += 1
        self.urls.append(url)
        parsed = urllib.parse.urlparse(url)
        q = urllib.parse.parse_qs(parsed.query)
        path = parsed.path
        if "/groups/" in path:
            g = path.split("/")[-1].replace(".json", "")
            variables = {}
            for i, lab in enumerate(self.labels[g]):
                variables[f"{g}_{i + 1:03d}E"] = {"label": lab, "concept": g}
                variables[f"{g}_{i + 1:03d}M"] = {"label": lab.replace("Estimate", "Margin of Error"), "concept": g}
            return json.dumps({"variables": variables}).encode()
        if path.endswith("/acs/acs1/pums"):
            state = q["for"][0].split(":")[1]
            d = self.world[self.world.state == state]
            head = q["get"][0].split(",") + ["state"]
            rec = {"SERIALNO": ("2019HU" + d.hh.astype(str).str.zfill(7)).where(~d.gq, "2019GQ" + pd.Series(range(len(d)), index=d.index).astype(str).str.zfill(7)),
                   "PWGTP": 20, "WGTP": np.where(d.gq, 0, 20), "AGEP": d.age, "SEX": d.sex, "SCHL": d.schl, "VEH": d.veh,
                   "HINCP": (d.income / 1.010145).round().astype(int), "ADJINC": self.adjinc, "state": state}
            df = pd.DataFrame(rec)[head].astype(str)
            return json.dumps([head] + df.values.tolist()).encode()
        if path.endswith("/acs/acs5"):
            get = q["get"][0].split(",")
            geo = q["in"]
            state = [x for x in " ".join(geo).split() if x.startswith("state:")][0].split(":")[1]
            county = [x for x in " ".join(geo).split() if x.startswith("county:")][0].split(":")[1]
            if county == "*" and not self.statewide_ok:
                raise urllib.error.HTTPError(url, 400, "unsupported geography", None, None)
            rows = []
            for geoid, v in sorted(self.values.items()):
                if geoid[:2] == state and (county == "*" or geoid[2:5] == county):
                    rows.append([self.names[geoid] if c == "NAME" else str(v[c]) for c in get] + [geoid[:2], geoid[2:5], geoid[5:]])
            return json.dumps([get + ["state", "county", "tract"]] + rows).encode()
        raise urllib.error.HTTPError(url, 404, "not found", None, None)
