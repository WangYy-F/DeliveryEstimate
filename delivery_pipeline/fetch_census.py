#!/usr/bin/env python3
"""Download the census inputs once, into a small folder the pipeline can use offline.

    export CENSUS_API_KEY=...        (free: https://api.census.gov/data/key_signup.html)
    python fetch_census.py --data <folder holding Data/> --out census_bundle

A run makes about 250 requests. The API may refuse data requests that carry no key.
The key is read from the environment; it is not written to any file.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd  # noqa: E402

from dp import census, geo, metros  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="folder holding Data/cbsa_ct_cross.csv and Data/NHTS_person.csv")
    p.add_argument("--out", default="census_bundle")
    p.add_argument("--years", nargs="*", type=int, default=[2019, 2021])
    p.add_argument("--metros", nargs="*", help="metro codes (default: every metro identified in the travel survey)")
    p.add_argument("--cache", default=None, help="folder for raw downloads, so an interrupted run can resume")
    args = p.parse_args()
    crosswalk = metros.load_crosswalk(args.data)
    if args.metros:
        codes = args.metros
    else:
        ids = pd.read_csv(f"{args.data}/Data/NHTS_person.csv", usecols=["HH_CBSA"])["HH_CBSA"].astype(str).unique()
        codes = list(metros.survey_areas(crosswalk, sorted(ids))["cbsa"])
    client = census.Client(key=os.environ.get("CENSUS_API_KEY"), cache_dir=args.cache or f"{args.out}_cache")
    census.fetch_bundle(client, crosswalk, codes, args.years, args.out)
    geo.fetch_relationships(args.out, states=("53",))        # tract-to-PUMA files for the diary-by-PUMA check


if __name__ == "__main__":
    main()
