#!/usr/bin/env python3
"""Write the manuscript's numbers, tables and figures from a finished run.

    python make_paper_outputs.py --run results --data /path/to/project --out paper/generated

`numbers.tex` defines one macro per number quoted in the text; the tables are `tab_*.tex`
and the figures `fig*.png`. The same step runs at the end of `run_pipeline.py` when
`--paper-outputs DIR` is given.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dp import paper  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="results folder of run_pipeline.py")
    p.add_argument("--data", required=True, help="project folder holding Data/ and Validation/")
    p.add_argument("--out", required=True, help="folder for numbers.tex, tab_*.tex and fig*.png")
    p.add_argument("--no-figures", action="store_true")
    args = p.parse_args()
    paper.build(args.run, args.data, args.out, with_figures=not args.no_figures)


if __name__ == "__main__":
    main()
