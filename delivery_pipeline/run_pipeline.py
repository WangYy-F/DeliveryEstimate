#!/usr/bin/env python3
"""Entry point: python run_pipeline.py --help"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dp.run import main  # noqa: E402

if __name__ == "__main__":
    main()
