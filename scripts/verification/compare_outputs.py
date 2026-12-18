"""Compare the CSV outputs of two run_sample_scripts.py output directories.

Files are matched by their path relative to each directory, with timestamps
replaced by a wildcard. Computation times and paths are not compared; other
numeric columns must agree to 1e-12 and other columns exactly. The report
lists unmatched files, removed and added columns, columns whose values
differ, and files present only in the second directory.

Usage:  python scripts/verification/compare_outputs.py <before> <after>
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

IGNORED = {"elapsed_sec", "config_path", "csv_path"}


def ignored(column):
    return "time" in column or column in IGNORED


def key(path, root):
    return re.sub(r"\d{8}_\d{6}", "*", str(path.relative_to(root)))


def same(x, y):
    if x.dtype.kind in "fi" and y.dtype.kind in "fi":
        return np.allclose(x, y, equal_nan=True, rtol=0, atol=1e-12)
    return x.equals(y)


def main():
    before, after = map(Path, sys.argv[1:3])
    compared = 0
    unmatched, differing, added, removed = [], set(), set(), set()
    for path in sorted(before.rglob("*.csv")):
        matches = sorted(after.glob(key(path, before)))
        if len(matches) != 1:
            unmatched.append(key(path, before))
            continue
        a, b = pd.read_csv(path), pd.read_csv(matches[0])
        compared += 1
        if len(a) != len(b):
            differing.add(f"{path.name}: number of rows")
            continue
        added |= set(b.columns) - set(a.columns)
        removed |= set(a.columns) - set(b.columns)
        for column in a.columns:
            if not ignored(column) and column in b.columns and not same(a[column], b[column]):
                differing.add(column)
    only_after = sorted({
        key(p, after).split("/")[-1] for p in after.rglob("*.csv")
        if not list(before.glob(key(p, after)))
    })
    print("compared files:", compared)
    print("unmatched files:", unmatched)
    print("removed columns:", sorted(removed))
    print("added columns:", sorted(added))
    print("columns with different values:", sorted(differing))
    print("files only in the second directory:", only_after)


if __name__ == "__main__":
    main()
