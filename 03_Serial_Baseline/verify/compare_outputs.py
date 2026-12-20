#!/usr/bin/env python3
"""
Compare two result folders (e.g. serial reference vs. a parallel version, or serial vs NumPy).
Checks final_field.csv, hourly_summary.csv and hourly_district_stats.csv.

Usage: python compare_outputs.py REF_DIR TEST_DIR [rtol=1e-9] [atol=1e-9]
Exit code 0 = PASS.  Threshold counts are compared exactly and any difference is REPORTED
(never hidden): a cell that flips across 150 / 250 ug/m3 shows up as a count mismatch.
"""
import sys, os
import numpy as np


def col(path, name):
    with open(path) as f:
        head = f.readline().strip().split(",")
    k = head.index(name) if name in head else None
    return np.loadtxt(path, delimiter=",", skiprows=1)[:, k] if k is not None else None


def main():
    ref, tst = sys.argv[1], sys.argv[2]
    rtol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-9
    atol = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-9
    ok = True
    a, b = col(f"{ref}/final_field.csv", "pm25_ug_m3"), col(f"{tst}/final_field.csv", "pm25_ug_m3")
    err = np.abs(a - b); rel = err / np.maximum(np.abs(a), 1e-300)
    good = bool(np.all(err <= atol + rtol * np.abs(a)))
    print(f"final field   : max abs err {err.max():.3e}, max rel err {rel.max():.3e}  -> {'PASS' if good else 'FAIL'}")
    ok &= good
    for fn, cols in (("hourly_summary.csv", ["pop_weighted_exposure", "mean_pm25", "max_pm25"]),
                     ("hourly_district_stats.csv", ["mean_pm25", "max_pm25"])):
        for cname in cols:
            x, y = col(f"{ref}/{fn}", cname), col(f"{tst}/{fn}", cname)
            good = bool(np.all(np.abs(x - y) <= atol + rtol * np.abs(x)))
            print(f"{fn:27s} {cname:22s} max abs err {np.abs(x - y).max():.3e} -> {'PASS' if good else 'FAIL'}")
            ok &= good
    for cname in ("cells_gt_150", "cells_gt_250"):
        x, y = col(f"{ref}/hourly_summary.csv", cname), col(f"{tst}/hourly_summary.csv", cname)
        diff = int((x != y).sum())
        print(f"threshold count {cname}: {diff} hour(s) differ" + ("" if diff == 0 else "  <-- borderline cells flipped; explain in the correctness report"))
        ok &= diff == 0
    print("OVERALL:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
