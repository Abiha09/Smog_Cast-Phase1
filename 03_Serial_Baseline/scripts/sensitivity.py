#!/usr/bin/env python3
"""
Sensitivity of the headline outputs to the assumptions A6/A7 (decay rate and boundary inflow).
Runs the serial program on the 64x64 instructor dataset and reads the hour-48 summary.
Usage: python scripts/sensitivity.py [--exe ./serial]      ->  results/sensitivity.csv
"""
import argparse, csv, os, subprocess, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--exe", default=os.path.join(ROOT, "serial.exe" if os.name == "nt" else "serial"))
a = ap.parse_args()
data = os.path.join(ROOT, "data", "SmogCast_Dataset")
cases = [("baseline (lambda=2e-5, bg=60, burn=120, face W)", []),
         ("lambda = 1e-5 (slower decay)", ["--lambda", "1e-5"]),
         ("lambda = 4e-5 (faster decay)", ["--lambda", "4e-5"]),
         ("inflow background 30", ["--inflow_bg", "30"]),
         ("inflow background 90", ["--inflow_bg", "90"]),
         ("no crop-burning pulse (burn_amp 0)", ["--burn_amp", "0"]),
         ("weaker pulse (burn_amp 60)", ["--burn_amp", "60"]),
         ("stronger pulse (burn_amp 180)", ["--burn_amp", "180"]),
         ("burning band on the east face (wind never enters there)", ["--burn_face", "E"])]
rows = []
for name, extra in cases:
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([a.exe, "--data", data, "--out", tmp, "--quiet", *extra], capture_output=True, check=True)
        last = list(csv.DictReader(open(os.path.join(tmp, "hourly_summary.csv"))))[-1]
        peak = max(float(r["max_pm25"]) for r in csv.DictReader(open(os.path.join(tmp, "hourly_summary.csv"))))
    rows.append({"case": name, "exposure_h48": f"{float(last['pop_weighted_exposure']):.2f}", "max_h48": f"{float(last['max_pm25']):.1f}",
                 "cells_gt_150_h48": last["cells_gt_150"], "cells_gt_250_h48": last["cells_gt_250"], "peak_max_any_hour": f"{peak:.1f}"})
    print(rows[-1])
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
with open(os.path.join(ROOT, "results", "sensitivity.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
