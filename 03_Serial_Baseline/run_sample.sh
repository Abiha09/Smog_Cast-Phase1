#!/usr/bin/env bash
# Build + self-test + run the 64x64 reference case + compare with the shipped reference output
set -e
bash build.sh
./serial --selftest
./serial --data data/SmogCast_Dataset --out my_output
python3 verify/compare_outputs.py sample_output my_output 1e-9 1e-9
