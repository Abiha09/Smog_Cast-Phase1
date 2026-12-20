#!/usr/bin/env python3
"""Generate the 256 x 256 'Medium' dataset (needed for tier M timings) with the instructor's
generator: it takes data/generate_smogcast_dataset.py, changes ONLY ROWS, COLS and OUTPUT_DIR
(as the dataset guide, section 8, says) and runs it.  Seed stays 42.  Takes ~15 s, ~125 MB."""
import os, re, subprocess, sys
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(root, "data", "generate_smogcast_dataset.py")).read()
src = re.sub(r"^ROWS = \d+", "ROWS = 256", src, flags=re.M)
src = re.sub(r"^COLS = \d+", "COLS = 256", src, flags=re.M)
src = src.replace('OUTPUT_DIR = "SmogCast_Dataset"', 'OUTPUT_DIR = "SmogCast_Dataset_256"')
tmp = os.path.join(root, "data", "_gen256_tmp.py"); open(tmp, "w").write(src)
subprocess.run([sys.executable, tmp], cwd=os.path.join(root, "data"), check=True)
os.remove(tmp)
