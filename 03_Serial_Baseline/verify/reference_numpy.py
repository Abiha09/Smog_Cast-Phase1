#!/usr/bin/env python3
"""
Independent NumPy re-implementation of the SmogCast model (Phase 1 cross-check).

It follows the SAME model definition as serial.cpp (see 01_Problem_Analysis.pdf,
assumptions A1-A9) but is written separately and vectorised, so agreement between the
two programs is evidence that serial.cpp implements the stated model correctly.

Usage:  python reference_numpy.py DATA_DIR OUT_DIR
"""
import sys, os, json, math
import numpy as np

K, LAM, SAFETY = 50.0, 2.0e-5, 0.9
UMAX, VMAX = 3.4, 1.8
DOMAIN_M = 120000.0
THR1, THR2 = 150.0, 250.0
INFLOW_BG, BURN_AMP, BURN_PEAK = 60.0, 120.0, 20.0


def load(data_dir):
    meta = json.load(open(os.path.join(data_dir, "metadata.json")))
    R, C, H = meta["rows"], meta["columns"], meta["simulation_hours"]
    ic = np.loadtxt(os.path.join(data_dir, "initial_conditions.csv"), delimiter=",", skiprows=1)
    c0 = np.zeros((R, C)); c0[ic[:, 0].astype(int), ic[:, 1].astype(int)] = ic[:, 2]
    fc = np.loadtxt(os.path.join(data_dir, "hourly_forcing.csv"), delimiter=",", skiprows=1)
    h, r, c = fc[:, 0].astype(int), fc[:, 1].astype(int), fc[:, 2].astype(int)
    E = np.zeros((H, R, C)); U = np.zeros((H, R, C)); V = np.zeros((H, R, C))
    E[h, r, c], U[h, r, c], V[h, r, c] = fc[:, 3], fc[:, 4], fc[:, 5]
    return R, C, H, c0, E, U, V


def main(data_dir, out_dir):
    R, C, H, c0, E, U, V = load(data_dir)
    dx = DOMAIN_M / max(R, C)
    bound = SAFETY / ((UMAX + VMAX) / dx + 4 * K / dx ** 2)
    sph = math.ceil(3600.0 / bound * (1 - 1e-12))
    dt = 3600.0 / sph
    ii, jj = np.mgrid[0:R, 0:C]
    dist = (ii * 3 // R) * 3 + (jj * 3 // C)
    sg = 0.2 * min(R, C)
    pop = 100 + 900 * np.exp(-((ii - 0.5 * (R - 1)) ** 2 + (jj - 0.5 * (C - 1)) ** 2) / (2 * sg * sg))
    c = c0.copy()
    rows = []
    for hr in range(H):
        u, v, e = U[hr], V[hr], E[hr]
        burn = INFLOW_BG + BURN_AMP * 0.5 * (1 + math.cos(2 * math.pi * (hr + 0.5 - BURN_PEAK) / 24))
        for _ in range(sph):
            P = np.zeros((R + 2, C + 2)); P[1:-1, 1:-1] = c
            P[1:-1, 0] = np.where(u[:, 0] > 0, burn, c[:, 0])          # west face (burning band)
            P[1:-1, -1] = np.where(u[:, -1] < 0, INFLOW_BG, c[:, -1])  # east
            P[0, 1:-1] = np.where(v[0, :] > 0, INFLOW_BG, c[0, :])     # south
            P[-1, 1:-1] = np.where(v[-1, :] < 0, INFLOW_BG, c[-1, :])  # north
            cw, ce, cs, cn = P[1:-1, :-2], P[1:-1, 2:], P[:-2, 1:-1], P[2:, 1:-1]
            adv = (np.where(u >= 0, u * (c - cw), u * (ce - c)) + np.where(v >= 0, v * (c - cs), v * (cn - c))) / dx
            dif = K / dx ** 2 * (ce + cw + cn + cs - 4 * c)
            c = c + dt * (dif - adv - LAM * c + e / 3600.0)
        dm = [c[dist == d].mean() for d in range(9)]
        dx_ = [c[dist == d].max() for d in range(9)]
        rows.append(((c * pop).sum() / pop.sum(), c.mean(), c.max(), int((c > THR1).sum()), int((c > THR2).sum()), dm, dx_))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "hourly_summary.csv"), "w") as f:
        f.write("hour,pop_weighted_exposure,mean_pm25,max_pm25,cells_gt_150,cells_gt_250\n")
        for k, r_ in enumerate(rows):
            f.write(f"{k+1},{r_[0]:.9g},{r_[1]:.9g},{r_[2]:.9g},{r_[3]},{r_[4]}\n")
    with open(os.path.join(out_dir, "hourly_district_stats.csv"), "w") as f:
        f.write("hour,district,mean_pm25,max_pm25\n")
        for k, r_ in enumerate(rows):
            for d in range(9):
                f.write(f"{k+1},{d},{r_[5][d]:.9g},{r_[6][d]:.9g}\n")
    with open(os.path.join(out_dir, "final_field.csv"), "w") as f:
        f.write("row,col,pm25_ug_m3\n")
        for i in range(R):
            for j in range(C):
                f.write(f"{i},{j},{c[i, j]:.12g}\n")
    print(f"numpy reference done: {R}x{C}, dt={dt:.4f}s, {sph} steps/h")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
