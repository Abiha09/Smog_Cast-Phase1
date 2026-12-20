import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_fig")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"], "font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
GREY = ["#d9d9d9", "#a6a6a6", "#737373", "#404040"]
COL = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3"]


def save(name):
    p = os.path.join(FIG, name); plt.savefig(p, dpi=200, bbox_inches="tight"); plt.close(); return p


def fig_stencil():
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0))
    for a in ax:
        a.set_xlim(-0.5, 4.5); a.set_ylim(-0.5, 4.5); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for i in range(5):
            for j in range(5):
                a.add_patch(Rectangle((j - 0.5, 4 - i - 0.5), 1, 1, fill=False, lw=0.6, ec="#888"))
    a = ax[0]
    cells = [(2, 2), (1, 2), (3, 2), (2, 1), (2, 3)]
    for k, (i, j) in enumerate(cells):
        a.add_patch(Rectangle((j - 0.5, 4 - i - 0.5), 1, 1, fc="#bcd4f0" if k else "#f4b183", ec="k", lw=1.2))
    for (i, j), t in zip(cells, ["C(i,j)", "C(i-1,j)", "C(i+1,j)", "C(i,j-1)", "C(i,j+1)"]):
        a.text(j, 4 - i, t, ha="center", va="center", fontsize=6.5)
    a.set_title("(a) 5-point stencil: reads 5 OLD values\nfrom current_grid, writes 1 value to next_grid", fontsize=8.5)
    a = ax[1]
    for i in range(5):
        for j in range(5):
            done = (i < 2) or (i == 2 and j < 2)
            if done:
                a.add_patch(Rectangle((j - 0.5, 4 - i - 0.5), 1, 1, fc="#f2c4c4", ec="#888", lw=0.6))
    a.add_patch(Rectangle((1.5, 1.5), 1, 1, fc="#f4b183", ec="k", lw=1.5))
    a.text(2, 2, "(i,j)", ha="center", va="center", fontsize=7)
    a.text(2, 3, "already\nnew", ha="center", va="center", fontsize=6.5, color="#a00")
    a.text(1, 2, "new", ha="center", va="center", fontsize=6.5, color="#a00")
    a.text(3, 2, "old", ha="center", va="center", fontsize=6.5); a.text(2, 1, "old", ha="center", va="center", fontsize=6.5)
    a.set_title("(b) In-place update (WRONG): row-major sweep has\nalready overwritten the up/left neighbours", fontsize=8.5)
    plt.tight_layout(); return save("fig_stencil.png")


def fig_partition():
    fig, ax = plt.subplots(1, 4, figsize=(7.6, 2.7))
    N = 8
    def base(a, title):
        a.set_xlim(0, N); a.set_ylim(0, N); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([]); a.grid(False); a.set_title(title, fontsize=7.5)
        a.add_patch(Rectangle((0, 0), N, N, fill=False, lw=1.2))
    cols = ["#bcd4f0", "#f4b183", "#c5e0b4", "#ffe699"]
    a = ax[0]; base(a, "(a) OpenMP\nrow chunks, shared grid")
    for t in range(4):
        a.add_patch(Rectangle((0, N - 2 * (t + 1)), N, 2, fc=cols[t], ec="k", lw=0.8)); a.text(N / 2, N - 2 * t - 1, f"thread {t}", ha="center", va="center", fontsize=7)
    a = ax[1]; base(a, "(b) MPI strips + halo rows\n(chosen for Phase 2)")
    for t in range(4):
        a.add_patch(Rectangle((0, N - 2 * (t + 1)), N, 2, fc=cols[t], ec="k", lw=0.8)); a.text(N / 2, N - 2 * t - 1, f"rank {t}", ha="center", va="center", fontsize=7)
    for t in range(1, 4):
        y = N - 2 * t
        a.add_patch(Rectangle((0, y - 0.28), N, 0.28, fc="#999", ec="none", alpha=0.8)); a.add_patch(Rectangle((0, y), N, 0.28, fc="#999", ec="none", alpha=0.8))
        a.annotate("", xy=(N + 0.1, y), xytext=(N + 0.1, y), arrowprops=dict(arrowstyle="<->"))
    a.text(N / 2, -0.9, "grey = ghost (halo) rows,\n1 row exchanged each way", ha="center", fontsize=6.5)
    a = ax[2]; base(a, "(c) MPI 2-D blocks\n(considered, rejected for P=4)")
    for r in range(2):
        for c in range(2):
            a.add_patch(Rectangle((c * 4, N - 4 * (r + 1)), 4, 4, fc=cols[2 * r + c], ec="k", lw=0.8)); a.text(c * 4 + 2, N - 4 * r - 2, f"rank {2*r+c}", ha="center", va="center", fontsize=7)
    a.text(N / 2, -0.9, "4 neighbours, strided\ncolumn halos need packing", ha="center", fontsize=6.5)
    a = ax[3]; base(a, "(d) CUDA: one thread per cell,\n32x8-thread tiles per block")
    for r in range(4):
        for c in range(4):
            a.add_patch(Rectangle((c * 2, N - 2 * (r + 1)), 2, 2, fc="#eee", ec="#555", lw=0.6))
    a.add_patch(Rectangle((2, N - 4), 2, 2, fc="#f4b183", ec="k", lw=1.4)); a.add_patch(Rectangle((1.75, N - 4.25), 2.5, 2.5, fill=False, ec="#c00", lw=1.0, ls="--"))
    a.text(N / 2, -0.9, "dashed = tile + 1-cell halo\nloaded to shared memory", ha="center", fontsize=6.5)
    plt.tight_layout(); return save("fig_partition.png")


def fig_hybrid():
    fig, ax = plt.subplots(figsize=(7.2, 2.4)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 3.2)
    for g in range(3):
        x0 = 0.3 + g * 3.2
        ax.add_patch(Rectangle((x0, 0.5), 3.0, 2.0, fill=False, ec="k", lw=1.2, ls="--"))
        ax.text(x0 + 1.5, 2.65, f"group {g}: members {4*g}-{4*g+3}" if g < 2 else "group 2: ...", ha="center", fontsize=8)
        for r in range(2):
            ax.add_patch(Rectangle((x0 + 0.2 + r * 1.4, 0.8), 1.3, 1.4, fc=["#bcd4f0", "#f4b183"][r], ec="k"))
            ax.text(x0 + 0.85 + r * 1.4, 1.5, f"rank {2*g+r}\nrows block {r}", ha="center", va="center", fontsize=7.5)
        ax.annotate("", xy=(x0 + 1.55, 1.5), xytext=(x0 + 1.55, 1.5))
    ax.text(5, 0.1, "inside a group: domain decomposition + halo exchange      between groups: no communication until the final MPI_Reduce of exceedance counts", ha="center", fontsize=7.5)
    return save("fig_hybrid.png")


def fig_work(c):
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.8))
    Ns = np.array([n for _, _, n in M.ccp_tiers()]); U = np.array([M.plan(n, umax=3, vmax=3)["updates"] for n in Ns])
    ax[0].loglog(Ns, U, "o-", color=COL[0], label="work per member (updates)")
    ax[0].loglog(Ns, U[0] * (Ns / Ns[0]) ** 2, "--", color="#777", label="cells only  (N²)")
    ax[0].loglog(Ns, U[0] * (Ns / Ns[0]) ** 3, ":", color="#333", label="cells x steps  (N³)")
    for (nm, _, n), u in zip(M.ccp_tiers(), U):
        ax[0].annotate(nm, (n, u), textcoords="offset points", xytext=(4, -10), fontsize=8)
    ax[0].set_xlabel("grid points per side N"); ax[0].set_ylabel("cell updates per member (48 h)"); ax[0].legend(fontsize=7); ax[0].set_title("Work grows like N³, not N²", fontsize=9)
    mem = [1, 4, 8, 16, 32]
    for (nm, _, n), col in zip(M.ccp_tiers(), COL):
        t = [M.plan(n, umax=3, vmax=3)["updates"] * k * c.t_update(n)[0] * 1e-9 / 3600 for k in mem]
        ax[1].loglog(mem, t, "o-", color=col, label=nm)
    ax[1].axhline(1.0, color="k", ls="--", lw=1); ax[1].text(1.05, 1.15, "60-minute window", fontsize=7.5)
    ax[1].set_xlabel("ensemble members"); ax[1].set_ylabel("estimated SERIAL time (hours)"); ax[1].legend(fontsize=7, ncol=2); ax[1].set_title("Serial time estimate (model, section 7 of doc 04)", fontsize=9)
    plt.tight_layout(); return save("fig_work.png")


def fig_breakdown(c):
    rows = [r for r in c.rows if r["members"] == "1"]
    labs = [r["config"][:15].strip() for r in rows]
    st = np.array([float(r["stencil_mean_s"]) for r in rows]); gh = np.array([float(r["ghost_mean_s"]) for r in rows]); rd = np.array([float(r["reduce_mean_s"]) for r in rows])
    inp = np.array([float(r["input_mean_s"]) for r in rows]); tot = st + gh + rd + inp
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    y = np.arange(len(rows)); left = np.zeros(len(rows))
    for vals, nm, col in ((st, "stencil update", COL[0]), (gh, "ghost/boundary fill", COL[1]), (rd, "hourly reductions", COL[2]), (inp, "file input (CSV parse / generator)", COL[3])):
        ax.barh(y, vals / tot * 100, left=left, label=nm, color=col); left += vals / tot * 100
    ax.set_yticks(y); ax.set_yticklabels(labs); ax.invert_yaxis(); ax.set_xlabel("share of (input + compute) time, %"); ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    return save("fig_breakdown.png")


def fig_model(c):
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9))
    pr = c.probes
    ax[0].semilogx([p[0] for p in pr], [p[1] for p in pr], "o-", color=COL[2])
    ax[0].set_xlabel("working set (MB)"); ax[0].set_ylabel("triad bandwidth (GB/s)"); ax[0].set_title("Measured memory hierarchy", fontsize=9)
    T = [t for t in M.measured_tiers(c)]
    lab = [f"{t[1]}²\n{'x'+str(t[2]) if t[2]>1 else ''}" for t in T]
    x = np.arange(len(T)); w = 0.38
    ax[1].bar(x - w / 2, [t[3] for t in T], w, label="measured (mean)", color=COL[0]); ax[1].bar(x + w / 2, [t[5] for t in T], w, label="model", color=COL[1])
    ax[1].set_yscale("log"); ax[1].set_xticks(x); ax[1].set_xticklabels(lab, fontsize=7); ax[1].set_ylabel("compute time (s)"); ax[1].legend(fontsize=7); ax[1].set_title("Model vs measurement", fontsize=9)
    plt.tight_layout(); return save("fig_model.png")


def fig_amdahl(fs):
    p = np.arange(1, 65)
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    for (nm, f), col in zip(fs, COL):
        ax.plot(p, [M.amdahl(f, k) for k in p], label=f"{nm}  (serial {f*100:.1f}% -> max {1/f:.1f}x)", color=col)
    ax.plot(p, p, "--", color="#999", label="ideal"); ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
    ax.set_xlabel("processors p"); ax.set_ylabel("speedup bound"); ax.legend(fontsize=7); ax.set_title("Amdahl bounds from the measured serial fractions", fontsize=9)
    return save("fig_amdahl.png")


def fig_mpi(c):
    fig, ax = plt.subplots(figsize=(5.6, 2.9)); Ns = np.array([32, 64, 128, 256, 512, 1024, 2048])
    for P_, col in zip((2, 4, 8, 16), COL):
        ax.semilogx(Ns, [M.halo_model(int(n), P_, c.t_c)["eff"] * 100 for n in Ns], "o-", color=col, label=f"P = {P_}")
    ax.axhline(80, color="k", ls=":", lw=1); ax.set_xlabel("grid size N (N x N)"); ax.set_ylabel("predicted MPI efficiency, %"); ax.set_ylim(0, 105); ax.legend(fontsize=7)
    ax.set_title("1-D strip decomposition, alpha-beta model", fontsize=9)
    return save("fig_mpi.png")
