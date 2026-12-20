"""Numbers used by the Phase 1 documents.  Everything is computed from results/*.csv|txt so that
re-running the benchmark on another machine and rebuilding the PDFs updates every figure and table."""
import csv, math, os, re, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SB = os.path.join(ROOT, "03_Serial_Baseline")
RES = os.path.join(SB, "results")

K = 50.0
FLOPS_PER_UPDATE = 20          # counted from the stencil expression in serial.cpp (adds, muls, 1 div)
BYTES_PER_UPDATE = 40          # 4 reads (C, u, v, e) + 1 write, 8 bytes each, no write-allocate
ARRAYS_IN_WS = 5               # C(cur), C(next), u, v, e  (one hour slice)


def plan(N, domain_km=120.0, umax=3.4, vmax=1.8, safety=0.9, dx=None):
    dx = dx or domain_km * 1000.0 / N
    bound = safety / ((umax + vmax) / dx + 4 * K / dx ** 2)
    sph = math.ceil(3600.0 / bound * (1 - 1e-12))
    return dict(N=N, dx=dx, dt=3600.0 / sph, sph=sph, steps=48 * sph, updates=float(N) * N * 48 * sph, field_mb=N * N * 8 / 1e6)


def ccp_tiers():
    return [("S", 1000, 120), ("M", 250, 480), ("L", 100, 1200), ("XL", 50, 2400)]


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def summary():
    return read_csv(os.path.join(RES, "benchmark_summary.csv"))


def pick(rows, prefix):
    for r in rows:
        if r["config"].startswith(prefix):
            return r
    return None


def membw():
    out = []
    for l in open(os.path.join(RES, "membw.txt")):
        m = re.search(r"working_set_MB=([\d.]+) GBps=([\d.]+)", l)
        if m:
            out.append((float(m.group(1)), float(m.group(2))))
    return out


def bw_for(ws_mb, probes):
    for mb, g in probes:                   # smallest probe at least as large as the working set (conservative)
        if mb >= ws_mb:
            return g, mb
    return probes[-1][1], probes[-1][0]


def hardware():
    return [l.rstrip("\n") for l in open(os.path.join(RES, "hardware.txt"))]


def hw_field(prefix, default="n/a"):
    for l in hardware():
        if l.lower().startswith(prefix.lower()):
            return l.split(":", 1)[1].strip()
    return default


class Calib:
    """Compute-bound cost per update calibrated on the smallest (cache-resident) tier only."""
    def __init__(self):
        self.rows = summary()
        self.probes = membw()
        s = pick(self.rows, "S  64x64 CSV")
        self.t_c = float(s["ns_per_update"])                 # ns / update, tier S mean
        self.s = s

    def t_update(self, N):
        ws = ARRAYS_IN_WS * 8 * N * N / 1e6                  # MB
        bw, _ = bw_for(ws, self.probes)
        t_mem = BYTES_PER_UPDATE / bw                         # ns (bytes / (GB/s) = ns)
        return max(self.t_c, t_mem), t_mem, ws

    def predict_compute_s(self, N, members=1):
        p = plan(N)
        t, _, _ = self.t_update(N)
        return p["updates"] * members * t * 1e-9


def measured_tiers(c):
    """list of (label, N, members, measured_mean_s, measured_min_s, predicted_s)"""
    out = []
    for r in c.rows:
        N = int(r["grid"].split("x")[0]); mem = int(r["members"])
        out.append((r["config"].strip(), N, mem, float(r["compute_mean_s"]), float(r["compute_min_s"]), c.predict_compute_s(N, mem), r))
    return out


def amdahl(f_serial, p):
    return 1.0 / (f_serial + (1.0 - f_serial) / p) if p != float("inf") else 1.0 / f_serial


def halo_model(N, P, t_u_ns, alpha_us=2.0, beta_gbps=5.0):
    """1-D strip decomposition: two neighbour exchanges per step (up and down)."""
    comp = (N * N / P) * t_u_ns * 1e-3                       # microseconds per step per rank
    msg = 8.0 * N                                            # bytes per halo row
    comm = 2 * (alpha_us + msg / (beta_gbps * 1e3))          # us (bytes / (GB/s) -> ns => /1e3 us)
    eff = comp / (comp + comm)
    return dict(comp=comp, comm=comm, eff=eff, speedup=eff * P, bytes=2 * msg)
