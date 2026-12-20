// =============================================================================
// SmogCast - Phase 1 serial baseline (CC425 PDC, Fall 2026)
//
// Solves   dC/dt + u dC/dx + v dC/dy = K * laplacian(C) - lambda*C + S
// with an explicit 5-point stencil, first-order upwind advection and a
// double-buffered (current/next) update.  This program is the REFERENCE that
// the OpenMP, MPI and CUDA versions of Phase 2 must match.
//
// Build :  g++ -O2 -std=c++17 -ffp-contract=off serial.cpp -o serial
// Run   :  ./serial --data data/SmogCast_Dataset --out sample_output
// Help  :  ./serial --help
//
// Only the C++17 standard library is used, so it also builds with MinGW g++.
// =============================================================================
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
static double secs(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

// ----------------------------------------------------------------------------
// Configuration (command line or --config file; see config.txt)
// ----------------------------------------------------------------------------
struct Config {
    std::string dataDir;            // folder with the instructor's CSV files
    std::string outDir = "output";  // where results are written
    int gen = 0;                    // >0 : use the built-in generator, N x N grid
    int hours = 48;                 // forecast length (hours)
    int members = 1;                // ensemble size (1 = single deterministic run)
    double pert = 0.10;             // ensemble perturbation amplitude (+-10 %)
    double domainKm = 120.0;        // side of the square region (km)
    double dxOverride = 0.0;        // metres; 0 = domainKm*1000/N
    double K = 50.0;                // diffusivity (m^2/s)            [given]
    double lambda = 2.0e-5;         // decay rate (1/s)               [ASSUMPTION A6]
    double umax = 3.4, vmax = 1.8;  // wind bounds used for the dt limit (data-set maxima)
    double safety = 0.9;            // stability factor               [given]
    double thr1 = 150.0, thr2 = 250.0;  // advisory thresholds (ug/m3) [given]
    double inflowBg = 60.0;         // background inflow concentration [ASSUMPTION A7]
    double burnAmp = 120.0;         // crop-burning pulse amplitude    [ASSUMPTION A7]
    double burnPeakHour = 20.0;     // hour of day of the burning peak [ASSUMPTION A7]
    char burnFace = 'W';            // face that carries the burning band
    uint64_t seed = 42;             // seed of the built-in generator / ensemble
    bool selftest = false, planTable = false, noOutput = false, quiet = false;
};

static void setOpt(Config& c, const std::string& k, const std::string& v) {
    auto d = [&] { return std::atof(v.c_str()); };
    auto i = [&] { return std::atoi(v.c_str()); };
    if (k == "data") c.dataDir = v;
    else if (k == "out") c.outDir = v;
    else if (k == "gen") c.gen = i();
    else if (k == "hours") c.hours = i();
    else if (k == "members") c.members = i();
    else if (k == "pert") c.pert = d();
    else if (k == "domain_km") c.domainKm = d();
    else if (k == "dx") c.dxOverride = d();
    else if (k == "K") c.K = d();
    else if (k == "lambda") c.lambda = d();
    else if (k == "umax") c.umax = d();
    else if (k == "vmax") c.vmax = d();
    else if (k == "safety") c.safety = d();
    else if (k == "thr1") c.thr1 = d();
    else if (k == "thr2") c.thr2 = d();
    else if (k == "inflow_bg") c.inflowBg = d();
    else if (k == "burn_amp") c.burnAmp = d();
    else if (k == "burn_peak_hour") c.burnPeakHour = d();
    else if (k == "burn_face") c.burnFace = v.empty() ? 'W' : v[0];
    else if (k == "seed") c.seed = (uint64_t)std::atoll(v.c_str());
    else if (k == "selftest") c.selftest = true;
    else if (k == "plan_table") c.planTable = true;
    else if (k == "no_output") c.noOutput = true;
    else if (k == "quiet") c.quiet = true;
    else if (k == "config") {
        std::ifstream f(v);
        if (!f) { std::fprintf(stderr, "cannot open config file %s\n", v.c_str()); std::exit(2); }
        std::string line;
        while (std::getline(f, line)) {
            size_t h = line.find('#'); if (h != std::string::npos) line.resize(h);
            size_t eq = line.find('='); if (eq == std::string::npos) continue;
            auto trim = [](std::string s) {
                size_t a = s.find_first_not_of(" \t\r"), b = s.find_last_not_of(" \t\r");
                return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
            };
            setOpt(c, trim(line.substr(0, eq)), trim(line.substr(eq + 1)));
        }
    } else { std::fprintf(stderr, "unknown option '%s' (try --help)\n", k.c_str()); std::exit(2); }
}

static void usage() {
    std::puts(
        "SmogCast serial baseline\n"
        "  --data DIR        folder with initial_conditions.csv, hourly_forcing.csv, metadata.json\n"
        "  --gen N           use the built-in N x N generator instead of CSV files (scaling runs)\n"
        "  --out DIR         output folder (default: output)\n"
        "  --members M       ensemble size (default 1)\n"
        "  --config FILE     read key = value options from FILE\n"
        "  --selftest        run the built-in correctness tests and exit\n"
        "  --plan_table      print the work table (dt, steps, updates) for 1 km/250 m/100 m/50 m\n"
        "  --no_output       skip result files (timing runs)\n"
        "  --quiet           print only machine-readable result lines\n"
        "  other keys: hours domain_km dx K lambda umax vmax safety thr1 thr2 inflow_bg\n"
        "              burn_amp burn_peak_hour burn_face seed pert");
}

// ----------------------------------------------------------------------------
// Small deterministic RNG (used only by --gen and by the ensemble)
// ----------------------------------------------------------------------------
static uint64_t splitmix(uint64_t& s) {
    s += 0x9E3779B97F4A7C15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double urand(uint64_t& s, double a, double b) {
    return a + (b - a) * ((splitmix(s) >> 11) * (1.0 / 9007199254740992.0));
}
static double gaussian(double x, double y, double cx, double cy, double sp) {
    double d = (x - cx) * (x - cx) + (y - cy) * (y - cy);
    return std::exp(-d / (2 * sp * sp));
}

// ----------------------------------------------------------------------------
// Data set: instructor's CSV files, or the built-in generator (same formulas
// as generate_smogcast_dataset.py, different random stream)
// ----------------------------------------------------------------------------
struct Dataset {
    int R = 0, C = 0, H = 0;
    std::vector<double> c0;        // initial PM2.5, R*C
    std::vector<double> e, u, v;   // H*R*C each (CSV mode only)
    bool generated = false;
    uint64_t seed = 42;
};

static bool readFile(const std::string& path, std::vector<char>& buf) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END); long n = std::ftell(f); std::fseek(f, 0, SEEK_SET);
    buf.resize((size_t)n + 1);
    size_t got = std::fread(buf.data(), 1, (size_t)n, f);
    std::fclose(f);
    buf[got] = '\0';
    buf.resize(got + 1);
    return true;
}

static long jsonInt(const std::string& txt, const char* key) {
    size_t p = txt.find(std::string("\"") + key + "\"");
    if (p == std::string::npos) return -1;
    p = txt.find(':', p);
    return std::strtol(txt.c_str() + p + 1, nullptr, 10);
}

static bool loadCsv(const std::string& dir, Dataset& ds) {
    std::vector<char> mb;
    if (!readFile(dir + "/metadata.json", mb)) { std::fprintf(stderr, "missing %s/metadata.json\n", dir.c_str()); return false; }
    std::string meta(mb.data());
    ds.R = (int)jsonInt(meta, "rows"); ds.C = (int)jsonInt(meta, "columns"); ds.H = (int)jsonInt(meta, "simulation_hours");
    if (ds.R <= 0 || ds.C <= 0 || ds.H <= 0) { std::fprintf(stderr, "bad metadata.json\n"); return false; }
    const size_t RC = (size_t)ds.R * ds.C;

    std::vector<char> buf;
    if (!readFile(dir + "/initial_conditions.csv", buf)) { std::fprintf(stderr, "missing initial_conditions.csv\n"); return false; }
    ds.c0.assign(RC, -1.0);
    char* p = buf.data(); char* end = p + buf.size() - 1;
    while (p < end && *p != '\n') ++p;          // skip header
    size_t count = 0;
    while (p < end) {
        while (p < end && (*p == '\n' || *p == '\r')) ++p;
        if (p >= end) break;
        char* q; long r = std::strtol(p, &q, 10); p = q + 1;
        long c = std::strtol(p, &q, 10); p = q + 1;
        double val = std::strtod(p, &q); p = q;
        if (r < 0 || r >= ds.R || c < 0 || c >= ds.C) { std::fprintf(stderr, "initial_conditions: index out of range\n"); return false; }
        ds.c0[(size_t)r * ds.C + c] = val; ++count;
    }
    if (count != RC) { std::fprintf(stderr, "initial_conditions: expected %zu rows, got %zu\n", RC, count); return false; }

    if (!readFile(dir + "/hourly_forcing.csv", buf)) { std::fprintf(stderr, "missing hourly_forcing.csv\n"); return false; }
    ds.e.assign((size_t)ds.H * RC, 0.0); ds.u = ds.e; ds.v = ds.e;
    p = buf.data(); end = p + buf.size() - 1;
    while (p < end && *p != '\n') ++p;
    count = 0;
    while (p < end) {
        while (p < end && (*p == '\n' || *p == '\r')) ++p;
        if (p >= end) break;
        char* q;
        long h = std::strtol(p, &q, 10); p = q + 1;
        long r = std::strtol(p, &q, 10); p = q + 1;
        long c = std::strtol(p, &q, 10); p = q + 1;
        double em = std::strtod(p, &q); p = q + 1;
        double uu = std::strtod(p, &q); p = q + 1;
        double vv = std::strtod(p, &q); p = q;
        while (p < end && *p != '\n') ++p;      // ignore temperature, humidity (unused by the model)
        if (h < 0 || h >= ds.H || r < 0 || r >= ds.R || c < 0 || c >= ds.C) { std::fprintf(stderr, "hourly_forcing: index out of range\n"); return false; }
        size_t k = (size_t)h * RC + (size_t)r * ds.C + c;
        ds.e[k] = em; ds.u[k] = uu; ds.v[k] = vv; ++count;
    }
    if (count != (size_t)ds.H * RC) { std::fprintf(stderr, "hourly_forcing: expected %zu rows, got %zu\n", (size_t)ds.H * RC, count); return false; }
    return true;
}

static void genInitial(Dataset& ds) {
    static const double hs[4][4] = {{15, 18, 90, 7}, {45, 20, 75, 9}, {30, 48, 110, 8}, {52, 50, 65, 6}};
    uint64_t s = ds.seed * 7919ULL + 1;
    ds.c0.assign((size_t)ds.R * ds.C, 0.0);
    for (int i = 0; i < ds.R; ++i)
        for (int j = 0; j < ds.C; ++j) {
            double pm = 35.0 + 8 * std::sin(i / 10.0) + 6 * std::cos(j / 12.0);
            for (auto& h : hs) pm += h[2] * gaussian(i, j, h[0], h[1], h[3]);
            pm += urand(s, -2, 2);
            ds.c0[(size_t)i * ds.C + j] = std::max(5.0, pm);
        }
}
// hour h of the forcing, independent of any other hour (own seed)
static void genHour(const Dataset& ds, int hour, double* e, double* u, double* v) {
    uint64_t s = ds.seed * 104729ULL + (uint64_t)hour * 1299709ULL + 17;
    const double PI = 3.14159265358979323846;
    double traffic = 0.5 + 0.8 * std::exp(-((hour - 8) * (hour - 8)) / 12.0) + 0.9 * std::exp(-((hour - 18) * (hour - 18)) / 15.0);
    for (int i = 0; i < ds.R; ++i)
        for (int j = 0; j < ds.C; ++j) {
            double em = 2.0 + 8 * gaussian(i, j, 15, 18, 8) + 7 * gaussian(i, j, 45, 20, 10) + 9 * gaussian(i, j, 30, 48, 9);
            em = em * traffic + urand(s, 0, 0.5);
            double uu = 2.5 + 0.5 * std::sin(hour / 6.0) + urand(s, -0.2, 0.2) + 0.2 * std::sin(i / 10.0);
            double vv = 1.0 + 0.4 * std::cos(hour / 8.0) + urand(s, -0.2, 0.2) + 0.2 * std::cos(j / 10.0);
            size_t k = (size_t)i * ds.C + j;
            e[k] = em; u[k] = uu; v[k] = vv;
        }
    (void)PI;
}

// ----------------------------------------------------------------------------
// Numerical core.  Arrays are padded with ONE ghost layer: index (i+1)*W+(j+1)
// where W = C+2.  The ghost layer is exactly what an MPI halo exchange will
// fill in Phase 2.
// ----------------------------------------------------------------------------
struct Grid {
    int R, C, W;
    double dx, dt, K, lam;
    int stepsPerHour;
};

static void planStep(double dx, double K, double umax, double vmax, double safety, double& dt, int& stepsPerHour) {
    double bound = safety / ((umax + vmax) / dx + 4.0 * K / (dx * dx));
    stepsPerHour = (int)std::ceil(3600.0 / bound * (1.0 - 1e-12));
    dt = 3600.0 / stepsPerHour;
}

// Fill the ghost layer from the boundary rule:
//   wind pointing INTO the domain  -> Dirichlet inflow value
//   wind pointing OUT of the domain -> zero-gradient (copy of the edge cell)
static void fillGhost(double* P, const Grid& g, const double* u, const double* v, double inflowBurn, double inflowBg, char burnFace) {
    const int R = g.R, C = g.C, W = g.W;
    auto at = [&](int i, int j) -> double& { return P[(size_t)(i + 1) * W + (j + 1)]; };
    const double vW = (burnFace == 'W') ? inflowBurn : inflowBg;
    const double vE = (burnFace == 'E') ? inflowBurn : inflowBg;
    const double vS = (burnFace == 'S') ? inflowBurn : inflowBg;
    const double vN = (burnFace == 'N') ? inflowBurn : inflowBg;
    for (int i = 0; i < R; ++i) {
        at(i, -1) = (u[(size_t)i * C + 0] > 0) ? vW : at(i, 0);
        at(i, C) = (u[(size_t)i * C + C - 1] < 0) ? vE : at(i, C - 1);
    }
    for (int j = 0; j < C; ++j) {
        at(-1, j) = (v[j] > 0) ? vS : at(0, j);
        at(R, j) = (v[(size_t)(R - 1) * C + j] < 0) ? vN : at(R - 1, j);
    }
}

// One time step: reads ONLY cur, writes ONLY nxt (double buffering).
static void stepStencil(const double* cur, double* nxt, const Grid& g, const double* u, const double* v, const double* e) {
    const int R = g.R, C = g.C, W = g.W;
    const double invdx = 1.0 / g.dx, kd = g.K / (g.dx * g.dx);
    for (int i = 0; i < R; ++i) {
        for (int j = 0; j < C; ++j) {
            const size_t id = (size_t)(i + 1) * W + (j + 1), k = (size_t)i * C + j;
            const double c = cur[id], cw = cur[id - 1], ce = cur[id + 1], cs = cur[id - W], cn = cur[id + W];
            const double uu = u[k], vv = v[k];
            const double adv = (uu >= 0 ? uu * (c - cw) : uu * (ce - c)) * invdx + (vv >= 0 ? vv * (c - cs) : vv * (cn - c)) * invdx;
            const double dif = kd * (ce + cw + cn + cs - 4.0 * c);
            nxt[id] = c + g.dt * (dif - adv - g.lam * c + e[k] / 3600.0);   // emission: ug/m3/h -> ug/m3/s
        }
    }
}

// ----------------------------------------------------------------------------
// Hourly reductions (R5): district mean/max, population-weighted exposure,
// cells above thresholds, top-20 hotspots.  Fixed row-major summation order.
// ----------------------------------------------------------------------------
struct Hot { double v; int idx; };
struct HourStats {
    double pw = 0, gmean = 0, gmax = 0;
    long n1 = 0, n2 = 0;
    double dmean[9], dmax[9];
    Hot top[20];
};

static void reduceHour(const double* P, const Grid& g, const std::vector<double>& pop, const std::vector<int>& dist,
                       double popSum, double thr1, double thr2, HourStats& s) {
    double dsum[9] = {0}; long dcnt[9] = {0};
    for (int d = 0; d < 9; ++d) s.dmax[d] = -1e300;
    for (int t = 0; t < 20; ++t) { s.top[t].v = -1e300; s.top[t].idx = -1; }
    double wsum = 0, tot = 0; s.n1 = s.n2 = 0; s.gmax = -1e300;
    for (int i = 0; i < g.R; ++i)
        for (int j = 0; j < g.C; ++j) {
            const size_t k = (size_t)i * g.C + j;
            const double c = P[(size_t)(i + 1) * g.W + (j + 1)];
            const int d = dist[k];
            dsum[d] += c; ++dcnt[d]; if (c > s.dmax[d]) s.dmax[d] = c;
            wsum += pop[k] * c; tot += c;
            if (c > thr1) ++s.n1;
            if (c > thr2) ++s.n2;
            if (c > s.gmax) s.gmax = c;
            if (c > s.top[19].v) {                       // strictly greater: ties keep the lower index
                int t = 19; while (t > 0 && s.top[t - 1].v < c) { s.top[t] = s.top[t - 1]; --t; }
                s.top[t].v = c; s.top[t].idx = (int)k;
            }
        }
    for (int d = 0; d < 9; ++d) s.dmean[d] = dcnt[d] ? dsum[d] / dcnt[d] : 0.0;
    s.pw = wsum / popSum; s.gmean = tot / ((double)g.R * g.C);
}

static uint64_t fnv1a(const double* a, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    const unsigned char* b = (const unsigned char*)a;
    for (size_t i = 0; i < n * sizeof(double); ++i) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}

// ----------------------------------------------------------------------------
// Built-in self tests (run with --selftest)
// ----------------------------------------------------------------------------
static int g_fail = 0;
static void check(const char* name, bool ok, const char* detail) {
    std::printf("  [%s] %s  (%s)\n", ok ? "PASS" : "FAIL", name, detail);
    if (!ok) ++g_fail;
}
static Grid mkGrid(int R, int C, double dx, double K, double lam, double umax, double vmax, double safety) {
    Grid g; g.R = R; g.C = C; g.W = C + 2; g.dx = dx; g.K = K; g.lam = lam;
    planStep(dx, K, umax, vmax, safety, g.dt, g.stepsPerHour);
    return g;
}
static int runSelfTests() {
    std::puts("SmogCast serial self-tests");
    char d[200];
    const int R = 40, C = 40; const size_t RC = (size_t)R * C, PS = (size_t)(R + 2) * (C + 2);

    {   // T1: uniform field, uniform wind, no sources, inflow value = field value  -> stays constant
        Grid g = mkGrid(R, C, 1000, 50, 0.0, 3.4, 1.8, 0.9);
        std::vector<double> a(PS, 50.0), b(PS, 50.0), u(RC, 2.0), v(RC, 1.0), e(RC, 0.0);
        for (int s = 0; s < 500; ++s) { fillGhost(a.data(), g, u.data(), v.data(), 50.0, 50.0, 'W'); stepStencil(a.data(), b.data(), g, u.data(), v.data(), e.data()); a.swap(b); }
        double md = 0; for (int i = 0; i < R; ++i) for (int j = 0; j < C; ++j) md = std::max(md, std::fabs(a[(size_t)(i + 1) * g.W + j + 1] - 50.0));
        std::snprintf(d, sizeof d, "max |C-50| = %.2e after 500 steps", md);
        check("T1 uniform field is preserved", md < 1e-12, d);
    }
    {   // T2: pure decay, no wind: C_n = C_0 (1 - lambda dt)^n exactly
        Grid g = mkGrid(R, C, 1000, 50, 2.0e-5, 3.4, 1.8, 0.9);
        std::vector<double> a(PS, 100.0), b(PS, 100.0), u(RC, 0.0), v(RC, 0.0), e(RC, 0.0);
        const int n = 300;
        for (int s = 0; s < n; ++s) { fillGhost(a.data(), g, u.data(), v.data(), 0, 0, 'W'); stepStencil(a.data(), b.data(), g, u.data(), v.data(), e.data()); a.swap(b); }
        double exact = 100.0 * std::pow(1.0 - g.lam * g.dt, n), got = a[(size_t)(R / 2 + 1) * g.W + C / 2 + 1];
        std::snprintf(d, sizeof d, "numeric %.10f, exact %.10f", got, exact);
        check("T2 pure decay matches (1-lambda*dt)^n", std::fabs(got - exact) < 1e-9, d);
    }
    {   // T3: interior puff, uniform wind, no decay/source -> total mass conserved
        Grid g = mkGrid(R, C, 1000, 50, 0.0, 3.4, 1.8, 0.9);
        std::vector<double> a(PS, 0.0), b(PS, 0.0), u(RC, 2.0), v(RC, 1.0), e(RC, 0.0);
        for (int i = 0; i < R; ++i) for (int j = 0; j < C; ++j) a[(size_t)(i + 1) * g.W + j + 1] = 200.0 * std::exp(-((i - 12) * (i - 12) + (j - 12) * (j - 12)) / 8.0);
        auto mass = [&](const std::vector<double>& x) { double m = 0; for (int i = 0; i < R; ++i) for (int j = 0; j < C; ++j) m += x[(size_t)(i + 1) * g.W + j + 1]; return m; };
        double m0 = mass(a);
        for (int s = 0; s < 25; ++s) { fillGhost(a.data(), g, u.data(), v.data(), 0, 0, 'W'); stepStencil(a.data(), b.data(), g, u.data(), v.data(), e.data()); a.swap(b); }
        double rel = std::fabs(mass(a) - m0) / m0;
        std::snprintf(d, sizeof d, "relative mass change %.2e (puff still inside domain)", rel);
        check("T3 mass conservation of advection+diffusion", rel < 1e-7, d);
    }
    {   // T4: in-place update differs from double-buffered update  (why current/next are needed)
        Grid g = mkGrid(R, C, 1000, 50, 2.0e-5, 3.4, 1.8, 0.9);
        std::vector<double> a(PS, 0.0), b(PS, 0.0), u(RC, 2.0), v(RC, 1.0), e(RC, 0.0);
        for (int i = 0; i < R; ++i) for (int j = 0; j < C; ++j) a[(size_t)(i + 1) * g.W + j + 1] = 50 + 100.0 * std::exp(-((i - 20) * (i - 20) + (j - 20) * (j - 20)) / 20.0);
        std::vector<double> ip = a;
        fillGhost(a.data(), g, u.data(), v.data(), 60, 60, 'W'); stepStencil(a.data(), b.data(), g, u.data(), v.data(), e.data());
        fillGhost(ip.data(), g, u.data(), v.data(), 60, 60, 'W');
        const double invdx = 1.0 / g.dx, kd = g.K / (g.dx * g.dx);
        for (int i = 0; i < R; ++i) for (int j = 0; j < C; ++j) {          // WRONG on purpose: updates P in place
            size_t id = (size_t)(i + 1) * g.W + j + 1;
            double c = ip[id], adv = (2.0 * (c - ip[id - 1]) + 1.0 * (c - ip[id - g.W])) * invdx;
            ip[id] = c + g.dt * (kd * (ip[id + 1] + ip[id - 1] + ip[id + g.W] + ip[id - g.W] - 4 * c) - adv - g.lam * c);
        }
        double md = 0; for (int i = 0; i < R; ++i) for (int j = 0; j < C; ++j) { size_t id = (size_t)(i + 1) * g.W + j + 1; md = std::max(md, std::fabs(ip[id] - b[id])); }
        std::snprintf(d, sizeof d, "max difference after ONE step = %.3f ug/m3", md);
        check("T4 in-place update is NOT equivalent (hazard demonstrated)", md > 1e-3, d);
    }
    {   // T5: stability limit: dt at 0.9*bound stays bounded and positive; dt at 1.8*bound blows up
        double worst[2] = {0, 0}; double minv[2] = {1e300, 1e300};
        const double sf[2] = {0.9, 1.8};
        for (int t = 0; t < 2; ++t) {
            Grid g = mkGrid(R, C, 1000, 50, 0.0, 3.4, 1.8, sf[t]);
            uint64_t s = 5;
            std::vector<double> a(PS, 0.0), b(PS, 0.0), u(RC, 3.4), v(RC, 1.8), e(RC, 0.0);
            for (size_t k = 0; k < PS; ++k) a[k] = urand(s, 10, 100);
            // alternating wind sign makes the test harsh
            for (size_t k = 0; k < RC; ++k) { if (k % 2) { u[k] = -3.4; v[k] = -1.8; } }
            for (int st = 0; st < 2000; ++st) {
                fillGhost(a.data(), g, u.data(), v.data(), 50, 50, 'W'); stepStencil(a.data(), b.data(), g, u.data(), v.data(), e.data()); a.swap(b);
                if (st % 100 == 0 || st == 1999) for (int i = 0; i < R; ++i) for (int j = 0; j < C; ++j) { double x = a[(size_t)(i + 1) * g.W + j + 1]; worst[t] = std::max(worst[t], std::fabs(x)); minv[t] = std::min(minv[t], x); }
            }
        }
        std::snprintf(d, sizeof d, "safety 0.9: max %.1f min %.2f | safety 1.8: max |C| %.3g", worst[0], minv[0], worst[1]);
        check("T5 dt limit: stable at 0.9, unstable at 1.8", worst[0] < 120.0 && minv[0] >= 0 && worst[1] > 1e3, d);
    }
    std::printf("%s (%d failure%s)\n", g_fail ? "SELFTEST FAILED" : "ALL SELF-TESTS PASSED", g_fail, g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}

// ----------------------------------------------------------------------------
// Work table (reproduces the table in the CCP brief)
// ----------------------------------------------------------------------------
static void printPlanTable(const Config& c) {
    std::printf("domain %.0f km, K = %.0f, |u|max = %.1f, |v|max = %.1f, safety = %.2f\n", c.domainKm, c.K, c.umax, c.vmax, c.safety);
    std::printf("%8s %6s %12s %10s %12s %14s %12s\n", "dx (m)", "N", "dt (s)", "steps/h", "steps/48h", "updates/member", "field (MB)");
    const double dxs[4] = {1000, 250, 100, 50};
    for (double dx : dxs) {
        int N = (int)std::llround(c.domainKm * 1000.0 / dx); double dt; int sph;
        planStep(dx, c.K, c.umax, c.vmax, c.safety, dt, sph);
        double steps = 48.0 * sph, upd = (double)N * N * steps, mb = (double)N * N * 8.0 / 1e6;
        std::printf("%8.0f %6d %12.4f %10d %12.0f %14.3e %12.2f\n", dx, N, dt, sph, steps, upd, mb);
    }
}

// ----------------------------------------------------------------------------
// main
// ----------------------------------------------------------------------------
int main(int argc, char** argv) {
    Config cfg;
    for (int a = 1; a < argc; ++a) {
        std::string k = argv[a];
        if (k == "--help" || k == "-h") { usage(); return 0; }
        if (k.rfind("--", 0) != 0) { std::fprintf(stderr, "unexpected argument %s\n", k.c_str()); return 2; }
        k = k.substr(2);
        bool flag = (k == "selftest" || k == "plan_table" || k == "no_output" || k == "quiet");
        if (flag) setOpt(cfg, k, "1");
        else { if (a + 1 >= argc) { std::fprintf(stderr, "missing value for --%s\n", k.c_str()); return 2; } setOpt(cfg, k, argv[++a]); }
    }
    if (cfg.selftest) return runSelfTests();
    if (cfg.planTable) { printPlanTable(cfg); return 0; }
    if (cfg.dataDir.empty() && cfg.gen <= 0) { usage(); return 2; }
    if (cfg.members < 1) cfg.members = 1;

    // ---------------- input ----------------
    auto t0 = Clock::now();
    Dataset ds; ds.seed = cfg.seed;
    if (cfg.gen > 0) { ds.R = ds.C = cfg.gen; ds.H = cfg.hours; ds.generated = true; genInitial(ds); }
    else if (!loadCsv(cfg.dataDir, ds)) return 1;
    const int H = std::min(cfg.hours, ds.H);
    const int R = ds.R, C = ds.C; const size_t RC = (size_t)R * C, PS = (size_t)(R + 2) * (C + 2);
    auto t1 = Clock::now();
    const double tInput = secs(t0, t1);

    // CSV mode: confirm that the data respect the wind bounds used for dt
    if (!ds.generated) {
        double mu = 0, mv = 0;
        for (size_t k = 0; k < (size_t)H * RC; ++k) { mu = std::max(mu, std::fabs(ds.u[k])); mv = std::max(mv, std::fabs(ds.v[k])); }
        if (mu > cfg.umax + 1e-9 || mv > cfg.vmax + 1e-9) {
            std::fprintf(stderr, "data wind (%.3f, %.3f) exceeds bounds (%.3f, %.3f): use --umax/--vmax\n", mu, mv, cfg.umax, cfg.vmax);
            return 1;
        }
    }

    // ---------------- discretisation ----------------
    Grid g; g.R = R; g.C = C; g.W = C + 2; g.K = cfg.K; g.lam = cfg.lambda;
    g.dx = cfg.dxOverride > 0 ? cfg.dxOverride : cfg.domainKm * 1000.0 / std::max(R, C);
    const double pf = cfg.members > 1 ? (1.0 + cfg.pert) : 1.0;       // members may scale winds up
    planStep(g.dx, g.K, cfg.umax * pf, cfg.vmax * pf, cfg.safety, g.dt, g.stepsPerHour);
    const long totalSteps = (long)g.stepsPerHour * H;

    // districts (3 x 3 blocks) and synthetic population proxy
    std::vector<int> dist(RC); std::vector<double> pop(RC); double popSum = 0;
    const double sg = 0.2 * std::min(R, C);
    for (int i = 0; i < R; ++i) for (int j = 0; j < C; ++j) {
        size_t k = (size_t)i * C + j;
        dist[k] = (i * 3 / R) * 3 + (j * 3 / C);
        double di = i - 0.5 * (R - 1), dj = j - 0.5 * (C - 1);
        pop[k] = 100.0 + 900.0 * std::exp(-(di * di + dj * dj) / (2 * sg * sg));
        popSum += pop[k];
    }

    if (!cfg.quiet) {
        std::printf("SmogCast serial baseline\n");
        std::printf("  grid %d x %d (%s), dx = %.3f m, dt = %.4f s, %d steps/h, %ld steps total, members = %d\n", R, C, ds.generated ? "built-in generator" : "CSV input", g.dx, g.dt, g.stepsPerHour, totalSteps, cfg.members);
        std::printf("  cell updates per member = %.3e, K = %.1f, lambda = %.2e\n", (double)RC * totalSteps, g.K, g.lam);
    }

    // ---------------- simulation ----------------
    std::vector<double> A(PS, 0.0), B(PS, 0.0), eh, uh, vh, es, us, vs;
    if (ds.generated) { eh.resize(RC); uh.resize(RC); vh.resize(RC); }
    es.resize(RC); us.resize(RC); vs.resize(RC);
    std::vector<HourStats> stats(H);
    std::vector<int> cnt1, cnt2; if (cfg.members > 1) { cnt1.assign(RC, 0); cnt2.assign(RC, 0); }
    std::vector<double> memberPw(cfg.members), memberMax(cfg.members);
    double tGhost = 0, tStencil = 0, tReduce = 0, tGen = 0;
    const double PI = 3.14159265358979323846;
    uint64_t checksum = 0; std::vector<double> finalField(RC);

    auto tRun0 = Clock::now();
    for (int m = 0; m < cfg.members; ++m) {
        uint64_t ms = cfg.seed * 1000003ULL + (uint64_t)m * 7777ULL + 3;
        const double fw = (m == 0) ? 1.0 : 1.0 + urand(ms, -cfg.pert, cfg.pert);   // wind-speed factor
        const double fe = (m == 0) ? 1.0 : 1.0 + urand(ms, -cfg.pert, cfg.pert);   // emission factor
        std::fill(A.begin(), A.end(), 0.0); std::fill(B.begin(), B.end(), 0.0);
        for (int i = 0; i < R; ++i) for (int j = 0; j < C; ++j) A[(size_t)(i + 1) * g.W + j + 1] = ds.c0[(size_t)i * C + j];
        for (int h = 0; h < H; ++h) {
            const double *pe, *pu, *pv;
            if (ds.generated) { auto a = Clock::now(); genHour(ds, h, eh.data(), uh.data(), vh.data()); tGen += secs(a, Clock::now()); pe = eh.data(); pu = uh.data(); pv = vh.data(); }
            else { pe = &ds.e[(size_t)h * RC]; pu = &ds.u[(size_t)h * RC]; pv = &ds.v[(size_t)h * RC]; }
            if (m > 0) { for (size_t k = 0; k < RC; ++k) { es[k] = pe[k] * fe; us[k] = pu[k] * fw; vs[k] = pv[k] * fw; } pe = es.data(); pu = us.data(); pv = vs.data(); }
            const double burn = cfg.inflowBg + cfg.burnAmp * 0.5 * (1.0 + std::cos(2 * PI * (h + 0.5 - cfg.burnPeakHour) / 24.0));
            for (int s = 0; s < g.stepsPerHour; ++s) {
                auto a = Clock::now();
                fillGhost(A.data(), g, pu, pv, burn, cfg.inflowBg, cfg.burnFace);
                auto b = Clock::now();
                stepStencil(A.data(), B.data(), g, pu, pv, pe);
                A.swap(B);                                   // cheap pointer swap: next becomes current
                auto c = Clock::now();
                tGhost += secs(a, b); tStencil += secs(b, c);
            }
            if (m == 0) {
                auto a = Clock::now();
                reduceHour(A.data(), g, pop, dist, popSum, cfg.thr1, cfg.thr2, stats[h]);
                tReduce += secs(a, Clock::now());
            }
        }
        if (cfg.members > 1) {
            auto a = Clock::now();
            HourStats fs; reduceHour(A.data(), g, pop, dist, popSum, cfg.thr1, cfg.thr2, fs);
            memberPw[m] = fs.pw; memberMax[m] = fs.gmax;
            for (int i = 0; i < R; ++i) for (int j = 0; j < C; ++j) { double c = A[(size_t)(i + 1) * g.W + j + 1]; size_t k = (size_t)i * C + j; cnt1[k] += c > cfg.thr1; cnt2[k] += c > cfg.thr2; }
            tReduce += secs(a, Clock::now());
        }
        if (m == 0) for (int i = 0; i < R; ++i) for (int j = 0; j < C; ++j) finalField[(size_t)i * C + j] = A[(size_t)(i + 1) * g.W + j + 1];
    }
    auto tRun1 = Clock::now();
    const double tCompute = tGhost + tStencil + tReduce;       // timed region of the baseline
    checksum = fnv1a(finalField.data(), RC);
    double fsum = 0; for (double x : finalField) fsum += x;

    // ---------------- output ----------------
    auto tO0 = Clock::now();
    if (!cfg.noOutput) {
        std::filesystem::create_directories(cfg.outDir);
        auto P = [&](const char* n) { return cfg.outDir + "/" + n; };
        FILE* f = std::fopen(P("hourly_summary.csv").c_str(), "w");
        std::fprintf(f, "hour,pop_weighted_exposure,mean_pm25,max_pm25,cells_gt_%g,cells_gt_%g\n", cfg.thr1, cfg.thr2);
        for (int h = 0; h < H; ++h) std::fprintf(f, "%d,%.9g,%.9g,%.9g,%ld,%ld\n", h + 1, stats[h].pw, stats[h].gmean, stats[h].gmax, stats[h].n1, stats[h].n2);
        std::fclose(f);
        f = std::fopen(P("hourly_district_stats.csv").c_str(), "w");
        std::fprintf(f, "hour,district,mean_pm25,max_pm25\n");
        for (int h = 0; h < H; ++h) for (int d = 0; d < 9; ++d) std::fprintf(f, "%d,%d,%.9g,%.9g\n", h + 1, d, stats[h].dmean[d], stats[h].dmax[d]);
        std::fclose(f);
        f = std::fopen(P("hourly_hotspots.csv").c_str(), "w");
        std::fprintf(f, "hour,rank,row,col,pm25\n");
        for (int h = 0; h < H; ++h) for (int t = 0; t < 20; ++t) std::fprintf(f, "%d,%d,%d,%d,%.9g\n", h + 1, t + 1, stats[h].top[t].idx / C, stats[h].top[t].idx % C, stats[h].top[t].v);
        std::fclose(f);
        f = std::fopen(P("final_field.csv").c_str(), "w");
        std::fprintf(f, "row,col,pm25_ug_m3\n");
        for (int i = 0; i < R; ++i) for (int j = 0; j < C; ++j) std::fprintf(f, "%d,%d,%.12g\n", i, j, finalField[(size_t)i * C + j]);
        std::fclose(f);
        if (cfg.members > 1) {
            f = std::fopen(P("exceedance_probability.csv").c_str(), "w");
            std::fprintf(f, "row,col,p_gt_%g,p_gt_%g\n", cfg.thr1, cfg.thr2);
            for (int i = 0; i < R; ++i) for (int j = 0; j < C; ++j) { size_t k = (size_t)i * C + j; std::fprintf(f, "%d,%d,%.6f,%.6f\n", i, j, (double)cnt1[k] / cfg.members, (double)cnt2[k] / cfg.members); }
            std::fclose(f);
            f = std::fopen(P("ensemble_members.csv").c_str(), "w");
            std::fprintf(f, "member,final_pop_weighted_exposure,final_max_pm25\n");
            for (int m = 0; m < cfg.members; ++m) std::fprintf(f, "%d,%.9g,%.9g\n", m, memberPw[m], memberMax[m]);
            std::fclose(f);
        }
    }
    auto tO1 = Clock::now();
    const double tOutput = secs(tO0, tO1), tTotal = secs(t0, tO1) - tGen;

    if (!cfg.noOutput) {
        std::string path = cfg.outDir + "/run_summary.json";
        FILE* f = std::fopen(path.c_str(), "w");
        std::fprintf(f, "{\n  \"grid\": [%d, %d],\n  \"hours\": %d,\n  \"members\": %d,\n  \"dx_m\": %.6f,\n  \"dt_s\": %.9f,\n  \"steps_per_hour\": %d,\n  \"total_steps\": %ld,\n", R, C, H, cfg.members, g.dx, g.dt, g.stepsPerHour, totalSteps);
        std::fprintf(f, "  \"K\": %g,\n  \"lambda\": %g,\n  \"source\": \"%s\",\n", g.K, g.lam, ds.generated ? "built-in generator" : "csv");
        std::fprintf(f, "  \"final_field_sum\": %.12g,\n  \"final_field_fnv1a64\": \"%016llx\",\n", fsum, (unsigned long long)checksum);
        std::fprintf(f, "  \"time_input_s\": %.6f,\n  \"time_ghost_s\": %.6f,\n  \"time_stencil_s\": %.6f,\n  \"time_reduce_s\": %.6f,\n  \"time_compute_s\": %.6f,\n  \"time_output_s\": %.6f\n}\n", tInput, tGhost, tStencil, tReduce, tCompute, tOutput);
        std::fclose(f);
    }

    // machine-readable result line (parsed by scripts/benchmark.py)
    std::printf("RESULT grid=%dx%d members=%d steps=%ld updates=%.6e input_s=%.6f ghost_s=%.6f stencil_s=%.6f reduce_s=%.6f compute_s=%.6f output_s=%.6f total_s=%.6f checksum=%016llx sum=%.10g\n",
                R, C, cfg.members, totalSteps, (double)RC * totalSteps * cfg.members, tInput, tGhost, tStencil, tReduce, tCompute, tOutput, tTotal, (unsigned long long)checksum, fsum);
    if (!cfg.quiet) {
        std::printf("  compute time %.3f s (stencil %.3f, ghost %.3f, reductions %.3f); input %.3f s; output %.3f s\n", tCompute, tStencil, tGhost, tReduce, tInput, tOutput);
        std::printf("  final-hour exposure %.4f, max %.3f, cells>%g: %ld, cells>%g: %ld\n", stats[H - 1].pw, stats[H - 1].gmax, cfg.thr1, stats[H - 1].n1, cfg.thr2, stats[H - 1].n2);
        if (!cfg.noOutput) std::printf("  results written to %s/\n", cfg.outDir.c_str());
    }
    (void)tRun0; (void)tRun1;
    return 0;
}
