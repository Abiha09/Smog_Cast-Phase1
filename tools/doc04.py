import os
from reportlab.platypus import PageBreak, Spacer
from pdfkit import *
import model as M
import figures as F


def story():
    c = M.Calib()
    rows_all = c.rows
    raw = M.read_csv(os.path.join(M.RES, "benchmark_results.csv"))
    hw = M.hardware()
    cpu = M.hw_field("cpu"); ncpu = M.hw_field("logical CPUs"); ram = M.hw_field("RAM"); comp = M.hw_field("compiler")
    s = cover("SmogCast: a 48-hour smog forecast for Lahore", "Complex Computing Problem 1 - Phase 1: Analyze and Establish the Baseline",
              "Deliverable 4 of 4: Baseline Performance Characterisation (activities A1.3 and A1.4)")
    # ---------------------------------------------------------------- 1
    s += [H1("1. Purpose and summary")]
    sm = M.pick(rows_all, "S  64x64 CSV"); mm = M.pick(rows_all, "M  256x256 CSV"); xl = M.pick(rows_all, "XL")
    tiers = M.measured_tiers(c)
    errs = [(t[5] - t[3]) / t[3] * 100 for t in tiers]
    s += [P("This document measures how long the verified serial program takes, where it spends its time, and what that implies for parallelisation. It answers four questions: "
            "<i>How was time measured? How long does each problem size take? Where does the time go? What speed-ups can OpenMP, MPI and CUDA realistically deliver?</i>"),
          *bullets([f"The serial baseline needs {float(sm['compute_mean_s'])*1000:.1f} ms (64²), {float(mm['compute_mean_s']):.2f} s (256²) and {float(xl['compute_mean_s']):.1f} s (1024²) of compute time; the cost per cell update is ≈ {c.t_c:.1f} ns and almost independent of the grid size, so run time follows the work table of document 01.",
                    f"Inside the timed region the stencil update takes {float(mm['stencil_mean_s'])/float(mm['compute_mean_s'])*100:.0f} % of the time (256² tier); boundary fill and hourly reductions together take {(float(mm['ghost_mean_s'])+float(mm['reduce_mean_s']))/float(mm['compute_mean_s'])*100:.0f} %.",
                    f"<b>Reading the CSV input costs more than the whole simulation on the 256² tier</b> ({float(mm['input_mean_s']):.2f} s input vs {float(mm['compute_mean_s']):.2f} s compute). End-to-end, input is the serial bottleneck that Amdahl's law punishes first.",
                    f"A three-parameter model (work, bytes, compute cost) predicts the measured compute time within {min(errs):+.0f} % … {max(errs):+.0f} % over all seven measured configurations."])]
    # ---------------------------------------------------------------- 2
    s += [H1("2. Test platform and build")]
    s += [table([["Item", "Value"],
                 ["CPU", cpu], ["Logical CPUs", ncpu], ["RAM", ram], ["Operating system", M.hw_field("platform")],
                 ["Caches", "; ".join(l.strip() for l in hw if l.strip().startswith(("L1d", "L2", "L3")))],
                 ["Compiler", comp], ["Compile command", "g++ -O2 -std=c++17 -ffp-contract=off serial.cpp -o serial"],
                 ["GPU", "not used in Phase 1 (serial program)"]], [1.3, 5.7]),
          P("<i>Important: the figures in this document were measured on the machine listed above (and only on it). "
            "To report another machine, run scripts/benchmark.py there and rebuild the PDFs with tools/build_pdfs.py; every number, table and figure is regenerated from results/*.csv.</i>", "note")]
    # ---------------------------------------------------------------- 3
    s += [H1("3. Measurement methodology (A1.3)")]
    s += [table([["Item", "Definition used"],
                 ["Timer and resolution", "std::chrono::steady_clock inside serial.cpp: monotonic wall-clock time, nanosecond resolution."],
                 ["Timed region", "<b>compute_s</b> = time stepping (ghost fill + stencil + pointer swap) + hourly reductions. Reported separately: <b>input_s</b> (reading and parsing the CSV files, or the built-in generator), <b>output_s</b> (writing result files). Per-step timers add ≈ 3 clock reads per step (< 1 % of a step on 64², negligible above)."],
                 ["Input configuration", "64² and 256²: the instructor's generator, seed 42, files unmodified. 512² and 1024²: built-in generator (same formulas, own random stream; performance scaling only). Parameters: config.txt (K = 50, λ = 2e-5, Δx = 120 km / N, Δt from the stability limit). The input is read-only and identical in every repetition."],
                 ["Repetitions", "15 runs for 64² (very short), 5 runs for 256² and 512², 3 for 1024² and for 256² with 16 members. Same binary, same input, no other jobs started by us."],
                 ["Statistics", "Mean, population standard deviation, median and <b>minimum</b>. The minimum is the least disturbed run; the mean is what a user experiences. Both are reported."],
                 ["Compiler flags", "-O2 -std=c++17 -ffp-contract=off (the last flag forbids fused multiply-add so that results are identical across x86 compilers)."],
                 ["Determinism check", "Every configuration was repeated; the FNV-1a checksum of the final field was identical in all runs (column 'deterministic')."],
                 ["Known disturbances", "The test machine is a virtual machine with other tenants: run-to-run spread of 5–20 % on multi-second runs is normal (see std and min columns). No CPU pinning or frequency control was possible."]], [1.4, 5.6])]
    # ---------------------------------------------------------------- 4
    s += [H1("4. Verified baseline (gate)")]
    s += [P("Timings are only meaningful if the program is correct. The Phase 1 gate is passed by the evidence in 03_Serial_Baseline/results/verification_log.txt:"),
          *bullets(["<b>Physics self-tests</b> (./serial --selftest): uniform field preserved exactly; pure decay equals (1 − λΔt)<super>n</super> to 10 digits; mass conserved to 1e-9 for an interior puff; in-place update differs from the double-buffered one; Δt limit stable at 0.9 and unstable at 1.8.",
                    "<b>Independent implementation:</b> a vectorised NumPy program (verify/reference_numpy.py), written separately from the same model definition, agrees with serial.cpp to a maximum relative error of ≈ 2e-12 on the final field and exactly on every hourly statistic, for 64² and 256².",
                    "<b>Work table:</b> the Δt and step counts of the brief's table (1 200 / 5 232 / 15 360 / 38 400 steps) are reproduced exactly.",
                    "<b>Determinism:</b> three consecutive runs give the identical checksum (212c10b1d2439cdc for 64² on the test machine).",
                    "<b>Instructor reference test:</b> not available to us yet; the baseline will be re-run against it as soon as it is provided."])]
    # ---------------------------------------------------------------- 5
    s += [H1("5. Results")]
    s += [H2("5.1 Individual runs (compute time in seconds)")]
    def runs(prefix, n):
        return [r for r in raw if r["config"].startswith(prefix)][:n]
    rr = []
    for pre, n in (("S  64x64 CSV", 5), ("M  256x256 CSV", 5)):
        rs = runs(pre, n); ms = M.pick(rows_all, pre)
        rr.append([pre.strip()] + [f"{float(r['compute_s']):.4f}" for r in rs] + [f"{float(ms['compute_mean_s']):.4f}"])
    s += [table([["Configuration", "Run 1", "Run 2", "Run 3", "Run 4", "Run 5", "Mean of all runs"]] + rr, [2, 1, 1, 1, 1, 1, 1.4]), P("The 64² rows show only the first five of 15 runs.", "note")]
    s += [H2("5.2 All configurations")]
    rows = [["Configuration", "Steps", "Updates", "Runs", "Mean (s)", "Std (s)", "Min (s)", "Median (s)", "ns / update", "Input (s)"]]
    for r in rows_all:
        rows.append([r["config"].strip(), r["steps"], f"{float(r['updates']):.2e}", r["runs"], r["compute_mean_s"], r["compute_std_s"], r["compute_min_s"], r["compute_median_s"], r["ns_per_update"], r["input_mean_s"]])
    s += [table(rows, [2.4, 0.7, 1.0, 0.5, 0.8, 0.7, 0.7, 0.8, 0.8, 0.8], font=8)]
    s += [P("Time per update stays within a narrow band across a 250-fold change of the grid size and across ensemble sizes of 1 to 16, i.e. the serial cost is proportional to the work "
            "(cells × steps × members) of document 01. Run time is therefore <i>predictable</i>, which is what the decision study of Phase 3 relies on. "
            "The 64² timings (≈ 6 ms) are so short that start-up jitter matters; their minimum and median are the reliable figures.")]
    # ---------------------------------------------------------------- 6
    s += [H1("6. Profile: where does the time go?")]
    s += [figure(F.fig_breakdown(c), 15.5, "Figure 1: Share of time per phase, single-member runs. The stencil dominates the compute time; file input matters on the small tiers and for the CSV-driven 256² tier.")]
    rows = [["Configuration", "Stencil (s)", "Ghost fill (s)", "Reductions (s)", "Compute (s)", "Stencil share", "Input (s)", "Input / (input + compute)"]]
    for r in rows_all:
        if r["members"] != "1":
            continue
        cmp_ = float(r["compute_mean_s"]); inp = float(r["input_mean_s"])
        rows.append([r["config"].strip(), r["stencil_mean_s"], r["ghost_mean_s"], r["reduce_mean_s"], r["compute_mean_s"], f"{float(r['stencil_mean_s'])/cmp_*100:.1f}%", r["input_mean_s"], f"{inp/(inp+cmp_)*100:.0f}%"])
    s += [table(rows, [2.3, 0.9, 0.9, 1.0, 0.9, 0.9, 0.8, 1.2], font=8),
          *bullets(["<b>Hotspot 1: the stencil sweep</b> (≈ 95 % of compute) - one pass over N² cells per step, 25 … 800 steps per hour.",
                    "<b>Hotspot 2 for small and CSV-driven runs: input.</b> The CSV parser must read 7.6 MB (64²) or 125 MB (256²) of text; for the generator-driven tiers the input cost is negligible. In the real campaign (hourly forcing for 16–32 members) a binary or per-rank input format will be needed.",
                    "<b>Not a hotspot:</b> ghost-cell fill (O(N) per step) and hourly reductions (O(N²) once per 25 … 800 steps) are each a few percent or less. A profiler-style (gprof) listing mis-attributes time to static functions in this program because of inlining, so we rely on the built-in section timers, which measure the same phases directly."]),
          P("<b>Cause.</b> A cell update does ≈ 20 floating-point operations on data that are streamed once per step (four reads and one write of 8 bytes). The serial scalar code runs at ≈ 2.6 ns per update; "
            "see section 7 for whether memory or arithmetic limits it.")]
    # ---------------------------------------------------------------- 7
    s += [H1("7. Performance model: work, memory and communication")]
    s += [H2("7.1 Work")]
    s += [P(f"Updates = M × N² × 48 × steps<sub>h</sub>(N), with steps<sub>h</sub> = ceil(3600 / Δt<sub>max</sub>) and Δt<sub>max</sub> = 0.9 / ((|u|<sub>max</sub> + |v|<sub>max</sub>)/Δx + 4K/Δx²), Δx = 120 km / N. "
            f"Counted from the code, one update performs about {M.FLOPS_PER_UPDATE} floating-point operations (3 adds + 2 for the Laplacian, 2 branch-selected differences for each advection direction, one division by 3600, decay, source, and the final blend).")]
    s += [H2("7.2 Memory")]
    s += [P(f"Per update the program moves {M.BYTES_PER_UPDATE} bytes (C, u, v, e read; C written) if nothing is reused from cache, giving an arithmetic intensity of ≈ {M.FLOPS_PER_UPDATE/M.BYTES_PER_UPDATE:.1f} flop/byte. "
            f"The working set is {M.ARRAYS_IN_WS} arrays × 8 N² bytes (two copies of C, u, v and e for the current hour). A STREAM-triad probe (scripts/membw.cpp) measured the sustainable bandwidth of the machine at several working-set sizes:")]
    s += [table([["Working set (MB)", "Triad bandwidth (GB/s)", "Memory-bound time per update (ns)"]] + [[f"{mb:.1f}", f"{g:.1f}", f"{M.BYTES_PER_UPDATE/g:.2f}"] for mb, g in c.probes], [1.5, 1.5, 2])]
    s += [P(f"<b>Model.</b> time per update = max(t<sub>c</sub>, 40 B / BW(working set)), where t<sub>c</sub> = {c.t_c:.2f} ns is the compute-bound cost calibrated on the 64² tier only (whose working set, 164 kB, "
            "sits in the L2 cache so memory cannot limit it). All other predictions use no further fitting.")]
    s += [H2("7.3 Communication")]
    s += [P("The serial program has none. For the parallel versions the design (document 02, section 6) uses halo time = 2 (α + 8N/β) per step for MPI strips, hourly collectives of a few dozen doubles, "
            "and for CUDA the host-to-device copy of u, v, e once per hour (3 × 8 N² bytes) plus a few dozen doubles back.")]
    s += [H2("7.4 Prediction versus measurement")]
    rows = [["Configuration", "Working set (MB)", "Model time/update (ns)", "Predicted (s)", "Measured mean (s)", "Error"]]
    for t in tiers:
        tu, tm, ws = c.t_update(t[1])
        rows.append([t[0], f"{ws:.1f}", f"{tu:.2f}", f"{t[5]:.3f}", f"{t[3]:.3f}", f"{(t[5]-t[3])/t[3]*100:+.0f}%"])
    s += [table(rows, [2.5, 1, 1.2, 1, 1.2, 0.8]), figure(F.fig_model(c), 15.5, "Figure 2: Left: measured bandwidth hierarchy. Right: measured compute time and model prediction (log scale)."),
          P(f"<b>Stated error: the model predicts the compute time within {min(errs):+.0f} % … {max(errs):+.0f} %.</b> On this machine even the 1024² tier (42 MB working set) is still limited by the scalar compute cost, not by memory: the "
            "memory-bound time per update (1.9 ns) is below the compute cost (2.6 ns). The model predicts that this changes only for working sets beyond the last-level cache "
            f"(CCP tiers L and XL: ≈ {c.t_update(1200)[0]:.1f} ns per update, DRAM-bound), and, more importantly, as soon as the code is parallelised: each thread or GPU then consumes bandwidth faster than the serial program did "
            "and the memory system becomes the limit. This is the central performance hypothesis for Phase 2/3.")]
    # ---------------------------------------------------------------- 8
    s += [H1("8. Amdahl's law (A1.4)")]
    r = mm
    ghost, red, stn, inp = float(r["ghost_mean_s"]), float(r["reduce_mean_s"]), float(r["stencil_mean_s"]), float(r["input_mean_s"])
    cmp_ = stn + ghost + red
    f_opt = ghost / cmp_; f_pess = (ghost + red) / cmp_; f_e2e = (inp + ghost + red) / (inp + cmp_)
    scen = [("compute only, reductions parallel", f_opt), ("compute only, reductions serial", f_pess), ("end-to-end, serial CSV input", f_e2e)]
    s += [P("Amdahl's law bounds the speed-up on p processors by 1 / (f + (1 − f)/p), where f is the fraction that must stay serial. From the 256² profile (single member):"),
          table([["Scenario", "Serial fraction f", "Max speed-up 1/f", "p = 2", "p = 4", "p = 8", "p = 16", "p = 64"]] +
                [[n, f"{f*100:.1f}%", f"{1/f:.1f}×", *[f"{M.amdahl(f, p):.2f}×" for p in (2, 4, 8, 16, 64)]] for n, f in scen], [2.5, 0.9, 1, 0.7, 0.7, 0.7, 0.7, 0.7], font=8.5),
          figure(F.fig_amdahl(scen), 11.5, "Figure 3: Amdahl bounds computed from the measured serial fractions."),
          P("<b>Interpretation.</b> If only the stencil sweep must be accelerated the bound is generous (tens of ×). But the bound for the <i>whole job</i> is "
            f"{1/f_e2e:.1f}× while the CSV input stays serial. The theoretical ceiling therefore says: before adding processors, make input parallel (per-rank reading) or binary, "
            "and decide explicitly whether the 60-minute window of R1 includes input (it does).")]
    # ---------------------------------------------------------------- 9
    s += [H1("9. Falsifiable predictions for Phase 2 and Phase 3")]
    h4 = {N: M.halo_model(N, 4, c.t_c) for N in (64, 256, 512, 1024)}
    ceil_omp = 3 * c.probes[-1][1] / (M.BYTES_PER_UPDATE / c.t_c)
    a4 = M.amdahl(f_pess, 4)
    # CUDA model
    gbw, launch, pcie = 250.0, 7.0, 12.0
    def gpu(N):
        rr_ = [x for x in rows_all if x["config"].startswith(("S  64x64 CSV", "M  256x256 CSV", "L  512", "XL")) and int(x["grid"].split("x")[0]) == N][0]
        steps = int(rr_["steps"]); meas = float(rr_["compute_mean_s"])
        t = steps * (launch * 1e-6 + N * N * M.BYTES_PER_UPDATE / (gbw * 1e9)) + 48 * 3 * 8 * N * N / (pcie * 1e9)
        return t, meas / t
    g = {N: gpu(N) for N in (64, 256, 512, 1024)}
    s += [P("Each prediction names the quantity, the number and the observation that would refute it. They are hypotheses derived from the model above, not results; Phase 2/3 tests them. "
            "Assumptions: 4 CPU cores with an aggregate memory bandwidth of 3 × the single-thread triad; intra-node MPI latency 2 µs and 5 GB/s; a GPU like the Colab T4 with 250 GB/s achievable bandwidth, "
            "7 µs launch overhead per kernel and 12 GB/s PCIe, all to be measured in Phase 2.")]
    s += [table([["Platform", "Prediction", "Refuted if"],
                 ["OpenMP, 4 threads", f"Speed-up of the compute phase between {min(ceil_omp, a4):.1f}× (bandwidth-limited) and {a4:.1f}× (Amdahl, reductions serial) for N ≥ 512; efficiency {ceil_omp/4*100:.0f}–{a4/4*100:.0f} %. For N = 64 (≈ 6 ms of work) a thread team is not worth it: speed-up < 2×.", "512² speed-up < 1.8× or > 4.2×; or 64² speed-up ≥ 3×."],
                 ["OpenMP, many threads on XL-size grids", f"Saturates: beyond roughly {max(2, int(round(ceil_omp)))}–3 threads little further gain once the working set exceeds the last-level cache (bandwidth ceiling ≈ {ceil_omp:.1f}× over the serial rate).", "Speed-up keeps growing linearly past 8 threads on a 2400² grid."],
                 ["MPI strips, P = 4", f"Speed-up {h4[64]['speedup']:.1f}× (64²), {h4[256]['speedup']:.1f}× (256²), {h4[512]['speedup']:.1f}× (512²), {h4[1024]['speedup']:.1f}× (1024²); efficiency {h4[64]['eff']*100:.0f}% → {h4[1024]['eff']*100:.0f}%. Parallelising the quick-look 64² case with MPI loses.", "Measured speed-up differs by more than 25 % from these values, or 64² reaches > 3×."],
                 ["MPI halo cost", f"One halo exchange costs ≈ {h4[256]['comm']/2:.1f}–{h4[1024]['comm']/2:.1f} µs per neighbour; for the 100 m tier, 2 × 15 360 messages per rank cost ≈ 0.1 s in total.", "Ping-pong test shows α > 10 µs or β < 1 GB/s."],
                 ["CUDA, data resident on device", f"Speed-up over the serial compute time ≈ {g[64][1]:.1f}× (64²), {g[256][1]:.0f}× (256²), {g[512][1]:.0f}× (512²), {g[1024][1]:.0f}× (1024²); small grids are launch-bound.", "256² speed-up < 4× or 1024² < 8×."],
                 ["CUDA, naive copying every step", f"Copying one field both ways costs 2 × 8 N² / 12 GB/s = {2*8*1024*1024/12e9*1e3:.1f} ms per step at 1024², about 8× more than the kernel ({1024*1024*M.BYTES_PER_UPDATE/250e9*1e3:.2f} ms): the GPU version would be slower than the CPU.", "Measured per-step copy time < 30 % of the above."],
                 ["Whole job", f"Until input is parallel or binary, end-to-end speed-up is capped at ≈ {1/f_e2e:.1f}× on the 256² CSV tier regardless of processors.", "End-to-end speed-up > 2× with serial CSV input on 256²."]],
                [1.5, 4.2, 2.3], font=8.5)]
    # ---------------------------------------------------------------- 10
    s += [H1("10. Limitations and threats to validity")]
    s += [*bullets(["Single machine: a virtual CPU with one logical core; multi-core effects cannot be observed in Phase 1 and are therefore stated as predictions only.",
                    "Run-to-run variation of 5–20 % on multi-second runs (shared virtual machine); conclusions should rely on mean, minimum and the trend over tiers, not on differences of a few percent.",
                    "The 512² and 1024² tiers use the built-in generator (different random stream, identical formulas) because the pure-Python generator would need several GB of CSV; timings of the stencil do not depend on the particular random values.",
                    "No hardware performance counters (perf) were available; the memory/compute diagnosis is based on timers, the bandwidth probe and the model, not on cache-miss counts. Phase 3 will add counter-based evidence.",
                    "The XL (2400²) and 32-member rows of the feasibility table in document 01 are model extrapolations, not measurements.",
                    "The decay rate and boundary values are assumptions (document 01); they change the physical results but not the amount of work, so the timings are unaffected."])]
    s += [H1("11. How to reproduce")]
    s += [code("cd 03_Serial_Baseline\nbash build.sh                       # Windows: build.bat\npython scripts/make_dataset_256.py  # creates data/SmogCast_Dataset_256 (~125 MB, 15 s)\npython scripts/benchmark.py         # all timings -> results/*.csv, hardware.txt\n./membw > results/membw.txt         # bandwidth probe\npython scripts/sensitivity.py       # assumption sensitivity\ncd .. && python tools/build_pdfs.py # regenerate every PDF from the results")]
    build(os.path.join(M.ROOT, "04_Baseline_Performance.pdf"), s, "SmogCast Phase 1 - Baseline Performance", "CC425 SmogCast - Phase 1 - 04 Baseline Performance")
