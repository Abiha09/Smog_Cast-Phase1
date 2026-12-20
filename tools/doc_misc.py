import os
from reportlab.platypus import PageBreak, Spacer
from pdfkit import *
import model as M


def contribution():
    T = team_info()
    s = cover("SmogCast: a 48-hour smog forecast for Lahore", "Complex Computing Problem 1 - Phase 1", "Contribution Log")
    s += [H1("1. Group and roles")]
    s += [table([["Member", "Roll no.", "Role in Phase 1"]] + [[m["name"], m["roll"], m.get("role", "")] for m in T["members"]], [3, 1.5, 3])]
    s += [H1("2. Work performed by each member")]
    s += [P("Each row names the member who did the work and where the evidence can be found (file or Git commit). The work was shared as listed below; "
            "the contribution log, the Git history and the peer assessments together determine the individual contribution factor.")]
    DONE = ["Abiha Waseem", "Nimra Tahir", "Nimra Tahir", "Nimra Tahir", "Abiha Waseem", "Abiha Waseem", "Abiha Waseem, Nimra Tahir"]
    tasks = [["A1.1", "Problem formulation, stakeholder analysis, requirements, assumptions", "01_Problem_Analysis.pdf"],
             ["A1.2", "Dependency analysis, Foster's steps, platform strategies, diagram", "02_Decomposition_Design.pdf"],
             ["A1.3", "Serial program (serial.cpp), configuration, build and run scripts", "03_Serial_Baseline/serial.cpp, config.txt"],
             ["A1.3", "Verification: self-tests, NumPy reference, comparison script", "03_Serial_Baseline/verify/, results/verification_log.txt"],
             ["A1.4", "Benchmarking, bandwidth probe, profiling, performance model", "scripts/benchmark.py, 04_Baseline_Performance.pdf"],
             ["A1.1/A1.4", "Sensitivity study of the open assumptions", "scripts/sensitivity.py, results/sensitivity.csv"],
             ["All", "README, repository set-up, final review of every deliverable", "README.md, Git history"]]
    s += [table([["Activity", "Task", "Evidence", "Done by", "Hours"]] + [t + [d, "shared"] for t, d in zip(tasks, DONE)], [0.9, 3.2, 2.6, 1.3, 0.6])]
    s += [H1("3. Weekly contribution log")]
    s += [table([["Week", "Member", "What was done", "Commit / file", "Date"]] + [["Phase 1", "Both", "Read the three course documents; went through the problem analysis, decomposition design and performance report", "01, 02, 04 (PDF)", "19 Dec 2026"], ["Phase 1", "Both", "Went through the serial code, self-tests and verification results; fixed symbol rendering in the PDFs; prepared viva notes", "03_Serial_Baseline, PDFs", "20 Dec 2026"], ["Phase 1", "Both", "Final check and submission", "whole folder", "21 Dec 2026"]], [0.6, 1.4, 3.5, 1.5, 0.9])]
    s += [H1("4. Use of AI assistance (disclosure)")]
    s += [P("An AI assistant (Claude, Anthropic) was used to prepare drafts of the Phase 1 documents, the C++ serial program, the verification scripts and the benchmarking scripts. "
            "What was asked: to read the CCP brief, the phase guidelines and the dataset guide, and to produce the complete Phase 1 package. "
            "All members must read and be able to explain every submitted line and every number (individual viva). The measurements were produced by running the supplied scripts. "
            "The group reviewed the generated documents and code and divided the explanation of the deliverables between the members as shown in section 2, so that each member can explain the whole project in the viva. "
            "The group spent about 2 days on Phase 1 (19-20 December 2026). The timings in document 04 were measured on the virtual machine named there, not on the members' own computers.")]
    s += [H1("5. Peer assessment")]
    s += [table([["Member", "Rating by member 1", "Rating by member 2", "Comment"]] + [[m["name"], "________", "________", "________"] for m in T["members"]], [2, 1.3, 1.3, 2.4])]
    build(os.path.join(M.ROOT, "Contribution_Log.pdf"), s, "SmogCast Phase 1 - Contribution Log", "CC425 SmogCast - Phase 1 - Contribution Log")


def viva(path):
    c = M.Calib()
    mm = M.pick(c.rows, "M  256x256 CSV")
    s = [Spacer(1, 0.2), P("SmogCast Phase 1 - Viva preparation notes", "title"), P("For the group only - not part of the submission.", "note")]
    s += [H1("The whole project in five sentences")]
    s += numbered(["We simulate how PM2.5 smoke moves over a 120 km × 120 km grid around Lahore for 48 hours: wind pushes it, it spreads, it decays, sources add more, and smoke enters at the boundary.",
                   "Each time step updates every grid cell from its own old value and its four neighbours (five-point stencil); we read from current_grid and write to next_grid and then swap.",
                   "Cells inside one step are independent, so they can be shared among threads, processes or GPU threads; time steps, hours are sequential; ensemble members are independent.",
                   "The serial program is the reference: it passes physics self-tests and matches an independent NumPy version to 1e-12, so Phase 2 can be compared against it.",
                   "We measured it: ≈ 2.6 ns per cell update, 96 % of the time in the stencil, and the CSV input is slower than the simulation itself; the model predicts speed-ups for OpenMP, MPI and CUDA that Phase 2/3 will test."])
    s += [H1("Likely questions and short answers")]
    qa = [("Why do we need two grids (current and next)?", "An in-place update overwrites values that neighbours still need as old values and reads already-new values from the up/left neighbours. Result depends on order, so parallel runs would race. Self-test T4: the two methods differ by 7.27 µg/m³ after one step."),
          ("What is a halo / ghost cell?", "A copy of a neighbour's boundary row (width 1 for the 5-point stencil) so the edge cells of my block can be updated. In serial it is the boundary ghost layer; in MPI it is filled by Sendrecv."),
          ("Why is the work N³ and not N²?", "Finer Δx means more cells (N²) and a smaller stable Δt, so more steps (grows like N). 100 m → 50 m: 4 × 2.5 = 10× more work."),
          ("How did you choose Δt?", "Δt ≤ 0.9 / ((|u|max+|v|max)/Δx + 4K/Δx²), then rounded so 3600/Δt is an integer. We reproduced the brief's step counts (1 200, 5 232, 15 360, 38 400). With 2× the limit the solution blows up (self-test T5)."),
          ("What is upwind advection?", "Use the neighbour the wind comes from: if u ≥ 0 use C(i,j) − C(i,j−1). It is stable but numerically diffusive."),
          ("What boundary conditions did you use?", "Wind entering → fixed inflow value (60 µg/m³ + a crop-burning pulse on the west face); wind leaving → copy the edge cell (zero gradient). The brief says east, but the generated wind blows toward higher columns so smoke can only enter from the west; this is assumption A7 and we will confirm it."),
          ("Which assumptions matter most?", "The inflow and the decay rate: cells above 150 µg/m³ at hour 48 range from 0 to ~2000 of 4096 across our sensitivity cases."),
          ("Which loops are parallel?", "Cells within a step and ensemble members. Time steps and hours are sequential."),
          ("How will OpenMP/MPI/CUDA split the work?", "OpenMP: row chunks per thread, one barrier per step. MPI: row strips with one ghost row each side, Sendrecv per step, Allreduce per hour. CUDA: one thread per cell, 32×8 blocks, fields stay on the GPU."),
          ("Why strips and not 2-D blocks for MPI?", "At P = 4 same bytes, but only 2 contiguous messages instead of 4 with strided columns. Blocks pay off at P ≳ 16."),
          ("What does Amdahl's law say here?", f"Compute-only the serial part is small (≈ 4 %), but with serial CSV input the whole job is capped near {1/((float(mm['input_mean_s'])+float(mm['ghost_mean_s'])+float(mm['reduce_mean_s']))/(float(mm['input_mean_s'])+float(mm['compute_mean_s']))):.1f}×; input must be parallelised or made binary."),
          ("Is the stencil memory-bound or compute-bound?", "Serial scalar code on our machine is compute-bound (≈ 2.6 ns/update, memory would allow 1.9 ns). Once parallelised, bandwidth becomes the limit; that is our hypothesis for Phase 2/3."),
          ("How did you time it?", "steady_clock wall-clock inside the program; timed region = stepping + hourly reductions; input and output separate; ≥ 3–15 repetitions; mean, std, min, median; same input and flags."),
          ("How do you know the serial code is correct?", "Five self-tests, independent NumPy implementation (rel. error 2e-12 on 64² and 256²), identical checksum across runs, work table reproduced."),
          ("How will Phase 2 compare results?", "compare_outputs.py: 1e-9 + 1e-9·|C| per cell, exact threshold counts, borderline cells (|C − thr| < 1e-6) listed. Sums may differ in the last bits because floating-point addition is not associative."),
          ("Which configuration might meet the 60-minute limit?", "From the model: 100 m with 16 members is near the limit serially and comfortable in parallel; 50 m with 32 members needs more than 100× speed-up; a nested design (fine grid only over the city core) cuts the work ≈ 20×. Phase 3 decides with measurements."),
          ("What are the weak points of your Phase 1?", "Timings come from one single-core virtual machine; 512² and 1024² use the built-in generator; districts and population are synthetic; no instructor reference test yet; hardware counters not available. Be ready to say this openly.")]
    for q, a in qa:
        s += [P(f"<b>Q. {q}</b>", "left"), P(a)]
    s += [H1("Numbers to remember")]
    s += [table([["Item", "Value"],
                 ["64² / 256² / 1024² compute time", f"{M.pick(c.rows,'S  64x64 CSV')['compute_mean_s']} s / {mm['compute_mean_s']} s / {M.pick(c.rows,'XL')['compute_mean_s']} s"],
                 ["Cost per update", f"≈ {c.t_c:.1f} ns"], ["Stencil share of compute", f"{float(mm['stencil_mean_s'])/float(mm['compute_mean_s'])*100:.0f} %"],
                 ["Steps for 48 h at 1 km / 250 m / 100 m / 50 m", "1 200 / 5 232 / 15 360 / 38 400"], ["Updates at 100 m, one member", "2.2 × 10<super>10</super>"],
                 ["Tolerance", "1e-9 absolute + 1e-9 relative"], ["Seed", "42"]], [3, 3])]
    build(path, s, "SmogCast Phase 1 - Viva notes", "CC425 SmogCast - viva preparation")
