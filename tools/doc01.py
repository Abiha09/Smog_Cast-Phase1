import csv, os
from reportlab.platypus import PageBreak, Spacer
from reportlab.lib.units import cm
from pdfkit import *
import model as M
import figures as F


def story():
    c = M.Calib()
    sens = M.read_csv(os.path.join(M.RES, "sensitivity.csv"))
    s = cover("SmogCast: a 48-hour smog forecast for Lahore", "Complex Computing Problem 1 - Phase 1: Analyze and Establish the Baseline",
              "Deliverable 1 of 4: Problem Analysis (activity A1.1)")
    # ------------------------------------------------------------------ 1
    s += [H1("1. Problem description and project objective"), H2("1.1 The problem in our own words")]
    s += [P("Every evening at 6:00 pm the city's air-quality cell receives the wind forecast for the next 48 hours. By 8:00 pm it must publish a public advisory that includes, "
            "for each of the nine districts of the Lahore region, a yes/no answer to <i>should schools close?</i> A wrong answer is expensive in both directions: a false alarm costs "
            "children lost school days, a false all-clear on a hazardous day exposes them to dangerous air. The computing job that supports this decision must therefore be "
            "<b>fast</b> (the whole run, including input and output, has to finish in 60 minutes so that officials get one hour to review it), <b>detailed enough</b> to show hotspots near "
            "schools and clinics, and <b>honest about uncertainty</b>."),
          P("SmogCast is the program that produces the forecast. It divides a 120 km × 120 km region around Lahore into a square grid of cells. Every cell stores one number, the "
            "PM2.5 concentration in µg/m³. The program then moves time forward in small steps. In each step four things happen to the pollution in every cell: the wind "
            "<b>carries</b> it to the downwind neighbour (advection), it <b>spreads</b> into neighbouring cells (diffusion), a small part <b>disappears</b> (decay), and the sources "
            "<b>add</b> more (emission from traffic, industry, kilns). Smoke from crop burning additionally <b>enters through the boundary</b> of the region. "
            "A helpful picture is a drop of milk in a slowly flowing cup of tea: it is dragged along by the flow, it blurs outwards, and a tap keeps adding fresh milk at some spots."),
          P("<b>Intended output</b> (requirement R5): for every simulated hour the district means and maxima, the population-weighted exposure, the number of cells above 150 and 250 µg/m³ "
            "and the 20 worst hotspot cells; at the end a 1 km exceedance-probability map for the public app (needs an ensemble of at least 16 members) and a two-page advisory brief. "
            "The same program, written serially first and then with OpenMP, MPI and CUDA, is also the vehicle for the course question: <i>which grid resolution, ensemble size and platform give a "
            "defensible forecast inside the time and resource limits?</i>")]
    s += [H2("1.2 Key concepts")]
    s += [table([["Concept", "Meaning in SmogCast"],
                 ["PM2.5", "Airborne particles ≤ 2.5 µm in diameter; concentration in µg/m³. Advisory thresholds: 150 and 250 µg/m³."],
                 ["Grid / cell", "The region cut into N × N square cells of side Δx. One double per cell per field."],
                 ["Time step Δt", "One update of all cells. Limited by numerical stability; rounded so that an integer number of steps fills one hour."],
                 ["Five-point stencil", "A cell's new value depends on its own old value and its north, south, east and west neighbours."],
                 ["Advection / diffusion / decay / emission", "Transport by wind / spreading (coefficient K = 50 m²/s) / loss at rate λ / sources S(x, y, t)."],
                 ["Ensemble member", "One complete run with slightly perturbed winds; many members give the probability of exceeding a threshold."],
                 ["Halo (ghost) cell", "A copy of a neighbour's boundary value needed to update the edge of one's own block."]], [2.2, 6])]
    s += [H2("1.3 The model we implement")]
    s += [P("The brief gives the governing equation and the discrete update; no derivation is required:"),
          P("∂C/∂t + u ∂C/∂x + v ∂C/∂y = K (∂²C/∂x² + ∂²C/∂y²) − λC + S(x, y, t)", "left"),
          P("C<super>n+1</super><sub>i,j</sub> = C<super>n</super><sub>i,j</sub> + Δt [ K (C<sub>i+1,j</sub> + C<sub>i−1,j</sub> + C<sub>i,j+1</sub> + C<sub>i,j−1</sub> − 4C<sub>i,j</sub>) / Δx² − A<sub>i,j</sub> − λ C<sub>i,j</sub> + S<sub>i,j</sub> ]", "left"),
          P("with first-order <b>upwind</b> advection: A = u (C<sub>i,j</sub> − C<sub>i,j−1</sub>)/Δx if u ≥ 0, otherwise u (C<sub>i,j+1</sub> − C<sub>i,j</sub>)/Δx, and the same for v along the rows. "
            "The explicit scheme is stable only if Δt ≤ 0.9 / ( (|u|<sub>max</sub> + |v|<sub>max</sub>)/Δx + 4K/Δx² ); we round Δt down so that 3600/Δt is an integer. "
            "Emissions arrive in µg/m³ per hour and are divided by 3600 to give a per-second source.")]
    s += [H2("1.4 Problem size: the work table, verified")]
    rows = [["Tier", "Δx", "Grid", "Δt (s)", "Steps / hour", "Steps / 48 h", "Updates / member", "One field"]]
    for nm, dx, N in M.ccp_tiers():
        p = M.plan(N, umax=3, vmax=3)
        rows.append([nm, f"{dx} m", f"{N} × {N}", f"{p['dt']:.3f}", p["sph"], f"{p['steps']:,}", f"{p['updates']:.2e}", f"{p['field_mb']:.1f} MB"])
    s += [P("Using the stability formula with |u|, |v| ≤ 3 m/s and K = 50 m²/s we reproduced the brief's table exactly (the serial program prints it with <font face='Courier'>./serial --plan_table --umax 3 --vmax 3</font>):"),
          table(rows, [0.8, 1, 1.3, 1, 1, 1.2, 1.5, 1.1]),
          P("Halving Δx from 100 m to 50 m multiplies the number of cells by 4 <i>and</i> the number of steps by 2.5, i.e. the work by 10. In general the work grows like N³ (Figure 1) "
            "although the data grow like N². This is the first reason why no single requirement can simply be maximised.")]
    s += [figure(F.fig_work(c), 15.5, "Figure 1: Work per member vs. grid size (left) and the serial time estimate for tier/ensemble combinations (right; model of document 04).")]
    s += [H2("1.5 What Phase 1 must deliver")]
    s += [P("Phase 1 (8 marks) covers problem formulation (A1.1, this document), the dependency analysis and decomposition design (A1.2, document 02), the verified serial baseline "
            "(A1.3, folder 03_Serial_Baseline) and its characterisation (A1.4, document 04). The serial program is the <b>reference</b> against which every Phase 2 version will be judged.")]
    # ------------------------------------------------------------------ 2
    s += [H1("2. Stakeholder analysis")]
    s += [table([["Stakeholder", "What they need", "What that means for the computation", "Conflicts with"],
                 ["Air-quality cell (client)", "A timely, defensible advisory with stated uncertainty.", "Run finishes inside 60 min (R1); ensemble ≥ 16 members (R3); output products R5, R7.", "Budget limits on ensemble size and resolution."],
                 ["School Education Department", "A yes/no per district by 8 pm; false alarms cost school days.", "District-level probability above 150/250 µg/m³ and a clear decision rule; few false positives.", "Health authorities' preference for caution."],
                 ["Hospitals and health department", "Early warning and hotspot locations near clinics and schools.", "Fine grid (≤ 100 m) near schools/clinics; top-20 hotspots each hour.", "Coarse grids blur hotspots; fine grids are slow."],
                 ["Citizens (public app)", "Simple, honest maps; never a false all-clear.", "1 km exceedance-probability map; uncertainty displayed, not hidden.", "Officials' wish for one single number."],
                 ["Industry, brick kilns, traffic police", "Emission curbs only when evidence justifies them.", "Result must be reproducible and defensible (R4); sensitivity to assumptions documented.", "Precautionary closures and curbs."],
                 ["University computing centre", "Node-hours within the fair-share cap; GPU guaranteed for 30 min only.", "Total cost = cells × steps × members; GPU phase ≤ 30 min (R6).", "Every request for more resolution or more members."]],
                [1.4, 1.6, 2.2, 1.5])]
    # ------------------------------------------------------------------ 3
    s += [H1("3. Requirements, conflicts and the trade-off space")]
    s += [H2("3.1 Requirements")]
    s += [table([["ID", "Requirement (from the brief)", "Mainly demanded by"],
                 ["R1 Timeliness", "Full 48-hour product within 60 minutes wall-clock on the course platform, including input and output.", "Client, schools"],
                 ["R2 Resolution", "100 m or finer near schools; 250 m acceptable for district statistics.", "Hospitals, schools"],
                 ["R3 Uncertainty", "At least 16 ensemble members; probability of exceeding 150 and 250 µg/m³.", "Client, citizens"],
                 ["R4 Correctness", "Every parallel version matches the serial baseline within a defined, justified tolerance; rounding-induced threshold flips are handled explicitly.", "Client, industry"],
                 ["R5 Outputs", "Hourly district statistics, population-weighted exposure, top-20 hotspots, 1 km exceedance-probability map.", "All"],
                 ["R6 Resources", "Stay within the node-hour cap; GPU available for only 30 minutes of the window.", "Computing centre"],
                 ["R7 Communication", "Two-page advisory brief with honest uncertainty.", "Officials, citizens"]], [1.2, 4.5, 1.5])]
    s += [H2("3.2 Where the requirements collide")]
    s += [table([["Conflict", "Why it is a real conflict (with numbers)"],
                 ["R1 vs R2", "Work grows like N³. Going from 250 m to 100 m multiplies the cell updates per member by 18.3 (1.2 × 10⁹ → 2.2 × 10<super>10</super>); to 50 m by 183."],
                 ["R2 vs R3 vs R1", "Each ensemble member costs a full run, so 16 → 32 members doubles the cost. At the XL tier 32 members are 7.1 × 10¹² updates."],
                 ["R1, R3, R6 (GPU window)", "The GPU may only be used for 30 min of the 60-minute window; the rest of the work must run on CPU nodes under a node-hour cap."],
                 ["R4 vs performance", "Optimisations that reorder floating-point operations (reductions, fused multiply-add on GPU) change the last bits and can flip a cell across 150 or 250 µg/m³."],
                 ["Schools vs health authorities", "Decision threshold: a low probability threshold triggers more closures (health safe, school days lost), a high one fewer. The model cannot settle this; it can only provide the probabilities."],
                 ["Citizens vs officials", "A single number is simple but hides uncertainty; the exceedance-probability map is honest but harder to act on (R7)."]], [1.5, 5.7])]
    s += [H2("3.3 The quantified trade-off space")]
    mem = [1, 16, 32]
    rows = [["Tier", "Members", "Updates", "Estimated serial time", "Speed-up needed for 60 min", "…for 30 min (GPU window)"]]
    for nm, dx, N in M.ccp_tiers():
        for k in mem:
            u = M.plan(N, umax=3, vmax=3)["updates"] * k
            t = u * c.t_update(N)[0] * 1e-9
            rows.append([nm if k == 1 else "", k, f"{u:.2e}", (f"{t:.0f} s" if t < 600 else f"{t/3600:.2f} h"), f"{max(1, t/3600):.1f}×" if t > 3600 else "none (fits serially)", f"{max(1, t/1800):.1f}×" if t > 1800 else "none"])
    s += [table(rows, [0.7, 0.9, 1.2, 1.5, 1.7, 1.6]),
          P(f"<i>Estimate basis:</i> cost per cell update from the measured serial baseline (section 7 of document 04: compute-bound {c.t_c:.2f} ns on cache-resident grids, memory-bound ≈ "
            f"{c.t_update(2400)[0]:.1f} ns once the working set exceeds the caches), applied to the brief's work table. Input/output, post-processing and communication are not included, so the "
            "real requirement is higher. The numbers come from the machine named in document 04; on a slower lab machine every row grows proportionally."),
          P("<b>Reading the table.</b> Even before any parallel code exists, it shows that the conflict R1/R2/R3/R6 is real only at the largest corner: the XL tier (50 m) with 32 members needs "
            f"roughly {M.plan(2400, umax=3, vmax=3)['updates']*32*c.t_update(2400)[0]*1e-9/3600:.1f} serial hours, i.e. a speed-up of ≈ "
            f"{M.plan(2400, umax=3, vmax=3)['updates']*32*c.t_update(2400)[0]*1e-9/3600:.0f}× just to reach the 60-minute window, and the GPU cannot carry more than half of the window. "
            "The L tier (100 m) with 16 members is the contested middle: close to the limit serially, comfortably inside it with parallel hardware. "
            "A <b>nested design</b> (50 m only over the ≈ 24 km × 24 km city core, 250 m elsewhere) needs about 1 × 10<super>10</super> updates per member instead of 2.2 × 10¹¹ "
            "(back-of-envelope, ignoring coupling and time-step sub-cycling), i.e. roughly 20× less work for the same resolution where schools and clinics are. "
            "This is the most promising way out of the conflict and is carried into Phase 3 as a candidate.")]
    # ------------------------------------------------------------------ 4
    s += [H1("4. Measurable acceptance criteria")]
    ver = "PASS (see 03_Serial_Baseline/results/verification_log.txt)"
    s += [table([["ID", "Criterion", "Metric and target", "How and when verified"],
                 ["AC-1 (R1)", "Timeliness", "End-to-end wall-clock (input + compute + output) of the chosen configuration ≤ 3600 s; minimum of ≥ 3 repetitions reported.", "Phase 3 decision study; timing method of document 04 reused."],
                 ["AC-2 (R2)", "Resolution", "Δx ≤ 100 m in the districts containing schools and clinics (full or nested grid); Δx ≤ 250 m elsewhere.", "Phase 3; stated in the decision memo."],
                 ["AC-3 (R3)", "Uncertainty", "≥ 16 members; exceedance-probability maps for 150 and 250 µg/m³; probability resolution 1/M.", "Serial program already supports --members M (tested with 4 and 16)."],
                 ["AC-4 (R4)", "Correctness", "Parallel vs serial: |Δ| ≤ 1e-9 + 1e-9·|C| on every cell and every hourly statistic; threshold counts equal. Borderline cells (|C − thr| < 1e-6 µg/m³) are listed, never hidden.", "Phase 2 automated test matrix (verify/compare_outputs.py is ready)."],
                 ["AC-5 (R5)", "Outputs", "Files for hourly district mean/max (9 × 48), population-weighted exposure, cells above both thresholds, top-20 hotspots, final field, probability map.", "Serial program produces all of them (sample_output/)."],
                 ["AC-6 (R6)", "Resources", "GPU wall-time ≤ 1800 s; node-hours ≤ cap (value to be obtained from the computing centre).", "Phase 3."],
                 ["AC-7 (R7)", "Advisory brief", "≤ 2 pages; probability maps with a stated uncertainty; decision rule explicit.", "Phase 3."],
                 ["AC-8", "Verified baseline (gate)", "Self-tests T1–T5 pass; serial matches an independent NumPy implementation to ≤ 1e-9 (relative) on 64² and 256²; three runs give identical output.", ver + " - achieved."],
                 ["AC-9", "Stability", "Δt ≤ 0.9 / (…) on every tier; no negative concentrations; field stays bounded.", "Self-test T5 (stable at 0.9, blow-up at 1.8); full runs completed on 64², 256², 512², 1024²."],
                 ["AC-10", "Reproducibility", "One-command build and run, fixed seed 42, fixed inputs, README reproduces every reported number.", "run_sample.sh / run_sample.bat; scripts/benchmark.py."]],
                [0.9, 1.1, 3.4, 2.4])]
    # ------------------------------------------------------------------ 5
    s += [H1("5. Assumptions and their justification")]
    s += [P("The brief and the dataset guide leave several things open (this is deliberate: requirement or cause of a problem is ill defined, NCEAC characteristic 9). "
            "Every assumption is a named, configurable parameter of the serial program (config.txt) so that it can be changed and its effect measured.")]
    s += [table([["#", "Assumption", "Why it is reasonable", "How it is tested"],
                 ["A1", "The instructor's generator stands in for the course data. 64² is used for development/correctness, 256² for tier-M-like timing, 512² and 1024² (built-in generator, same formulas, different random stream) for scaling only.", "The guide's own size table (section 8) proposes these sizes; the CCP's 120² … 2400² tiers are too large to generate with the pure-Python generator.", "256² checked against NumPy; the built-in generator is never used for correctness claims."],
                 ["A2", "The N × N grid covers the 120 km × 120 km region: Δx = 120 000 m / N (1875 m for 64², 469 m for 256²).", "Keeps the region fixed as in the brief so that finer grids mean smaller Δx and therefore smaller Δt (work grows like N³).", "dx can be overridden (--dx); work table reproduced exactly for Δx = 1000/250/100/50 m."],
                 ["A3", "Wind bounds used in the Δt limit are the dataset's analytic maxima, |u| ≤ 3.4 and |v| ≤ 1.8 m/s (the brief assumes ≤ 3 m/s).", "The generator's u = 2.5 + 0.5 sin + noise + 0.2 sin can reach 3.4; a Δt based on 3 m/s would be unstable.", "The program aborts if the data exceed the bounds; T5 shows instability above the limit."],
                 ["A4", "Wind and emission are constant within each hour; temperature and humidity are read but not used.", "The brief's equation contains no temperature or humidity term; hourly records are the finest resolution in the data.", "-"],
                 ["A5", "The dataset hour index is the hour of the day (the generator's diurnal cycles start at hour 0). The 6 pm start of the real scenario is not modelled.", "Only relative timing matters for the computing study.", "burn_peak_hour is configurable."],
                 ["A6", "Decay rate λ = 2 × 10<super>-5</super> s<super>-1</super> (e-folding time ≈ 13.9 h).", "The brief names λ but gives no value; fine-particle removal timescales are hours to about a day.", "Sensitivity runs λ = 1e-5 and 4e-5 (section 7)."],
                 ["A7", "Boundary rule: where the wind points into the domain the ghost cell takes an inflow value (background 60 µg/m³; on the crop-burning face an additional diurnal pulse of amplitude 120 µg/m³ peaking at hour 20); where it points out, zero gradient. The burning face is the <b>west</b> face (column 0).", "The brief puts the crop-burning band on the eastern boundary, but the generated wind is u ≥ 1.6 m/s everywhere (toward higher columns), so smoke can only enter through column 0. An east-face band would never enter the domain.", "Sensitivity runs: pulse 0/60/120/180, background 30/60/90, east face (section 7). To be confirmed with the instructor."],
                 ["A8", "Nine districts are 3 × 3 equal blocks; the population grid is a smooth synthetic proxy (100 … 1000 people per cell, peaked in the centre).", "The dataset contains neither a district mask nor a population grid; both are needed for R5.", "Replace by instructor files when available; the structure of the reductions does not change."],
                 ["A9", "Ensemble: member 0 is the unperturbed control; members m > 0 scale wind speed and emissions by independent uniform factors in ±10 % (seeded). The Δt bound includes ×1.1 when members > 1.", "The brief mentions perturbed winds for up to 32 members but the generator provides only one.", "pert is configurable; the member spread is written to ensemble_members.csv."],
                 ["A10", "All sums are accumulated in fixed row-major order; hotspot ties are broken by the lower row-major index.", "Makes the serial reference deterministic and defines what 'the' reference value is.", "Three runs give bit-identical output."],
                 ["A11", "Forecast accuracy target (not given): district means within 5 % and ≥ 99 % agreement of cell classification above 150 µg/m³ between a candidate configuration and the finest affordable one.", "Gives Phase 3 a testable criterion for resolution/ensemble choices.", "Phase 3 convergence study."],
                 ["A12", "At least 16 members; 32 only if the extra cost is justified. Standard error of an exceedance probability is √(p(1−p)/M): at p = 0.5 it is 0.125 for M = 16 and 0.088 for M = 32.", "Quantifies what the extra members buy.", "Phase 3."],
                 ["A13", "All fields are double precision.", "The brief's field-size table is in doubles, and the tolerance 1e-9 would not survive single precision.", "-"]],
                [0.5, 3.3, 2.6, 1.9], font=8.5)]
    # ------------------------------------------------------------------ 6
    s += [H1("6. Open questions and discrepancies to raise with the instructor")]
    s += [table([["Topic", "What we found", "Our working choice"],
                 ["Team size", "The CCP brief says 4–5 students, the phase guidelines say 2–4.", "Follow the instructor's instruction for our group."],
                 ["Input files", "The guide specifies no filename or link.", "We use the generator's own names: initial_conditions.csv, hourly_forcing.csv, metadata.json (unmodified)."],
                 ["Crop-burning side", "Brief: eastern boundary. Generated wind blows toward higher column index.", "Assumption A7 (west face, configurable)."],
                 ["Wind bound", "Brief: |u|,|v| ≤ 3 m/s. Generator: up to 3.4 and 1.8 m/s.", "Assumption A3."],
                 ["Districts, population, ensemble", "Not part of the generated data.", "Assumptions A8, A9."],
                 ["Decay rate, boundary values", "Not given.", "Assumptions A6, A7 (the results depend strongly on them, section 7)."],
                 ["Resource limits", "Node-hour cap and GPU booking details not stated.", "Obtain before Phase 3."],
                 ["Reference test", "The brief mentions an instructor reference test for the serial baseline.", "We built our own gate (AC-8): independent NumPy re-implementation + physics self-tests; ready to run the instructor's test when it is provided."]],
                [1.4, 3, 3])]
    # ------------------------------------------------------------------ 7
    s += [H1("7. Sensitivity of the headline result to the open assumptions")]
    s += [P("We ran the serial program on the 64 × 64 instructor dataset and changed one assumption at a time (script scripts/sensitivity.py). The table shows the state at hour 48.")]
    rows = [["Case", "Pop.-weighted exposure (µg/m³)", "Max (µg/m³)", "Cells > 150", "Cells > 250", "Peak max, any hour"]]
    for r in sens:
        rows.append([r["case"], r["exposure_h48"], r["max_h48"], r["cells_gt_150_h48"], r["cells_gt_250_h48"], r["peak_max_any_hour"]])
    s += [table(rows, [3.2, 1.3, 0.9, 0.9, 0.9, 1.1])]
    b = sens[0]; z = [r for r in sens if r["case"].startswith("no crop")][0]; hi = [r for r in sens if "stronger" in r["case"]][0]
    s += [P(f"<b>Finding.</b> The number of cells above the 150 µg/m³ advisory threshold at hour 48 ranges from {z['cells_gt_150_h48']} (no burning pulse) through {b['cells_gt_150_h48']} (baseline) to "
            f"{hi['cells_gt_150_h48']} (strong pulse), out of 4096 cells. Population-weighted exposure moves between {z['exposure_h48']} and {hi['exposure_h48']} µg/m³. The boundary inflow therefore decides "
            "whether the advisory says <i>close schools</i> or not. This is exactly the 'requirement identification' difficulty of the brief: the quantity that matters most is the one that is least specified. "
            "Consequences for the project: (i) the assumption values must be fixed with the instructor before Phase 2 comparisons; (ii) conclusions in Phase 3 must be stated together with this sensitivity; "
            "(iii) parallel versions are verified against the serial baseline for the <i>same</i> assumption values, so correctness (R4) is independent of them.")]
    # ------------------------------------------------------------------ 8
    s += [H1("8. Status of the Phase 1 gate")]
    s += [P("The serial baseline passes the five self-tests (uniform field preserved, exact pure decay, mass conservation, in-place hazard demonstrated, stability limit confirmed), agrees with the "
            "independent NumPy implementation to a relative error of about 2 × 10<super>-12</super> on 64² and 256², produces identical checksums in repeated runs, and reproduces the brief's work table. "
            "Evidence: 03_Serial_Baseline/results/verification_log.txt. The serial program may therefore be used as the Phase 2 reference.")]
    build(os.path.join(M.ROOT, "01_Problem_Analysis.pdf"), s, "SmogCast Phase 1 - Problem Analysis", "CC425 SmogCast - Phase 1 - 01 Problem Analysis")
