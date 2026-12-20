import os
from reportlab.platypus import PageBreak, Spacer
from pdfkit import *
import model as M
import figures as F


def story():
    c = M.Calib()
    r1 = M.pick(c.rows, "S  64x64 CSV"); r4 = M.pick(c.rows, "S  64x64, 4"); r16 = M.pick(c.rows, "S  64x64, 16")
    m4 = float(r4["compute_mean_s"]) / float(r1["compute_mean_s"]); m16 = float(r16["compute_mean_s"]) / float(r1["compute_mean_s"])
    s = cover("SmogCast: a 48-hour smog forecast for Lahore", "Complex Computing Problem 1 - Phase 1: Analyze and Establish the Baseline",
              "Deliverable 2 of 4: Dependency Analysis and Decomposition Design (activity A1.2)")
    s += [H1("1. Dependency analysis")]
    s += [H2("1.1 Four nested loops, four different answers")]
    s += [P("The program is four nested loops. Parallelism exists only where iterations do not need each other's results.")]
    s += [table([["Loop", "Dependence", "Parallel?", "Evidence / reason"],
                 ["Ensemble member m", "None: each member is a complete independent run (own winds and emissions factors, own field).", "Yes, perfectly", f"Serial run time grows linearly with members ({m4:.1f}× for 4 members, {m16:.1f}× for 16 members, relative to one member, 64² tier)."],
                 ["Hour h (48)", "Forcing (u, v, e) changes each hour and the hourly reductions read the field at the end of the hour; hour h+1 starts from the field of hour h.", "No (sequential)", "True data dependence through the field."],
                 ["Time step n (25 … 800 per hour)", "C<super>n+1</super> is computed from C<super>n</super>: flow dependence between consecutive steps.", "No (sequential)", "Inherent to an explicit time integration."],
                 ["Cell (i, j) within one step", "Each cell reads 5 old values (itself and 4 neighbours) plus read-only u, v, e, and writes exactly one new value.", "Yes, if reads and writes use different arrays", "Self-test T4; see 1.2 and 1.3."]],
                [1.3, 3.2, 1.1, 2.4])]
    s += [figure(F.fig_stencil(), 14.5, "Figure 1: (a) the five-point stencil with separate current_grid and next_grid; (b) why an in-place row-major sweep reads already-overwritten neighbours.")]
    s += [H2("1.2 Why current_grid is read and next_grid is written")]
    s += [P("In step n every cell must see the values of step n. If cell (i, j) is overwritten immediately, two hazards appear:"),
          *bullets(["<b>Flow (read-after-write) hazard:</b> in a row-major sweep the up neighbour (i−1, j) and the left neighbour (i, j−1) have already been overwritten, so cell (i, j) would read step n+1 values from them but step n values from (i+1, j) and (i, j+1). The scheme silently becomes a different (Gauss–Seidel-like) method.",
                    "<b>Anti (write-after-read) hazard:</b> overwriting C(i, j) destroys a value that (i+1, j) and (i, j+1) still need as an <i>old</i> value. In a parallel run it depends on thread timing which version they see: a data race with non-reproducible results."]),
          P("With two buffers neither hazard exists: all reads come from current_grid, all writes go to next_grid, so every cell of the step can be computed in any order or simultaneously. "
            "After the sweep the two buffers are swapped by exchanging pointers (no copy). "
            "<b>Measured evidence:</b> self-test T4 applies one in-place step and one double-buffered step to the same field; they differ by 7.27 µg/m³ in the worst cell after a single step "
            "(03_Serial_Baseline/results/verification_log.txt). The same two-buffer pattern is what allows an MPI halo exchange and a GPU kernel to be correct without further locking.")]
    s += [H2("1.3 Other dependences")]
    s += [*bullets(["<b>Boundary cells.</b> Cells on the edge of the region need neighbours outside it. We store the field with a one-cell ghost layer and fill it before each step (inflow value if the wind enters, copy of the edge cell if it leaves). The O(N) fill is independent per boundary cell. This ghost layer is the same data structure an MPI halo exchange fills in Phase 2.",
                    "<b>Hourly reductions.</b> District sums and maxima, population-weighted sum, threshold counts and top-20 are reductions over all cells. Max, counts and top-20 (with the tie rule of assumption A10) are order independent and therefore exactly reproducible. Sums are mathematically associative but floating-point addition is not: a parallel sum differs from the serial one in the last bits (≈ 1e-16 relative). This is why acceptance criterion AC-4 uses a tolerance and why borderline threshold cells are reported.",
                    "<b>Time step.</b> Δt is one global constant derived from the wind bounds and Δx. Every process must use the same value; we compute it from configuration constants, so no communication is needed.",
                    "<b>Input data.</b> The hourly forcing is read-only after loading and can be shared (OpenMP), replicated or distributed by rows (MPI), or copied once per hour to the GPU. Ensemble members only apply scalar factors to it."])]
    s += [H1("2. Halo (ghost) cells")]
    s += [P("A <b>halo</b> or <b>ghost cell</b> is a copy of a boundary value that belongs to a neighbouring process's region and is needed to update the local boundary cells. "
            "For the five-point stencil with first-order upwind advection a cell needs its four direct neighbours only, so the <b>halo width is 1</b> and <b>corner (diagonal) cells are not needed</b>. "
            "A wider halo (width k) would allow k steps between exchanges at the price of redundant computation in the overlap; it is a Phase 3 optimisation candidate, not part of the baseline design.")]
    rows = [["Grid N × N", "Ranks P", "Strip: bytes per rank per step", "2-D blocks: bytes per rank per step", "Strip: messages", "Block: messages"]]
    for N, P_ in ((256, 4), (1024, 4), (1024, 16), (2400, 16)):
        import math
        q = int(math.isqrt(P_))
        rows.append([f"{N} × {N}", P_, f"2 × {N} × 8 = {2*N*8:,}", f"4 × {N//q} × 8 = {4*(N//q)*8:,}", 2, 4])
    s += [table(rows, [1.2, 0.8, 1.9, 2.0, 1.0, 1.0]),
          P("For P = 4 both layouts move the same number of bytes (2N doubles), but strips need only two messages of contiguous memory, while blocks need four, two of them strided (column halos must be packed). "
            "Blocks win only for larger P (at P = 16 they move half the data). This is the basis of the choice in section 5.")]
    s += [H1("3. Foster's four steps applied to SmogCast")]
    s += [table([["Step", "Question", "Our answer for SmogCast"],
                 ["1 Partitioning", "What are the smallest independent tasks?", "<b>Data decomposition:</b> one task per cell per time step (N² tasks, each ≈ 20 floating-point operations). <b>Second dimension:</b> one task per ensemble member. <b>Functional tasks:</b> stencil update, boundary fill, hourly reductions, input, output."],
                 ["2 Communication", "Who needs whose data?", "<b>Local:</b> a task needs the 4 neighbouring cells; across a partition border this is the halo exchange every step (2 neighbours for strips). <b>Global:</b> hourly reductions (SUM of 9 district sums, population numerator and 2 threshold counts; MAX of 9 district maxima and the global maximum; merge of the top-20 lists). <b>Ensemble:</b> a single reduction of exceedance counts at the end."],
                 ["3 Agglomeration", "Which tasks are merged into bigger ones?", "Cell tasks are far too small (a cell update costs ≈ 2.6 ns; a message ≈ µs), so cells are merged into <b>blocks of contiguous rows</b>: N/P rows per thread or rank, a 32 × 8 tile per CUDA block. Reductions are done once per hour, not per step. Ensemble members are kept whole."],
                 ["4 Mapping", "Which task runs where?", "OpenMP: static schedule of row chunks to threads (equal work, first-touch initialisation for NUMA). MPI: rank r owns a contiguous strip; if N is not divisible by P the first N mod P ranks get one extra row. CUDA: tiles to thread blocks, blocks to streaming multiprocessors by the hardware scheduler. Ensemble: members to MPI groups or CUDA streams."]],
                [1.2, 1.5, 5.3])]
    s += [H1("4. Grid partitioning diagram")]
    s += [figure(F.fig_partition(), 16.3, "Figure 2: Proposed partitionings. (a) OpenMP threads share one grid and own row chunks; (b) MPI strips with one ghost row on each interior side (chosen); (c) 2-D blocks (rejected for the first implementation); (d) one CUDA tile with its one-cell halo.")]
    s += [H1("5. Proposed strategy for each platform")]
    s += [H2("5.1 OpenMP (shared memory)")]
    s += [*bullets(["<b>Data:</b> two padded arrays (current, next) plus read-only u, v, e shared by all threads; pointers swapped after each step.",
                    "<b>Work division:</b> one parallel region around the whole time loop; <font face='Courier'>#pragma omp for schedule(static)</font> over rows i, the inner j loop left for the compiler to vectorise. Each thread writes only its own rows of next, so there are no races.",
                    "<b>Synchronisation:</b> the implicit barrier at the end of each omp for is exactly the step boundary (one barrier per step). Barrier cost ≈ 1–5 µs × 15 360 steps (100 m tier) ≈ 0.02–0.08 s, negligible against minutes of work.",
                    "<b>Reductions:</b> OpenMP array-section reductions (<font face='Courier'>reduction(+: dsum[:9], dcnt[:9]) reduction(max: dmax[:9])</font>) for district statistics and threshold counts; per-thread top-20 lists merged by one thread (20 × T entries).",
                    "<b>Expected limit:</b> memory bandwidth once the working set (5 arrays × 8 N² bytes) leaves the caches."])]
    s += [H2("5.2 MPI (distributed memory)")]
    s += [*bullets(["<b>Data:</b> rank r owns n<sub>r</sub> contiguous rows plus 2 ghost rows; u, v, e only for its rows.",
                    "<b>Per step:</b> (1) exchange boundary rows with rank r−1 and r+1 (MPI_Sendrecv, later Isend/Irecv for overlap); (2) the two edge ranks fill the physical-boundary ghost row with the inflow/outflow rule; (3) update the strip; (4) swap pointers.",
                    "<b>Per hour:</b> MPI_Allreduce(SUM) of the district sums, counts and population numerator; MPI_Allreduce(MAX) of the maxima; each rank sends its local top-20 (value, global index) to rank 0, which merges them with the same tie rule. At the end MPI_Gatherv of the final field for output.",
                    "<b>I/O:</b> rank 0 reads the CSV files and scatters rows (parallel reading later; CSV parsing is a measured serial bottleneck, document 04).",
                    "<b>Edge cases the design must survive:</b> N not divisible by P, P larger than N, a rank with a single row."])]
    s += [H2("5.3 CUDA (accelerator)")]
    s += [*bullets(["<b>Data:</b> d_cur and d_next stay on the device for all 25 … 800 steps of an hour and for all 48 hours (transfer minimisation). Hourly u, v, e slices are copied host-to-device once per hour (pinned memory, own stream).",
                    "<b>Kernel:</b> 2-D grid of 32 × 8 thread blocks, one thread per cell, coalesced along j. First version relies on the L1/L2 cache for neighbours; optimised version stages a 34 × 10 tile with halo in shared memory (Phase 3).",
                    "<b>Reductions:</b> per-block partial sums/maxima/counts in shared memory, then atomics (double atomicAdd on sm_60+) into 9-element arrays; per-block top-k merged on the host. Only a few dozen doubles are copied back each hour; the full field only at the end.",
                    "<b>Launch overhead:</b> one kernel per step = 15 360 launches at the 100 m tier ≈ 0.1–0.15 s at 5–10 µs each; CUDA Graphs are a possible refinement.",
                    "<b>Ensemble:</b> for small grids add a member dimension (blockIdx.z) or use one stream per member so that the GPU is filled."])]
    s += [H2("5.4 Combining levels: ensemble × domain")]
    s += [figure(F.fig_hybrid(), 15, "Figure 3: Target design for Phase 3: MPI ranks are split into groups; each group runs a share of the ensemble members, and inside a group the domain is decomposed into strips.")]
    s += [P("Ensemble parallelism needs no communication and scales perfectly up to the number of members (16–32), but a single member is no faster and the GPU window cannot be met with it alone. "
            "Domain decomposition shortens one member but pays halo exchange. Neither wins everywhere (this is the 'no obvious winner' of the brief), so the design is hybrid: "
            "Phase 2 implements and verifies pure domain decomposition (OpenMP, MPI, CUDA), Phase 3 adds ensemble groups and measures where the crossover lies.")]
    s += [H1("6. Granularity, communication and synchronisation estimates")]
    s += [P(f"Cost model: compute time per step and rank = (N²/P) × t<sub>u</sub> with t<sub>u</sub> = {c.t_c:.2f} ns per cell update (measured, document 04); halo time per step = 2 × (α + 8N/β) with latency α = 2 µs and "
            "bandwidth β = 5 GB/s for intra-node MPI. <i>α and β are assumptions to be measured by a ping-pong test in Phase 2.</i>")]
    rows = [["N", "P", "Cell updates / rank / step", "Compute per step (µs)", "Halo bytes / step", "Halo time (µs)", "Predicted efficiency", "Predicted speed-up"]]
    for N, P_ in ((64, 4), (256, 4), (512, 4), (1024, 4), (1024, 16), (2400, 16)):
        h = M.halo_model(N, P_, c.t_c)
        rows.append([N, P_, f"{N*N//P_:,}", f"{h['comp']:.1f}", f"{h['bytes']:,}", f"{h['comm']:.1f}", f"{h['eff']*100:.0f}%", f"{h['speedup']:.1f}×"])
    s += [table(rows, [0.6, 0.5, 1.4, 1.2, 1.1, 1.0, 1.1, 1.1]), figure(F.fig_mpi(c), 11, "Figure 4: Predicted MPI efficiency of the strip decomposition against grid size. The dotted line marks 80 %.")]
    s += [*bullets([f"<b>Granularity:</b> a strip of the 256² tier on 4 ranks is 16 384 cell updates ≈ {16384*c.t_c/1000:.0f} µs per step: coarse enough to amortise a ≈ 5 µs halo exchange. The 64² tier is only ≈ 2.7 µs of work per step on 4 ranks, below the communication cost, so parallelising the quick-look case with MPI is predicted to be a loss (efficiency ≈ 39 %).",
                    "<b>Message counts:</b> 2 halo messages per rank per step (up and down), i.e. 2 × 15 360 = 30 720 at the 100 m tier; 48 × 3 collective calls for the hourly reductions.",
                    "<b>Synchronisation points:</b> OpenMP one barrier per step; MPI one pairwise exchange per step plus 48 hourly collectives; CUDA one kernel boundary per step, one device-to-host copy per hour."])]
    s += [H1("7. Alternatives considered and rejected")]
    s += [table([["Alternative", "Why it was rejected (or deferred)"],
                 ["In-place (Gauss–Seidel, red-black) update to save the second buffer", "Races or order dependence; changes the numerical scheme so parallel output could not match the serial reference (R4). Memory saved is not the bottleneck (a field is 46 MB at the XL tier). Demonstrated unsafe by self-test T4."],
                 ["One task per cell (OpenMP tasks, MPI rank per cell, one thread per tiny work item on CPU)", "A cell update is ≈ 20 flops ≈ 2.6 ns; task creation or a message costs hundreds to thousands of times more. Cells must be agglomerated into row blocks."],
                 ["Ensemble parallelism only", "Zero communication and perfect scaling, but it cannot use more workers than members (16–32), gives no speed-up for one member, and every worker needs a full copy of the field and forcing (46 MB per field at XL). Kept as the outer level of the hybrid design, rejected as the sole strategy."],
                 ["2-D block decomposition for the first MPI version", "Same halo volume as strips at P = 4, but 4 neighbours and strided column halos requiring pack/unpack. Beneficial only for P ≳ 16; revisit in Phase 3 if many ranks are available."],
                 ["Wide halo / temporal blocking in Phase 2", "Fewer messages but redundant computation and much more complicated verification. Deferred to the Phase 3 optimisation study."],
                 ["Single-precision GPU fields", "Halves memory traffic but the brief specifies doubles and the 1e-9 tolerance cannot be met; rejected for correctness (R4)."],
                 ["Implicit or larger-Δt schemes", "Would remove the stability limit but change the model and the reference; outside the task (the discrete update is given)."]], [2.4, 5.6])]
    s += [H1("8. Hooks for verification in Phase 2")]
    s += [*bullets(["Fixed, documented summation order in the serial reference; parallel sums are compared with a tolerance, max/count/top-20 exactly.",
                    "Test sizes chosen so that rows do not divide evenly (e.g. 64 rows on 3, 5, 6, 7 ranks; 257 rows on 4 ranks) to expose halo and partition errors at strip borders.",
                    "verify/compare_outputs.py already compares two result folders and reports any threshold-count mismatch instead of hiding it."])]
    build(os.path.join(M.ROOT, "02_Decomposition_Design.pdf"), s, "SmogCast Phase 1 - Decomposition Design", "CC425 SmogCast - Phase 1 - 02 Decomposition Design")
