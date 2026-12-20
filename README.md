# SmogCast - CC425 PDC, Phase 1 (Analyze and Establish the Baseline)

Serial reference implementation, analysis documents and measurements for the SmogCast complex computing problem
(48-hour PM2.5 smog forecast, 120 km x 120 km region around Lahore).

## Contents of this submission

| Item | Content |
|---|---|
| `01_Problem_Analysis.pdf` | Problem, stakeholders, requirements, conflicts, acceptance criteria, assumptions, sensitivity study |
| `02_Decomposition_Design.pdf` | Dependence analysis, halo cells, Foster's four steps, partition diagram, OpenMP/MPI/CUDA strategies, rejected alternatives |
| `03_Serial_Baseline/` | Serial C++ program, configuration, dataset, sample output, verification and benchmark scripts, results |
| `04_Baseline_Performance.pdf` | Hardware/compiler, timing methodology and results, profile, performance model, Amdahl bound, predictions |
| `Contribution_Log.pdf` | Work done by each member, weekly log, AI-assistance disclosure |
| `team_info.json`, `tools/` | Cover-page data and the scripts that rebuild every PDF from the measured results |

## Build and run the serial program (3 commands)

Linux / macOS / WSL / Colab:

```bash
cd 03_Serial_Baseline
bash build.sh                                   # g++ -O2 -std=c++17 -ffp-contract=off serial.cpp -o serial
./serial --selftest                             # 5 physics self-tests, must print ALL SELF-TESTS PASSED
./serial --data data/SmogCast_Dataset --out my_output
```

Windows (MinGW-w64 g++, e.g. from VS Code): run `build.bat`, then `serial.exe --selftest` and
`serial.exe --data data\SmogCast_Dataset --out my_output`.  `run_sample.sh` / `run_sample.bat` do build + self-test + run +
comparison with the shipped reference in one go.

Only the C++17 standard library is needed. Python 3 with NumPy is needed only for `verify/` and the benchmark scripts.

## Input data

`data/SmogCast_Dataset/` holds the 64 x 64 files produced by the instructor's generator, **unchanged**
(`data/generate_smogcast_dataset.py`, seed 42): `initial_conditions.csv`, `hourly_forcing.csv`, `metadata.json`.
For the 256 x 256 tier run `python scripts/make_dataset_256.py` (changes only ROWS, COLS and OUTPUT_DIR of the instructor's
script, as the dataset guide says). `--gen N` uses a built-in generator with the same formulas but its own random stream
(512 x 512 and 1024 x 1024 scaling runs only; never used for correctness).

## Model and assumptions in one paragraph

C(n+1) = C(n) + dt*[ K*laplacian5(C)/dx^2 - upwind_advection - lambda*C + S ], double buffered, one ghost layer.
dx = 120 km / N, dt from dt <= 0.9/((|u|max+|v|max)/dx + 4K/dx^2) rounded to an integer number of steps per hour.
K = 50 m^2/s (given). **Assumed** (see `config.txt` and section 5 of `01_Problem_Analysis.pdf`): lambda = 2e-5 1/s,
inflow background 60 ug/m3 plus a crop-burning pulse on the west face, 3 x 3 districts, synthetic population proxy,
wind bounds 3.4/1.8 m/s taken from the generator. Results depend strongly on the inflow assumptions (sensitivity table in document 01).

## Outputs (`--out DIR`)

`hourly_summary.csv` (population-weighted exposure, mean, max, cells above 150 and 250), `hourly_district_stats.csv` (9 districts x 48 h),
`hourly_hotspots.csv` (top-20 per hour), `final_field.csv`, `run_summary.json` (timings, checksum); with `--members M > 1` also
`exceedance_probability.csv` and `ensemble_members.csv`.  `sample_output/` is the reference result for the 64 x 64 data and
becomes the Phase 2 reference.

## Verification

* `./serial --selftest`: uniform field, exact decay, mass conservation, in-place hazard, stability limit.
* `python verify/reference_numpy.py data/SmogCast_Dataset np_out` then `python verify/compare_outputs.py sample_output np_out`
  compares with an independent NumPy implementation (relative error ~2e-12).
* `./serial --plan_table --umax 3 --vmax 3` reproduces the brief's work table.
* Log of all of the above: `03_Serial_Baseline/results/verification_log.txt`.
* `compare_outputs.py REF TEST [rtol atol]` is the tool for Phase 2 (default 1e-9 / 1e-9; threshold-count mismatches are reported, never hidden).
  Results can differ in the last bits between compilers/platforms; always compare with the tolerance, not by checksum.

## Timing and profiling

`python scripts/benchmark.py` (repetitions, mean/std/min/median -> `results/benchmark_*.csv`, `results/hardware.txt`),
`membw` (bandwidth probe -> `results/membw.txt`), `python scripts/sensitivity.py`.
Then `python tools/build_pdfs.py` (needs `pip install reportlab matplotlib numpy pillow`) rebuilds all PDFs from these results.
The shipped timings were measured on the machine named in `04_Baseline_Performance.pdf` (a single-core Linux virtual machine).

## Cited sources

Instructor material only: CCP brief (CC425 PDC Fall 2026), phase guidelines, dataset generation guide.  Method references: Foster's
design methodology (partitioning, communication, agglomeration, mapping) and Amdahl's law as taught in the course.  No third-party code is used.

## AI assistance disclosure

An AI assistant (Claude, Anthropic) was used to draft the documents, the C++ program and the scripts of this package.
Asked: read the three course documents and produce the complete Phase 1 package.  The group is responsible for reviewing, running and
being able to explain every line (individual viva); see `Contribution_Log.pdf`.
