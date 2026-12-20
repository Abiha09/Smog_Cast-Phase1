#!/usr/bin/env python3
"""
Timing methodology for A1.3 / A1.4 (see 04_Baseline_Performance.pdf, section 2).

  * timer          : std::chrono::steady_clock (wall clock) inside serial.cpp
  * timed region   : time stepping (ghost fill + stencil + swap) and hourly reductions
                     ("compute_s"); file input and output are timed separately
  * repetitions    : N runs per configuration, same input, same flags, nothing else running;
                     both the mean, the standard deviation and the MINIMUM are reported
  * flags          : g++ -O2 -std=c++17 -ffp-contract=off

Usage:  python scripts/benchmark.py [--exe ./serial] [--quick]
Writes: results/benchmark_results.csv, results/benchmark_summary.csv, results/hardware.txt
"""
import argparse, csv, os, platform, re, statistics, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, shell=isinstance(cmd, str))


def hardware(exe_dir):
    lines = [f"platform: {platform.platform()}", f"machine: {platform.machine()}",
             f"python: {platform.python_version()}", f"logical CPUs: {os.cpu_count()}"]
    try:
        for l in open("/proc/cpuinfo"):
            if l.startswith("model name"):
                lines.append("cpu: " + l.split(":", 1)[1].strip()); break
        for l in open("/proc/meminfo"):
            if l.startswith("MemTotal"):
                lines.append(f"RAM: {int(l.split()[1]) / 1048576:.1f} GiB"); break
        r = run("lscpu")
        for l in r.stdout.splitlines():
            if any(k in l for k in ("Core(s) per socket", "Thread(s) per core", "L1d", "L2", "L3", "CPU max MHz")):
                lines.append(l.strip())
    except OSError:
        r = run("wmic cpu get name,numberofcores,maxclockspeed /format:list")
        lines.append("cpu (wmic): " + " ".join(r.stdout.split()))
        r = run("wmic computersystem get totalphysicalmemory /format:list")
        lines.append("RAM (wmic): " + " ".join(r.stdout.split()))
    r = run(["g++", "--version"]); lines.append("compiler: " + r.stdout.splitlines()[0] if r.stdout else "compiler: unknown")
    lines.append("compile command: g++ -O2 -std=c++17 -ffp-contract=off serial.cpp -o serial")
    lines.append("GPU: not used in Phase 1 (serial program)")
    return lines


def parse(out):
    for l in out.splitlines():
        if l.startswith("RESULT"):
            return {k: v for k, v in (t.split("=") for t in l.split()[1:])}
    raise RuntimeError("no RESULT line:\n" + out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=os.path.join(ROOT, "serial.exe" if os.name == "nt" else "serial"))
    ap.add_argument("--quick", action="store_true", help="fewer repetitions / smaller tiers")
    a = ap.parse_args()
    data64 = os.path.join(ROOT, "data", "SmogCast_Dataset")
    data256 = os.path.join(ROOT, "data", "SmogCast_Dataset_256")   # generate it first (see README)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out_tmp = os.path.join(ROOT, "results", "tmp_run")

    configs = [  # name, args, repetitions
        ("S  64x64 CSV",              ["--data", data64],                     15),
        ("M  256x256 CSV",            ["--data", data256],                    5),
        ("L  512x512 built-in gen",   ["--gen", "512"],                       5),
        ("XL 1024x1024 built-in gen", ["--gen", "1024"],                      3),
        ("S  64x64, 4 members",       ["--data", data64, "--members", "4"],   5),
        ("S  64x64, 16 members",      ["--data", data64, "--members", "16"],  5),
        ("M  256x256, 16 members",    ["--data", data256, "--members", "16"], 3),
    ]
    if a.quick:
        configs = [c for c in configs if "1024" not in c[0] and "256x256, 16" not in c[0]]
    rows, summary = [], []
    for name, args, reps in configs:
        if "--data" in args and not os.path.isdir(args[args.index("--data") + 1]):
            print(f"skip {name}: dataset folder missing"); continue
        print(f"== {name} ({reps} runs)"); vals = []
        for r in range(reps):
            res = parse(run([a.exe, *args, "--no_output", "--quiet"]).stdout)
            res["config"], res["run"] = name, r + 1
            rows.append(res); vals.append(res)
            print(f"   run {r+1}: compute {res['compute_s']} s, total {res['total_s']} s")
        comp = [float(v["compute_s"]) for v in vals]
        summary.append({"config": name, "grid": vals[0]["grid"], "members": vals[0]["members"], "steps": vals[0]["steps"],
                        "updates": vals[0]["updates"], "runs": reps,
                        "compute_mean_s": f"{statistics.mean(comp):.4f}",
                        "compute_std_s": f"{statistics.pstdev(comp):.4f}",
                        "compute_min_s": f"{min(comp):.4f}",
                        "compute_median_s": f"{statistics.median(comp):.4f}",
                        "stencil_mean_s": f"{statistics.mean(float(v['stencil_s']) for v in vals):.4f}",
                        "ghost_mean_s": f"{statistics.mean(float(v['ghost_s']) for v in vals):.4f}",
                        "reduce_mean_s": f"{statistics.mean(float(v['reduce_s']) for v in vals):.4f}",
                        "input_mean_s": f"{statistics.mean(float(v['input_s']) for v in vals):.4f}",
                        "ns_per_update": f"{statistics.mean(comp) / float(vals[0]['updates']) * 1e9:.3f}",
                        "checksum": vals[0]["checksum"],
                        "deterministic": len({v["checksum"] for v in vals}) == 1})
    with open(os.path.join(ROOT, "results", "benchmark_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(os.path.join(ROOT, "results", "benchmark_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys())); w.writeheader(); w.writerows(summary)
    with open(os.path.join(ROOT, "results", "hardware.txt"), "w") as f:
        f.write("\n".join(hardware(ROOT)) + "\n")
    print("\nwritten: results/benchmark_results.csv, benchmark_summary.csv, hardware.txt")


if __name__ == "__main__":
    main()
