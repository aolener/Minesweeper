"""Generate the single code-verified parallel speedup figure in figures/.

Benchmarks cpp/minesweeper_solver.exe across worker thread counts (1, 2, 4, 8, 16)
relative to the single-threaded serial CSP baseline (--serial) on 1000x1000 (1,600
chunks) and 2000x2000 (6,400 chunks) boards across multiple seeds.
"""
from __future__ import annotations

import os
import re
import subprocess
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = "figures"
OUT_PATH = os.path.join(FIG_DIR, "fig_parallel_speedup.png")
CPP_EXE = os.path.join("cpp", "minesweeper_solver.exe")


def run_cpp(size: int, mines: int, threads: int, seed: int, serial: bool = False) -> dict:
    cmd = [CPP_EXE, str(size), str(size), str(mines), str(threads), str(seed), "--seeded", "8"]
    if serial:
        cmd.append("--serial")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    txt = proc.stdout
    ms_m = re.search(r"Elapsed Time\s*:\s*([\d.]+)\s*ms", txt)
    clr_m = re.search(r"Safe Tiles Cleared\s*:\s*(\d+)\s*/\s*(\d+)\s*\(([\d.]+)%\)", txt)
    det_m = re.search(r"Deterministic Moves\s*:\s*(\d+)", txt)
    return {
        "ms": float(ms_m.group(1)),
        "cleared": int(clr_m.group(1)),
        "total_safe": int(clr_m.group(2)),
        "pct": float(clr_m.group(3)),
        "det_moves": int(det_m.group(1)),
    }


def benchmark_board(size: int, density: float, thread_counts: list[int], seeds: list[int]) -> dict:
    mines = int(size * size * density)
    serial_runs = [run_cpp(size, mines, 1, s, serial=True) for s in seeds]
    serial_ms = float(np.mean([r["ms"] for r in serial_runs]))

    parallel = {}
    for t in thread_counts:
        runs = [run_cpp(size, mines, t, s, serial=False) for s in seeds]
        times = [r["ms"] for r in runs]
        mean_ms = float(np.mean(times))
        parallel[t] = {
            "mean_ms": mean_ms,
            "min_ms": float(np.min(times)),
            "max_ms": float(np.max(times)),
            "speedup": serial_ms / mean_ms,
            "pct": float(np.mean([r["pct"] for r in runs])),
            "det_moves": int(np.mean([r["det_moves"] for r in runs])),
        }

    return {
        "size": size,
        "mines": mines,
        "chunks": (size // 25) ** 2,
        "serial_ms": serial_ms,
        "serial_min": float(np.min([r["ms"] for r in serial_runs])),
        "serial_max": float(np.max([r["ms"] for r in serial_runs])),
        "parallel": parallel,
    }


def make_speedup_figure() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    thread_counts = [1, 2, 4, 8, 16]
    seeds = [42, 43, 44]
    density = 0.09

    t0 = time.time()
    # Warm up binary/OS cache once before timed measurements
    run_cpp(1000, 90_000, 4, 42, serial=False)

    data_1k = benchmark_board(1000, density, thread_counts, seeds)
    data_2k = benchmark_board(2000, density, thread_counts, seeds)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=220)
    fig.patch.set_facecolor("#ffffff")

    colors = {1000: "#2563eb", 2000: "#059669"}
    markers = {1000: "s", 2000: "o"}

    # --- Panel A: Execution Time vs. Worker Threads (relative to Serial) ---
    for d in (data_2k, data_1k):
        sz = d["size"]
        col = colors[sz]
        mk = markers[sz]
        means = [d["parallel"][t]["mean_ms"] for t in thread_counts]
        lows = [d["parallel"][t]["mean_ms"] - d["parallel"][t]["min_ms"] for t in thread_counts]
        highs = [d["parallel"][t]["max_ms"] - d["parallel"][t]["mean_ms"] for t in thread_counts]

        ax1.axhline(
            d["serial_ms"], color=col, ls="--", lw=1.4, alpha=0.75,
            label=f"{sz}×{sz} Serial baseline ({d['serial_ms']:.1f} ms)",
        )
        ax1.errorbar(
            thread_counts, means, yerr=[lows, highs],
            color=col, marker=mk, lw=2.2, markersize=6.5, capsize=4,
            label=f"{sz}×{sz} Parallel ({d['chunks']:,} chunks)",
        )
        for t, m in zip(thread_counts, means):
            dy = 9 if sz == 2000 else -14
            ax1.annotate(f"{m:.0f}", (t, m), textcoords="offset points", xytext=(0, dy),
                         ha="center", fontsize=8.5, color=col, fontweight="bold")

    ax1.set_xscale("log", base=2)
    ax1.set_xticks(thread_counts)
    ax1.set_xticklabels([str(t) for t in thread_counts])
    ax1.set_ylim(-35, max(data_2k["serial_ms"], data_2k["parallel"][1]["max_ms"]) * 1.18)
    ax1.set_title("A. Execution Time vs. Thread Count (Mean ± Min/Max, 3 Seeds)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Worker Threads (log2 scale)")
    ax1.set_ylabel("Solver Elapsed Time (ms)")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.2)

    # --- Panel B: Speedup Relative to Serial Baseline ---
    ideal = np.array(thread_counts, dtype=float)
    ax2.plot(thread_counts, ideal, color="#94a3b8", ls=":", lw=1.8, label="Ideal Linear Speedup (S = p)")

    for d in (data_1k, data_2k):
        sz = d["size"]
        col = colors[sz]
        mk = markers[sz]
        speedups = [d["parallel"][t]["speedup"] for t in thread_counts]
        ax2.plot(
            thread_counts, speedups, color=col, marker=mk, lw=2.3, markersize=6.5,
            label=f"{sz}×{sz} ({d['chunks']:,} chunks; max {speedups[-1]:.2f}×)",
        )

    for t in thread_counts:
        s1 = data_1k["parallel"][t]["speedup"]
        s2 = data_2k["parallel"][t]["speedup"]
        # Put the higher point's label above and the lower point's label below
        dy1, dy2 = (9, -13) if s1 >= s2 else (-13, 9)
        ax2.annotate(f"{s1:.2f}×", (t, s1), textcoords="offset points", xytext=(0, dy1),
                     ha="center", fontsize=8.5, color=colors[1000], fontweight="bold")
        ax2.annotate(f"{s2:.2f}×", (t, s2), textcoords="offset points", xytext=(0, dy2),
                     ha="center", fontsize=8.5, color=colors[2000], fontweight="bold")

    ax2.set_xscale("log", base=2)
    ax2.set_xticks(thread_counts)
    ax2.set_xticklabels([str(t) for t in thread_counts])
    ax2.set_ylim(0, max(data_2k["parallel"][16]["speedup"], 8.5) * 1.15)
    ax2.set_xlim(0.85, 18.5)
    ax2.set_title("B. Parallel Speedup Relative to Serial (S = T_serial / T_p)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Worker Threads (log2 scale)")
    ax2.set_ylabel("Speedup Factor (× over Serial)")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.suptitle(
        "C++20 Chunk-Parallel Minesweeper CSP Engine: Speedup Relative to Serial Execution",
        fontsize=13, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_PATH, dpi=220)
    plt.close(fig)

    print(f"Saved {OUT_PATH} in {time.time() - t0:.1f}s")
    for d in (data_1k, data_2k):
        print(f"\nBoard {d['size']}x{d['size']} ({d['chunks']:,} chunks, {d['mines']:,} mines):")
        print(f"  Serial mean: {d['serial_ms']:.2f} ms (range {d['serial_min']:.2f}-{d['serial_max']:.2f})")
        for t in thread_counts:
            p = d["parallel"][t]
            eff = 100.0 * p["speedup"] / t
            print(f"  T={t:2d}: {p['mean_ms']:6.2f} ms | Speedup {p['speedup']:5.2f}x | Eff {eff:5.1f}% | Cleared {p['pct']:.4f}%")


if __name__ == "__main__":
    make_speedup_figure()
