"""Reproduce all numerical analyses and empirical figures offline from archived scores.

Tested with CPython 3.12 on Linux with Bash and a C++17 compiler (g++).
All temporary files, logs, and regenerated plots are written to the chosen output
directory so the repository inputs remain untouched.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import math
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def check_csv(actual, expected):
    def read(file):
        with file.open(newline="", encoding="utf-8-sig") as stream:
            return list(csv.reader(stream))

    a, e = read(actual), read(expected)
    if len(a) != len(e):
        raise ValueError(f"{actual}: row count {len(a)} != {len(e)}")
    for number, (row, want) in enumerate(zip(a, e), 1):
        if len(row) != len(want):
            raise ValueError(f"{actual}:{number}: column count {len(row)} != {len(want)}")
        for i, (v, w) in enumerate(zip(row, want), 1):
            if v == w:
                continue
            try:
                if math.isclose(float(v), float(w), rel_tol=1e-10, abs_tol=1e-9):
                    continue
            except ValueError:
                pass
            raise ValueError(f"{actual}:{number}, field {i}: {v!r} differs from {w!r}")


def check_source():
    manifest = ROOT / "SHA256SUMS"
    checked = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        target_file = ROOT / name
        if not target_file.is_file():
            raise FileNotFoundError(f"Missing tracked file: {name}")
        if hashlib.sha256(target_file.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Digest mismatch: {name}")
        checked += 1
    print(f"Repository integrity verified ({checked} files matched SHA256SUMS).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("replication"),
                        help="Fresh output directory outside code/ (default: replication).")
    parser.add_argument("--quick", action="store_true",
                        help="Run Python-only grid, schedule, and 1.7B LLM replay checks.")
    parser.add_argument("--verify", action="store_true",
                        help="Verify repository files against SHA256SUMS and exit.")
    args = parser.parse_args()
    if args.verify:
        check_source()
        return
    if not __debug__:
        parser.error("Run without -O / PYTHONOPTIMIZE so assertions remain enabled.")
    target = args.output.resolve()
    if target.exists() or (ROOT / "code") in target.parents:
        parser.error("Choose a non-existent output directory outside code/.")
    if not args.quick and not shutil.which("bash"):
        parser.error("The full replay requires Bash. Use --quick for Python-only checks.")

    target.mkdir(parents=True)
    shim = target / "bin"
    shim.mkdir()
    py = sys.executable
    try:
        (shim / "python").symlink_to(py)
    except OSError:
        shutil.copy2(py, shim / "python")

    env = os.environ.copy()
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        MPLBACKEND="Agg",
        MPLCONFIGDIR=str(target / "matplotlib"),
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    env["PATH"] = os.pathsep.join([str(shim), str(Path(py).parent), env.get("PATH", "")])

    work = target / "code"
    shutil.copytree(
        ROOT / "code",
        work,
        ignore=shutil.ignore_patterns("__pycache__", ".venv", "*.pyc"),
    )

    def run(name, *cmd):
        print(f"Running {name}...", flush=True)
        log = target / f"{name}.log"
        with log.open("w", encoding="utf-8") as handle:
            result = subprocess.run(cmd, cwd=work, env=env, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode:
            print(log.read_text(encoding="utf-8", errors="replace")[-2500:])
            raise RuntimeError(f"Step {name!r} failed (see {log})")

    for f in (work / "extension" / "results").glob("*"):
        f.unlink()
    for f in (work / "schedules").glob("*.csv"):
        f.unlink()

    run("grid_tests", py, "extension/test_grid.py")
    run("llm_scores", py, "extension/replay.py", "--main", "main", "--output", "extension/results")
    run("schedule_tests", py, "schedules/test_dcsm.py")
    run("budgets", py, "schedules/experiment.py")
    run("budget_figure", py, "schedules/plot.py")
    figures = [work / "extension/results/qa.pdf", work / "schedules/budgets.pdf"]

    if not args.quick:
        run("main", "bash", str(work / "main/run.sh"))
        run("attention", "bash", str(work / "historical/replication/run.sh"))
        run("attention_extension", "bash", str(work / "historical/replication/run_extension.sh"))
        figures.extend([
            work / "figures/reversal.pdf",
            work / "figures/tracker.pdf",
            work / "historical/figures/reflow.pdf",
        ])

    count = 0
    patterns = ["extension/results/*.csv", "schedules/*.csv"]
    if not args.quick:
        patterns.extend(["main/results/*.csv", "historical/replication/results/*.csv"])
    for pattern in patterns:
        for expected in sorted((ROOT / "code").glob(pattern)):
            check_csv(work / expected.relative_to(ROOT / "code"), expected)
            count += 1

    out_figs = target / "figures"
    out_figs.mkdir()
    for f in figures:
        if f.read_bytes()[:5] != b"%PDF-":
            raise ValueError(f"Invalid PDF figure generated: {f}")
        shutil.copyfile(f, out_figs / f.name)

    print(f"Verified {count} result CSVs and rebuilt {len(figures)} figures in {target}")


if __name__ == "__main__":
    main()
