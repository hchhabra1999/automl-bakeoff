"""Run every local cell (baselines + hand-built model), smallest size first, skipping finished cells.

    uv run python -m study.run_local_all
Each cell is a separate process, so peak memory is measured per cell.
"""
import subprocess
import sys
import time

from .config import PRED_DIR, SIZES

ORDER = ["baseline", "linear", "traditional"]


def main() -> None:
    for size in SIZES:
        for task in ("reg", "clf"):
            for contender in ORDER:
                stem = f"{task}__{contender}__{size}"
                if (PRED_DIR / f"{stem}.json").exists():
                    print(f"skip {stem}", flush=True)
                    continue
                t0 = time.time()
                r = subprocess.run([sys.executable, "-m", "study.run_cell", "--contender", contender, "--task", task,
                                    "--size", size], capture_output=True, text=True, check=False)
                tail = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
                print(f"{stem}: {'OK' if r.returncode == 0 else 'FAILED'} {tail} [{time.time() - t0:.0f}s wall]", flush=True)
                if r.returncode:
                    print(r.stderr[-800:], flush=True)


if __name__ == "__main__":
    main()
