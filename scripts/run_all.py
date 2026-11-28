"""Run steps 4-7 and 9 for several models in one go.

    python scripts/run_all.py                                  # default model list, config epochs
    python scripts/run_all.py --models mlp unet --epochs 25

For each model: train -> evaluate on test blocks -> predict both years -> change map.
Then builds the comparison table. A failing model is reported and skipped.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT = ["mlp", "unet_resnet34", "unet", "unet_resnet34_scratch"]


def run(*args) -> bool:
    cmd = [sys.executable, str(HERE / args[0]), *args[1:]]
    print(f"\n$ {' '.join(cmd[1:])}", flush=True)
    return subprocess.run(cmd).returncode == 0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=DEFAULT)
    p.add_argument("--epochs", type=int)
    p.add_argument("--config", default=None)
    args = p.parse_args()
    common = ["--config", args.config] if args.config else []

    for m in args.models:
        t0 = time.time()
        train = ["04_train.py", "--model", m, *common] + (["--epochs", str(args.epochs)] if args.epochs else [])
        ok = (run(*train) and run("05_evaluate.py", "--model", m, *common)
              and run("06_predict.py", "--model", m, *common) and run("07_change.py", "--model", m, *common))
        print(f"=== {m}: {'done' if ok else 'FAILED'} in {(time.time() - t0) / 60:.1f} min", flush=True)
        run("09_compare.py", *common)


if __name__ == "__main__":
    main()
