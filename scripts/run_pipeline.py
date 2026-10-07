from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def run(label, args):
    print("\n" + "=" * 70)
    print(label)
    print("=" * 70)
    print("$", " ".join(args))
    subprocess.run(args, cwd=ROOT, check=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skip-data", action="store_true",
                   help="Do not recollect LSTM training data.")
    p.add_argument("--skip-training", action="store_true",
                   help="Only validate/evaluate existing checkpoints.")
    args = p.parse_args()

    py = sys.executable

    run("VALIDATE PROJECT", [py, "scripts/validate_project.py"])

    if not args.skip_training:
        if not args.skip_data:
            run("COLLECT LSTM DATA", [py, "scripts/collect_lstm.py"])
        run("TRAIN LSTM", [py, "scripts/train_lstm.py"])
        run("TRAIN SAC EXPERT", [py, "scripts/train_sac.py"])
        run("TRAIN META-SAC", [py, "scripts/train_meta.py"])

    run("BASELINE EVALUATION",
        [py, "scripts/evaluate_scenarios.py", "--baselines-only"])
    run("FULL HATCS-LSTM EVALUATION",
        [py, "scripts/evaluate_scenarios.py"])
    run("SINGLE-SCENARIO EVALUATION",
        [py, "scripts/evaluate.py"])

if __name__ == "__main__":
    main()
