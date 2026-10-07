from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import yaml
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REQUIRED = [
    ROOT / "configs" / "config.yaml",
    ROOT / "network" / "network.net.xml",
    ROOT / "network" / "network.rou.xml",
    ROOT / "env" / "sumo_env.py",
    ROOT / "models" / "lstm_predictor.py",
    ROOT / "models" / "meta_sac.py",
    ROOT / "controllers" / "rules.py",
    ROOT / "controllers" / "sac_expert.py",
    ROOT / "controllers" / "controller_manager.py",
    ROOT / "scripts" / "train_lstm.py",
    ROOT / "scripts" / "train_sac.py",
    ROOT / "scripts" / "train_meta.py",
    ROOT / "scripts" / "evaluate_scenarios.py",
]

def main():
    print("=" * 70)
    print("HATCS-LSTM PROJECT VALIDATION")
    print("=" * 70)

    missing = [str(p) for p in REQUIRED if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))

    with open(ROOT / "configs" / "config.yaml") as f:
        cfg = yaml.safe_load(f)

    assert cfg["features"]["input_size"] == 14
    assert cfg["features"]["output_size"] == 12
    assert cfg["features"]["history_length"] == 12
    assert cfg["features"]["forecast_horizon"] == 6
    assert cfg["meta"]["decision_interval"] == 15

    for module in [
        "env.sumo_env",
        "models.lstm_predictor",
        "models.meta_sac",
        "controllers.rules",
        "controllers.sac_expert",
        "controllers.controller_manager",
    ]:
        importlib.import_module(module)
        print(f"[OK] import {module}")

    print("[OK] configuration")
    print("[OK] required project files")
    print("PyTorch:", torch.__version__)

    sumo = cfg["sumo"]["binary"]
    print("SUMO binary:", sumo)
    print("=" * 70)
    print("VALIDATION PASSED")
    print("=" * 70)

if __name__ == "__main__":
    main()
