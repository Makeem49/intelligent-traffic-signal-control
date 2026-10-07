from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from controllers.controller_manager import ControllerManager


def main():

    print("=" * 60)
    print("CONTROLLER MANAGER TEST")
    print("=" * 60)

    with open(ROOT / "configs" / "config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    manager = ControllerManager(
        cfg,
        sac_state_dim=14,
        device="cpu",
    )
    sac_checkpoint = ROOT / "checkpoints" / "sac_expert.pt"

    if not sac_checkpoint.exists():
        raise FileNotFoundError(
            f"SAC Expert checkpoint not found: {sac_checkpoint}"
        )

    manager.load_sac_expert(sac_checkpoint)

    # Fake rule observation for classical controllers.
    rule_obs = {
        "queues": np.array(
            [3.0, 2.0, 8.0, 7.0],
            dtype=np.float32,
        ),
        "waiting": np.zeros(4, dtype=np.float32),
        "occupancy": np.zeros(4, dtype=np.float32),
        "vehicles": np.zeros(4, dtype=np.float32),
        "arrivals": np.zeros(4, dtype=np.float32),

        "ns_queue": 5.0,
        "ew_queue": 15.0,

        "phase": 0,
        "phase_time": 20.0,
        "episode_time": 20.0,

        "in_yellow": False,

        "min_green": 10.0,
        "max_green": 60.0,
    }

    # Fake Meta-SAC state.
    sac_state = np.zeros(
        14,
        dtype=np.float32,
    )

    print("\nTesting all controllers...\n")

    for controller_id in range(4):

        name = manager.name(controller_id)

        target = manager.act(
        controller_id,
        rule_obs,
        sac_state,
    )

        print(
            f"{controller_id} -> "
            f"{name:<12} -> "
            f"target_stage={target}"
        )

        assert target in (0, 1)

    print("\n" + "=" * 60)
    print("CONTROLLER MANAGER TEST COMPLETE")
    print("=" * 60)

    print("PASS: Fixed-Time execution")
    print("PASS: Webster execution")
    print("PASS: SOTL execution")
    print("PASS: SAC Expert execution")
    print("PASS: All controllers return valid stages")


if __name__ == "__main__":
    main()