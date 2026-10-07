import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import yaml

from env.sumo_env import SumoTrafficEnv
from scripts.train_meta import (
    build_scenario_schedule,
    generate_scenario,
)


def main():
    with open(PROJECT_ROOT / "configs/config.yaml") as f:
        cfg = yaml.safe_load(f)

    rng = np.random.default_rng(cfg.get("seed", 42))
    env = SumoTrafficEnv(cfg)

    episodes = int(cfg["data"]["lstm_collection_episodes"])

    # Collect from all four traffic scenarios (same balanced schedule
    # as Meta-SAC training), not just whichever route file is present.
    schedule = build_scenario_schedule(episodes, int(cfg.get("seed", 42)))

    rows = []

    try:
        for ep in range(episodes):

            # SUMO is closed at the end of each episode, so the route
            # file can be regenerated before the next reset.
            generate_scenario(schedule[ep])

            state, _ = env.reset(
                seed=int(rng.integers(0, 2**31 - 1))
            )

            done = False
            episode_states = 0

            while not done:

                # Store current traffic state
                rows.append(state.copy())
                episode_states += 1

                # Randomly select one of the two signal stages
                action = int(rng.integers(0, 2))

                state, _, term, trunc, _ = env.step(action)
                done = term or trunc

            print(
                f"episode={ep + 1} "
                f"scenario={schedule[ep]} "
                f"episode_states={episode_states} "
                f"total_states={len(rows)}"
            )

    finally:
        env.close()

    out = PROJECT_ROOT / "data/lstm_states.npy"
    out.parent.mkdir(exist_ok=True)

    np.save(
        out,
        np.asarray(rows, dtype=np.float32)
    )

    print(f"saved {len(rows)} states -> {out}")


if __name__ == "__main__":
    main()