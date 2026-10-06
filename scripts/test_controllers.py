import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import yaml
from env.sumo_env import SumoTrafficEnv
from controllers.rules import FixedTimeController, WebsterController, SOTLController


def main():
    with open(PROJECT_ROOT / "configs/config.yaml") as f:
        cfg = yaml.safe_load(f)

    controllers = [
        FixedTimeController(**cfg["controllers"]["fixed"]),
        WebsterController(**cfg["controllers"]["webster"]),
        SOTLController(**cfg["controllers"]["sotl"]),
    ]

    for controller in controllers:
        print("\n" + "=" * 60)
        print(f"TESTING: {controller.name.upper()}")
        print("=" * 60)
        env = SumoTrafficEnv(cfg)
        try:
            state, _ = env.reset(seed=cfg.get("seed", 42))
            done = False
            steps = 0
            while not done and steps < 100:
                action = controller.act(env.rule_view())
                state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                steps += 1
            print(f"{controller.name} OK | steps={steps} | sim_time={info['episode_time']:.1f}s")
        finally:
            env.close()

    print("\n" + "=" * 60)
    print("ALL RULE CONTROLLERS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
