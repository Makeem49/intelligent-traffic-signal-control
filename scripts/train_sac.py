import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import random
import numpy as np
import torch
import yaml

from env.sumo_env import SumoTrafficEnv
from controllers.sac_expert import SACExpert
from utils.replay import ReplayBuffer
from scripts.train_meta import build_scenario_schedule, generate_scenario


def main():
    with open(PROJECT_ROOT / "configs/config.yaml") as f:
        cfg = yaml.safe_load(f)
    seed = int(cfg.get("seed", 42))
    # Train across all four scenarios (same balanced schedule as Meta-SAC),
    # not just whichever route file is present.
    schedule = build_scenario_schedule(int(cfg["sac"]["episodes"]), seed)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    env = SumoTrafficEnv(cfg)
    sc = cfg["sac"]
    agent = SACExpert(14, lr=sc["actor_lr"], gamma=sc["gamma"], tau=sc["tau"], alpha=sc["alpha"])
    rb = ReplayBuffer(sc["replay_size"])
    steps = 0
    try:
        for ep in range(1, sc["episodes"] + 1):
            # SUMO is closed at the end of each episode, so the route file
            # can be regenerated before the next reset.
            generate_scenario(schedule[ep - 1])
            state, _ = env.reset(seed=seed + ep)
            done = False; ep_return = 0.0
            while not done:
                raw = float(np.random.uniform(-1, 1)) if steps < sc["warmup_steps"] else agent.sample_action(state)
                action = 0 if raw >= 0 else 1
                ns, reward, term, trunc, _ = env.step(action)
                done = term or trunc
                rb.add(state, raw, reward, ns, done)
                state = ns; ep_return += reward; steps += 1
                if steps >= sc["update_after"]:
                    for _ in range(sc["updates_per_step"]):
                        agent.update(rb, sc["batch_size"])
            print(f"episode={ep:03d} scenario={schedule[ep - 1]} return={ep_return:.2f} steps={steps}")
    finally:
        env.close()
    out = PROJECT_ROOT / "checkpoints/sac_expert.pt"; out.parent.mkdir(exist_ok=True); agent.save(out)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
