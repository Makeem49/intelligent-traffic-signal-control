"""Audit 1: Meta-SAC execution pathway vs standalone baselines, and
SUMO signal-phase desynchronisation.

For every scenario and controller, run one full episode exactly as
train_meta.py executes a Meta-SAC decision (15-step intervals,
manager.act(controller_id, rule_obs, sac_state=state) every step),
holding the controller constant. Records:
  * episode return (sum of env rewards)  -> compare with baseline CSV
  * steps where SUMO's actual TLS phase != the phase env believes
  * longest green the env believes it is holding
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT))

from env.sumo_env import SumoTrafficEnv  # noqa: E402
from controllers.controller_manager import ControllerManager  # noqa: E402

SCENARIOS = ("balanced", "ns_heavy", "ew_heavy", "asymmetric")
NAMES = ("Fixed-Time", "Webster", "SOTL", "SAC Expert")

cfg = yaml.safe_load(open(ROOT / "configs/config.yaml"))
manager = ControllerManager(cfg, sac_state_dim=14)
manager.load_sac_expert(ROOT / "checkpoints/sac_expert.pt")
interval = int(cfg["meta"]["decision_interval"])

baseline = {}
for line in open(ROOT / "results/multi_scenario/baseline_results.csv").read().splitlines()[1:]:
    p = line.split(",")
    baseline[(p[0], p[1])] = float(p[5])


def expected_phase(env):
    if env.in_yellow:
        return 1 if env.stage == 0 else 3
    return 0 if env.stage == 0 else 2


print(f"{'scenario':<11}{'controller':<12}{'return':>11}{'baseline':>11}"
      f"{'match':>7}{'desync':>8}{'maxgreen':>10}")
for scenario in SCENARIOS:
    subprocess.run([sys.executable, str(ROOT / "scripts/generate_sumo_network.py"),
                    "--scenario", scenario], check=True, capture_output=True)
    for cid in range(4):
        env = SumoTrafficEnv(cfg)
        state, _ = env.reset(seed=cfg["seed"])
        done = False
        ret = 0.0
        desync = 0
        max_green = 0.0
        while not done:
            steps = 0
            while steps < interval and not done:
                rule_obs = env.rule_view()
                target = manager.act(controller_id=cid, rule_obs=rule_obs, sac_state=state)
                state, r, term, trunc, info = env.step(target)
                done = term or trunc
                ret += float(r)
                steps += 1
                if not done:
                    actual = env.traci.trafficlight.getPhase(env.tls)
                    if actual != expected_phase(env):
                        desync += 1
                    max_green = max(max_green, env.stage_elapsed)
        env.close()
        b = baseline[(scenario, NAMES[cid])]
        print(f"{scenario:<11}{NAMES[cid]:<12}{ret:11.2f}{b:11.2f}"
              f"{'yes' if abs(ret - b) < 1e-6 else 'NO':>7}{desync:8d}{max_green:10.0f}")
