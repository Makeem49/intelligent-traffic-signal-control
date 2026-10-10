"""Verify data/lstm_states.npy episode by episode.

collect_lstm.py is deterministic (actions from default_rng(seed), SUMO
deterministic), so each stored episode must be reproduced exactly by
replaying it under its labelled scenario. Runs in an isolated temp copy of
the network files so it cannot interfere with a pipeline using network/.
"""
import copy
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT))

from env.sumo_env import SumoTrafficEnv  # noqa: E402
from scripts.train_meta import build_scenario_schedule  # noqa: E402

DEMAND = {  # north, south, east, west (scripts/generate_sumo_network.py)
    "balanced": (360, 360, 240, 240),
    "ns_heavy": (600, 600, 150, 150),
    "ew_heavy": (150, 150, 600, 600),
    "asymmetric": (600, 200, 500, 100),
}

cfg = yaml.safe_load(open(ROOT / "configs/config.yaml"))
seed = int(cfg.get("seed", 42))
episodes = int(cfg["data"]["lstm_collection_episodes"])
schedule = build_scenario_schedule(episodes, seed)
stored = np.load(ROOT / "data/lstm_states.npy").reshape(episodes, -1, 14)

tmp = Path(tempfile.mkdtemp())
shutil.copy(ROOT / "network/network.net.xml", tmp / "network.net.xml")
template = (ROOT / "network/network.rou.xml").read_text()
for name, d in DEMAND.items():
    it = iter(d)
    text = re.sub(r'vehsPerHour="\d+"', lambda m: f'vehsPerHour="{next(it)}"', template)
    (tmp / f"{name}.rou.xml").write_text(text)

rng = np.random.default_rng(seed)
ok = 0
for ep in range(episodes):
    c = copy.deepcopy(cfg)
    c["sumo"]["net_file"] = str(tmp / "network.net.xml")
    c["sumo"]["route_file"] = str(tmp / f"{schedule[ep]}.rou.xml")
    env = SumoTrafficEnv(c)
    state, _ = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
    rows, done = [], False
    while not done:
        rows.append(state.copy())
        state, _, term, trunc, _ = env.step(int(rng.integers(0, 2)))
        done = term or trunc
    env.close()
    err = float(np.abs(np.asarray(rows) - stored[ep]).max())
    ok += err == 0.0
    print(f"episode {ep + 1:02d} {schedule[ep]:<11} max abs diff = {err:.3g}", flush=True)
print(f"\nexact matches: {ok}/{episodes}")
