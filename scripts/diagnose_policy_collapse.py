from pathlib import Path
import sys
import yaml
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.sumo_env import SumoTrafficEnv
from models.lstm_predictor import TrafficLSTM
from models.meta_sac import DiscreteSAC
from scripts2.train_meta import build_meta_state


# ============================================================

# ============================================================

CONFIG_PATH = ROOT / "configs" / "config.yaml"

META_CHECKPOINT = (
    ROOT / "checkpoints" / "meta_sac.pt"
)

LSTM_CHECKPOINT = (
    ROOT / "checkpoints" / "traffic_lstm.pt"
)


# ============================================================
# SCENARIOS
# ============================================================

SCENARIOS = {
    "balanced": {
        "north": 360,
        "south": 360,
        "east": 240,
        "west": 240,
    },

    "ns_heavy": {
        "north": 600,
        "south": 600,
        "east": 150,
        "west": 150,
    },

    "ew_heavy": {
        "north": 150,
        "south": 150,
        "east": 600,
        "west": 600,
    },

    "asymmetric": {
        "north": 600,
        "south": 200,
        "east": 500,
        "west": 100,
    },
}


ACTION_NAMES = {
    0: "Fixed-Time",
    1: "Webster",
    2: "SOTL",
    3: "SAC Expert",
}


# ============================================================
# LOAD CONFIG
# ============================================================

with open(CONFIG_PATH, "r") as f:
    cfg = yaml.safe_load(f)


# ============================================================
# LOAD META-SAC
# ============================================================

meta = DiscreteSAC(
    state_dim=86,
    n_actions=4,
    lr=cfg["meta"]["actor_lr"],
    gamma=cfg["meta"]["gamma"],
    tau=cfg["meta"]["tau"],
    alpha=cfg["meta"]["alpha"],
    capacity=cfg["meta"]["replay_size"],
)


checkpoint = torch.load(
    META_CHECKPOINT,
    map_location="cpu",
)

meta.actor.load_state_dict(
    checkpoint["actor"]
)

meta.q1.load_state_dict(
    checkpoint["q1"]
)

meta.q2.load_state_dict(
    checkpoint["q2"]
)

meta.tq1.load_state_dict(
    checkpoint["tq1"]
)

meta.tq2.load_state_dict(
    checkpoint["tq2"]
)

meta.actor.eval()
meta.q1.eval()
meta.q2.eval()


# ============================================================
# LOAD LSTM
# ============================================================

H = int(cfg["features"]["history_length"])
F = int(cfg["features"]["forecast_horizon"])
INPUT_SIZE = int(cfg["features"]["input_size"])
OUTPUT_SIZE = int(cfg["features"]["output_size"])

lstm = TrafficLSTM(
    input_size=INPUT_SIZE,
    hidden_size=cfg["lstm"]["hidden_size"],
    num_layers=cfg["lstm"]["num_layers"],
    output_size=OUTPUT_SIZE,
    forecast_horizon=F,
    dropout=cfg["lstm"]["dropout"],
)

lstm_checkpoint = torch.load(
    LSTM_CHECKPOINT,
    map_location="cpu",
)

if "model_state_dict" in lstm_checkpoint:
    lstm.load_state_dict(
        lstm_checkpoint["model_state_dict"]
    )
else:
    lstm.load_state_dict(
        lstm_checkpoint
    )

lstm.eval()


# ============================================================
# LOAD LSTM NORMALISATION STATISTICS
# ============================================================

if "x_mean" in lstm_checkpoint:
    x_mean = np.asarray(
        lstm_checkpoint["x_mean"],
        dtype=np.float32,
    )
    x_std = np.asarray(
        lstm_checkpoint["x_std"],
        dtype=np.float32,
    )
    y_mean = np.asarray(
        lstm_checkpoint["y_mean"],
        dtype=np.float32,
    )
    y_std = np.asarray(
        lstm_checkpoint["y_std"],
        dtype=np.float32,
    )

else:
    stats_path = (
        ROOT / "checkpoints" / "lstm_stats.npz"
    )

    stats = np.load(stats_path)

    x_mean = stats["x_mean"]
    x_std = stats["x_std"]
    y_mean = stats["y_mean"]
    y_std = stats["y_std"]


# ============================================================
# DIAGNOSTIC
# ============================================================

print("=" * 80)
print("META-SAC POLICY COLLAPSE DIAGNOSTIC")
print("=" * 80)

print()
print("Checkpoint:", META_CHECKPOINT)
print("State dimension: 86")
print()

for scenario_name, demand in SCENARIOS.items():

    print()
    print("=" * 80)
    print(f"SCENARIO: {scenario_name}")
    print(
        f"Demand: N={demand['north']} "
        f"S={demand['south']} "
        f"E={demand['east']} "
        f"W={demand['west']}"
    )
    print("=" * 80)

    # --------------------------------------------------------
    # IMPORTANT:
    # For now we only inspect the initial state.
    # We are NOT training or modifying anything.
    # --------------------------------------------------------

    env = SumoTrafficEnv(
        cfg,
        gui=False,
    )

    state, _ = env.reset(
        seed=42
    )

    state = np.asarray(
        state,
        dtype=np.float32,
    )

    history = [state.copy()]

    meta_state = build_meta_state(
        state=state,
        history=history,
        lstm=lstm,
        H=H,
        F=F,
        dim=INPUT_SIZE,
        x_mean=x_mean,
        x_std=x_std,
        y_mean=y_mean,
        y_std=y_std,
    )

    with torch.no_grad():

        state_tensor = torch.as_tensor(
            meta_state,
            dtype=torch.float32,
        ).unsqueeze(0)

        probs = meta.actor(
            state_tensor
        )[0].numpy()

        q1 = meta.q1(
            state_tensor
        )[0].numpy()

        q2 = meta.q2(
            state_tensor
        )[0].numpy()

    mean_q = (q1 + q2) / 2.0

    print()
    print(
        f"{'Controller':<15}"
        f"{'Probability':>15}"
        f"{'Q1':>15}"
        f"{'Q2':>15}"
        f"{'Mean Q':>15}"
    )

    print("-" * 75)

    for action in range(4):

        print(
            f"{ACTION_NAMES[action]:<15}"
            f"{probs[action]:>15.6f}"
            f"{q1[action]:>15.4f}"
            f"{q2[action]:>15.4f}"
            f"{mean_q[action]:>15.4f}"
        )

    print()
    print(
        "Actor choice:",
        ACTION_NAMES[int(np.argmax(probs))]
    )

    print(
        "Q choice:",
        ACTION_NAMES[int(np.argmax(mean_q))]
    )

    env.close()


print()
print("=" * 80)
print("DIAGNOSTIC COMPLETE")
print("=" * 80)