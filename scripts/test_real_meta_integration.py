from pathlib import Path
import sys

import numpy as np
import torch
import yaml

# ---------------------------------------------------------
# Project bootstrap
# ---------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from env.sumo_env import SumoTrafficEnv
from models.lstm_predictor import TrafficLSTM
from models.meta_sac import DiscreteSAC


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------
CONFIG_PATH = ROOT / "configs" / "config.yaml"
LSTM_CHECKPOINT = ROOT / "checkpoints" / "traffic_lstm.pt"


with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)


# ---------------------------------------------------------
# Controller names
# ---------------------------------------------------------
CONTROLLERS = {
    0: "Fixed-Time",
    1: "Webster",
    2: "SOTL",
    3: "SAC Expert",
}


# ---------------------------------------------------------
# Load LSTM
# ---------------------------------------------------------
print("=" * 60)
print("REAL LSTM -> META-SAC INTEGRATION TEST")
print("=" * 60)

print("\nLoading LSTM checkpoint...")

checkpoint = torch.load(
    LSTM_CHECKPOINT,
    map_location="cpu",
    weights_only=False
)

input_size = checkpoint["input_size"]
output_size = checkpoint["output_size"]
history_length = checkpoint["history"]
forecast_horizon = checkpoint["horizon"]

print("Input size :", input_size)
print("Output size:", output_size)
print("History    :", history_length)
print("Horizon    :", forecast_horizon)


lstm = TrafficLSTM(
    input_size=input_size,
    output_size=output_size,
    hidden_size=config["lstm"]["hidden_size"],
    num_layers=config["lstm"]["num_layers"],
    horizon=forecast_horizon,
    dropout=config["lstm"]["dropout"],
)

lstm.load_state_dict(checkpoint["model_state_dict"])
lstm.eval()

x_mean = np.asarray(
    checkpoint["x_mean"],
    dtype=np.float32,
)

x_std = np.asarray(
    checkpoint["x_std"],
    dtype=np.float32,
)

y_mean = np.asarray(
    checkpoint["y_mean"],
    dtype=np.float32,
)

y_std = np.asarray(
    checkpoint["y_std"],
    dtype=np.float32,
)

x_std = np.maximum(x_std, 1e-8)
y_std = np.maximum(y_std, 1e-8)

print("PASS: LSTM checkpoint loaded.")


# ---------------------------------------------------------
# Create Meta-SAC
# ---------------------------------------------------------
meta_state_dim = (
    output_size
    + forecast_horizon * output_size
    + 2
)

print("\nMeta-SAC state dimension:", meta_state_dim)

meta = DiscreteSAC(
    state_dim=meta_state_dim,
    n_actions=4,
    lr=config["meta"]["actor_lr"],
    gamma=config["meta"]["gamma"],
    tau=config["meta"]["tau"],
    alpha=config["meta"]["alpha"],
    capacity=config["meta"]["replay_size"],
)

print("PASS: Meta-SAC created.")


# ---------------------------------------------------------
# Feature builder
# ---------------------------------------------------------
def build_lstm_state(view):
    """
    Build the exact 14-dimensional state expected by the
    trained LSTM.

    Order:
        0-3   density
        4-7   queue
        8-11  arrival rate
        12    phase
        13    phase elapsed time
    """

    density = np.asarray(
        view["occupancy"],
        dtype=np.float32,
    )

    queue = np.asarray(
        view["queues"],
        dtype=np.float32,
    )

    arrival = np.asarray(
        view["arrivals"],
        dtype=np.float32,
    )

    phase = np.array(
        [float(view["phase"])],
        dtype=np.float32,
    )

    phase_time = np.array(
        [float(view["phase_time"]) / 60.0],
        dtype=np.float32,
    )

    state = np.concatenate(
        [
            density,
            queue,
            arrival,
            phase,
            phase_time,
        ]
    )

    return state.astype(np.float32)


# ---------------------------------------------------------
# Start environment
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("STARTING SUMO")
print("=" * 60)

env = SumoTrafficEnv(
    cfg=config,
    gui=False,
)

obs, info = env.reset()

print("SUMO started.")


# ---------------------------------------------------------
# Collect history
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("COLLECTING HISTORY")
print("=" * 60)

history = []

for step in range(history_length):

    view = env.rule_view()

    state = build_lstm_state(view)

    if state.shape != (14,):
        raise RuntimeError(
            f"Expected LSTM state (14,), got {state.shape}"
        )

    history.append(state)

    print(
        f"step={step + 1:02d} | "
        f"sim_time={env.sim_time:.1f}s | "
        f"phase={view['phase']} | "
        f"phase_time={view['phase_time']:.2f}"
    )

    if step < history_length - 1:
        env.step(env.stage)


history = np.asarray(
    history,
    dtype=np.float32,
)

print("\nHistory shape:", history.shape)

if history.shape != (12, 14):
    raise RuntimeError(
        f"Expected history (12,14), got {history.shape}"
    )

print("PASS: History shape correct.")


# ---------------------------------------------------------
# LSTM forecast
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("RUNNING LSTM FORECAST")
print("=" * 60)

x = (history - x_mean) / x_std

x_tensor = torch.tensor(
    x,
    dtype=torch.float32,
).unsqueeze(0)

print("LSTM input:", tuple(x_tensor.shape))

with torch.no_grad():
    prediction_norm = lstm(x_tensor).cpu().numpy()

print(
    "Normalized prediction:",
    prediction_norm.shape,
)

prediction = (
    prediction_norm * y_std
    + y_mean
)

prediction = np.maximum(
    prediction,
    0.0,
)

forecast = prediction[0]

print("Forecast shape:", forecast.shape)

if forecast.shape != (6, 12):
    raise RuntimeError(
        f"Expected forecast (6,12), got {forecast.shape}"
    )

print("PASS: Forecast shape correct.")


# ---------------------------------------------------------
# Build Meta-SAC state
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("BUILDING META-SAC STATE")
print("=" * 60)

current_traffic = history[-1][:12]

view = env.rule_view()

phase = np.array(
    [float(view["phase"])],
    dtype=np.float32,
)

phase_time = np.array(
    [float(view["phase_time"]) / 60.0],
    dtype=np.float32,
)

meta_state = np.concatenate(
    [
        current_traffic,
        forecast.reshape(-1),
        phase,
        phase_time,
    ]
).astype(np.float32)

print("Current traffic:", current_traffic.shape)
print("Forecast       :", forecast.shape)
print("Phase          :", phase.shape)
print("Phase time     :", phase_time.shape)
print("Meta state     :", meta_state.shape)

if meta_state.shape != (86,):
    raise RuntimeError(
        f"Expected Meta state (86,), got {meta_state.shape}"
    )

if not np.isfinite(meta_state).all():
    raise RuntimeError(
        "Meta-SAC state contains NaN or Inf."
    )

print("PASS: Meta-SAC state is valid.")


# ---------------------------------------------------------
# Meta-SAC inference
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("META-SAC DECISION")
print("=" * 60)

probabilities = (
    meta.probs(meta_state)
    .detach()
    .cpu()
    .numpy()
)

print("\nController probabilities:")

for action, probability in enumerate(probabilities):
    print(
        f"{action} -> "
        f"{CONTROLLERS[action]:12s} "
        f"{probability:.6f}"
    )

print(
    "\nProbability sum:",
    probabilities.sum(),
)

action = meta.act(
    meta_state,
    deterministic=True,
)

print(
    f"\nSelected controller: "
    f"{action} ({CONTROLLERS[action]})"
)

expected = int(
    np.argmax(probabilities)
)

if action != expected:
    raise RuntimeError(
        "Deterministic Meta-SAC action does not match argmax."
    )

print("PASS: Meta-SAC selected valid controller.")


# ---------------------------------------------------------
# Run a few more real decisions
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("REAL-TIME DECISION LOOP")
print("=" * 60)

for decision in range(1, 11):

    # Advance simulation
    obs, reward, terminated, truncated, info = env.step(
        env.stage
    )

    if terminated or truncated:
        break

    # Current state
    view = env.rule_view()

    current_state = build_lstm_state(view)

    # Maintain rolling history
    history = np.vstack(
        [
            history[1:],
            current_state,
        ]
    )

    # LSTM
    x = (history - x_mean) / x_std

    x_tensor = torch.tensor(
        x,
        dtype=torch.float32,
    ).unsqueeze(0)

    with torch.no_grad():
        prediction_norm = (
            lstm(x_tensor)
            .cpu()
            .numpy()
        )

    forecast = (
        prediction_norm[0] * y_std
        + y_mean
    )

    forecast = np.maximum(
        forecast,
        0.0,
    )

    # Meta state
    current_traffic = history[-1][:12]

    phase = np.array(
        [float(view["phase"])],
        dtype=np.float32,
    )

    phase_time = np.array(
        [float(view["phase_time"]) / 60.0],
        dtype=np.float32,
    )

    meta_state = np.concatenate(
        [
            current_traffic,
            forecast.reshape(-1),
            phase,
            phase_time,
        ]
    ).astype(np.float32)

    probabilities = (
        meta.probs(meta_state)
        .detach()
        .cpu()
        .numpy()
    )

    action = meta.act(
        meta_state,
        deterministic=True,
    )

    print(
        f"decision={decision:02d} | "
        f"sim_time={env.sim_time:6.1f}s | "
        f"phase={view['phase']} | "
        f"phase_time={view['phase_time']:5.1f}s | "
        f"controller={CONTROLLERS[action]:12s} | "
        f"confidence={probabilities[action]:.3f}"
    )


# ---------------------------------------------------------
# Close
# ---------------------------------------------------------
env.close()

print("\n" + "=" * 60)
print("REAL LSTM -> META-SAC INTEGRATION COMPLETE")
print("=" * 60)

print("PASS: SUMO produced real traffic states.")
print("PASS: 12-step history was constructed.")
print("PASS: LSTM generated 6-step forecast.")
print("PASS: Forecast was connected to Meta-SAC.")
print("PASS: Meta-SAC received 86-D real state.")
print("PASS: Meta-SAC selected controllers.")
print("PASS: No NaN / Inf detected.")