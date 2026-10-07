from pathlib import Path
import sys

# ============================================================
# Project bootstrap
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# Imports
# ============================================================

import numpy as np
import torch
import yaml

from env.sumo_env import SumoTrafficEnv
from models.lstm_predictor import TrafficLSTM


# ============================================================
# Configuration
# ============================================================

CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "traffic_lstm.pt"


with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)


# ============================================================
# Feature configuration
# ============================================================

INPUT_SIZE = config["features"]["input_size"]          # 14
OUTPUT_SIZE = config["features"]["output_size"]        # 12
HISTORY_LENGTH = config["features"]["history_length"]  # 12
HORIZON = config["features"]["forecast_horizon"]      # 6


# ============================================================
# Load trained LSTM
# ============================================================

print("=" * 60)
print("LSTM + META-SAC INTEGRATION TEST")
print("=" * 60)

print()
print("Loading checkpoint...")

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=False,
)


model = TrafficLSTM(
    input_size=checkpoint["input_size"],
    output_size=checkpoint["output_size"],
    hidden_size=config["lstm"]["hidden_size"],
    num_layers=config["lstm"]["num_layers"],
    horizon=checkpoint["horizon"],
    dropout=config["lstm"]["dropout"],
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("LSTM checkpoint loaded successfully.")


# ============================================================
# Load normalization statistics
# ============================================================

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


# Prevent division by zero
x_std = np.maximum(x_std, 1e-6)
y_std = np.maximum(y_std, 1e-6)


print()
print("Normalization statistics:")
print("  x_mean:", x_mean.shape)
print("  x_std :", x_std.shape)
print("  y_mean:", y_mean.shape)
print("  y_std :", y_std.shape)


# ============================================================
# Create SUMO environment
# ============================================================

print()
print("Starting SUMO environment...")

env = SumoTrafficEnv(
    cfg=config,
)

observation, info = env.reset()

print("SUMO started successfully.")


# ============================================================
# Helper: extract 12 traffic variables
# ============================================================
def get_current_traffic(env):
    """
    Return the 12 traffic variables used by the LSTM.

    Order:

        0-3   queues
        4-7   waiting times
        8-11  occupancy

    The signal information is kept separately.
    """

    view = env.rule_view()

    queues = np.asarray(
        view["queues"],
        dtype=np.float32,
    )

    waiting = np.asarray(
        view["waiting"],
        dtype=np.float32,
    )

    occupancy = np.asarray(
        view["occupancy"],
        dtype=np.float32,
    )

    traffic = np.concatenate(
        [
            queues,
            waiting,
            occupancy,
        ]
    )

    return traffic.astype(np.float32)


# ============================================================
# Helper: construct 14-dimensional LSTM input
# ============================================================

def build_lstm_state(env):
    """
    Construct:

        12 traffic variables
        + current phase
        + current phase time

    = 14 variables
    """

    traffic = get_current_traffic(env)

    view = env.rule_view()

    phase = np.array(
        [float(view["phase"])],
        dtype=np.float32,
    )

    phase_time = np.array(
        [
            min(
                float(view["phase_time"]) / env.max_green,
                1.0,
            )
        ],
        dtype=np.float32,
    )

    state = np.concatenate(
        [
            traffic,
            phase,
            phase_time,
        ]
    )

    return state.astype(np.float32)


# ============================================================
# Collect history
# ============================================================

print()
print("=" * 60)
print("COLLECTING LSTM HISTORY")
print("=" * 60)

history = []


for step in range(HISTORY_LENGTH):

    state = build_lstm_state(env)

    history.append(state)

    print(
        f"step={step + 1:02d} | "
        f"state_shape={state.shape} | "
        f"phase={state[12]:.0f} | "
        f"phase_time={state[13]:.3f}"
    )

    # Alternate actions simply to make the signal evolve.
    action = step % 2

    env.step(action)


history = np.asarray(
    history,
    dtype=np.float32,
)

print()
print("History shape:", history.shape)


# ============================================================
# Verify history
# ============================================================

assert history.shape == (
    HISTORY_LENGTH,
    INPUT_SIZE,
), (
    f"Unexpected history shape: {history.shape}"
)

print("PASS: LSTM history has correct shape.")


# ============================================================
# Normalize history
# ============================================================

history_normalized = (
    history - x_mean
) / x_std


# Add batch dimension
lstm_input = torch.from_numpy(
    history_normalized
).unsqueeze(0)


print()
print("LSTM input shape:", tuple(lstm_input.shape))

assert tuple(lstm_input.shape) == (
    1,
    HISTORY_LENGTH,
    INPUT_SIZE,
)

print("PASS: LSTM input shape correct.")


# ============================================================
# LSTM prediction
# ============================================================

with torch.no_grad():

    prediction_normalized = model(
        lstm_input
    )


print()
print(
    "Normalized prediction shape:",
    tuple(prediction_normalized.shape),
)


assert tuple(
    prediction_normalized.shape
) == (
    1,
    HORIZON,
    OUTPUT_SIZE,
)

print("PASS: LSTM output shape correct.")


# ============================================================
# Denormalize forecast
# ============================================================

prediction_normalized = (
    prediction_normalized
    .cpu()
    .numpy()[0]
)

forecast = (
    prediction_normalized * y_std
) + y_mean


forecast = forecast.astype(
    np.float32
)


print()
print("Forecast shape:", forecast.shape)

assert forecast.shape == (
    HORIZON,
    OUTPUT_SIZE,
)

print("PASS: Forecast shape = (6, 12).")


# ============================================================
# Physical validity check
# ============================================================

raw_forecast = forecast.copy()

# Traffic quantities cannot be negative.
forecast = np.maximum(
    forecast,
    0.0,
)


print()
print("Negative values before clipping:",
      int((raw_forecast < 0).sum()))

print("Negative values after clipping:",
      int((forecast < 0).sum()))


# ============================================================
# Current state for Meta-SAC
# ============================================================

current_state = history[-1]

current_traffic = current_state[
    :OUTPUT_SIZE
]

current_phase = current_state[
    12:13
]

current_phase_time = current_state[
    13:14
]


# ============================================================
# Build Meta-SAC observation
# ============================================================

forecast_flat = forecast.reshape(-1)

meta_state = np.concatenate(
    [
        current_traffic,
        forecast_flat,
        current_phase,
        current_phase_time,
    ]
).astype(np.float32)


# ============================================================
# Verify Meta-SAC state
# ============================================================

expected_meta_size = (
    OUTPUT_SIZE
    + HORIZON * OUTPUT_SIZE
    + 2
)

print()
print("=" * 60)
print("META-SAC STATE")
print("=" * 60)

print("Current traffic :", current_traffic.shape)
print("Forecast        :", forecast.shape)
print("Forecast flat   :", forecast_flat.shape)
print("Phase           :", current_phase.shape)
print("Phase time      :", current_phase_time.shape)

print()
print("Expected state size:", expected_meta_size)
print("Actual state size  :", meta_state.shape)


assert meta_state.shape == (
    expected_meta_size,
)

assert expected_meta_size == 86

print()
print("PASS: Meta-SAC observation size = 86.")


# ============================================================
# Display forecast
# ============================================================

feature_names = [
    "north_density",
    "south_density",
    "east_density",
    "west_density",
    "north_queue",
    "south_queue",
    "east_queue",
    "west_queue",
    "north_arrival_rate",
    "south_arrival_rate",
    "east_arrival_rate",
    "west_arrival_rate",
]


print()
print("=" * 60)
print("FORECAST")
print("=" * 60)

for t in range(HORIZON):

    print()
    print(f"t+{t + 1}")

    for i, name in enumerate(feature_names):

        print(
            f"  {name:<22} "
            f"{forecast[t, i]:.6f}"
        )


# ============================================================
# Run several integration steps
# ============================================================

print()
print("=" * 60)
print("RUNNING INTEGRATION LOOP")
print("=" * 60)

for step in range(10):

    # Get current LSTM state
    current = build_lstm_state(env)

    # Update history
    history = np.concatenate(
        [
            history[1:],
            current[None, :],
        ],
        axis=0,
    )

    # Normalize
    history_normalized = (
        history - x_mean
    ) / x_std

    lstm_input = torch.from_numpy(
        history_normalized
    ).unsqueeze(0)

    # Predict
    with torch.no_grad():

        pred_norm = model(
            lstm_input
        )

    pred_norm = (
        pred_norm
        .cpu()
        .numpy()[0]
    )

    pred = (
        pred_norm * y_std
    ) + y_mean

    pred = np.maximum(
        pred,
        0.0,
    ).astype(np.float32)

    # Current traffic
    current_traffic = current[:12]

    current_phase = current[12:13]

    current_phase_time = current[13:14]

    # Build Meta-SAC state
    meta_state = np.concatenate(
        [
            current_traffic,
            pred.reshape(-1),
            current_phase,
            current_phase_time,
        ]
    ).astype(np.float32)

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    assert meta_state.shape == (86,)

    assert np.all(
        np.isfinite(meta_state)
    )

    # --------------------------------------------------------
    # Print
    # --------------------------------------------------------

    print(
        f"step={step + 1:02d} | "
        f"sim_time={env.sim_time:6.1f}s | "
        f"phase={int(current_phase[0])} | "
        f"phase_time={current_phase_time[0]:.3f} | "
        f"meta_state={meta_state.shape}"
    )

    # Use alternating logical signal actions
    action = step % 2

    env.step(action)


# ============================================================
# Cleanup
# ============================================================

env.close()


print()
print("=" * 60)
print("INTEGRATION TEST COMPLETE")
print("=" * 60)

print("PASS: SUMO -> history -> LSTM -> forecast")
print("PASS: Forecast -> Meta-SAC state")
print("PASS: Meta-SAC state dimension = 86")
print("PASS: No NaN / Inf detected")
print()
print("The LSTM and SUMO are ready for Meta-SAC integration.")