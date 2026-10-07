import os
import sys

import numpy as np
import torch
import yaml

sys.path.insert(
    0,
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
)

from models.lstm_predictor import TrafficLSTM


CONFIG_PATH = "configs/config.yaml"
DATA_PATH = "data/lstm_states.npy"
CHECKPOINT_PATH = "checkpoints/traffic_lstm.pt"


FEATURE_NAMES = [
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


def load_config():
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def build_sequences(
    states,
    episode_length,
    history,
    horizon,
    input_size,
    output_size,
):
    X = []
    Y = []

    num_episodes = len(states) // episode_length

    for episode in range(num_episodes):

        start = episode * episode_length
        end = start + episode_length

        episode_states = states[start:end]

        max_start = (
            episode_length
            - history
            - horizon
            + 1
        )

        for i in range(max_start):

            x = episode_states[
                i:i + history,
                :input_size
            ]

            y = episode_states[
                i + history:
                i + history + horizon,
                :output_size
            ]

            X.append(x)
            Y.append(y)

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(Y, dtype=np.float32),
    )


def main():

    config = load_config()

    input_size = config["features"]["input_size"]
    output_size = config["features"]["output_size"]
    history = config["features"]["history_length"]
    horizon = config["features"]["forecast_horizon"]

    episode_seconds = config["sumo"]["episode_seconds"]
    step_length = config["sumo"]["step_length"]

    episode_length = int(
        episode_seconds / step_length
    )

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

    x_mean = checkpoint["x_mean"]
    x_std = checkpoint["x_std"]

    y_mean = checkpoint["y_mean"]
    y_std = checkpoint["y_std"]

    states = np.load(DATA_PATH)

    X, Y = build_sequences(
        states,
        episode_length,
        history,
        horizon,
        input_size,
        output_size,
    )

    split = int(0.8 * len(X))

    X_val = X[split:]
    Y_val = Y[split:]

    X_val_norm = (
        X_val - x_mean
    ) / x_std

    X_tensor = torch.tensor(
        X_val_norm,
        dtype=torch.float32,
    )

    with torch.no_grad():

        predictions_norm = model(
            X_tensor
        ).numpy()

    predictions = (
        predictions_norm * y_std
        + y_mean
    )

    # ---------------------------------------------------------
    # Overall metrics
    # ---------------------------------------------------------

    error = predictions - Y_val

    mae = np.mean(
        np.abs(error)
    )

    rmse = np.sqrt(
        np.mean(error ** 2)
    )

    print()
    print("=" * 60)
    print("LSTM EVALUATION")
    print("=" * 60)

    print(
        f"X shape             : {X.shape}"
    )

    print(
        f"Y shape             : {Y.shape}"
    )

    print(
        f"Validation samples  : {len(X_val)}"
    )

    print()
    print("=" * 60)
    print("OVERALL RESULTS")
    print("=" * 60)

    print(
        f"MAE  : {mae:.6f}"
    )

    print(
        f"RMSE : {rmse:.6f}"
    )

    # ---------------------------------------------------------
    # Per-feature metrics
    # ---------------------------------------------------------

    print()
    print("=" * 60)
    print("PER-FEATURE RESULTS")
    print("=" * 60)

    for feature in range(output_size):

        feature_error = (
            predictions[:, :, feature]
            - Y_val[:, :, feature]
        )

        feature_mae = np.mean(
            np.abs(feature_error)
        )

        feature_rmse = np.sqrt(
            np.mean(feature_error ** 2)
        )

        print(
            f"{FEATURE_NAMES[feature]:<22}"
            f" MAE={feature_mae:.6f}"
            f" RMSE={feature_rmse:.6f}"
        )

    # ---------------------------------------------------------
    # Horizon metrics
    # ---------------------------------------------------------

    print()
    print("=" * 60)
    print("HORIZON RESULTS")
    print("=" * 60)

    for h in range(horizon):

        horizon_error = (
            predictions[:, h, :]
            - Y_val[:, h, :]
        )

        horizon_mae = np.mean(
            np.abs(horizon_error)
        )

        horizon_rmse = np.sqrt(
            np.mean(horizon_error ** 2)
        )

        print(
            f"t+{h + 1}: "
            f"MAE={horizon_mae:.6f} "
            f"RMSE={horizon_rmse:.6f}"
        )

    # ---------------------------------------------------------
    # Example forecast
    # ---------------------------------------------------------

    sample = 0

    print()
    print("=" * 60)
    print("EXAMPLE FORECAST")
    print("=" * 60)

    for h in range(horizon):

        print()
        print(f"t+{h + 1}")

        for feature in range(output_size):

            actual = Y_val[
                sample,
                h,
                feature,
            ]

            predicted = predictions[
                sample,
                h,
                feature,
            ]

            print(
                f"{FEATURE_NAMES[feature]:<22}"
                f" actual={actual:.4f}"
                f" predicted={predicted:.4f}"
            )


if __name__ == "__main__":
    main()