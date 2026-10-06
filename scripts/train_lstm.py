import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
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
    """
    Build sequences without crossing episode boundaries.

    X:
        historical 14-variable states

    Y:
        future 12-variable traffic states
    """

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

    return np.asarray(X, dtype=np.float32), \
           np.asarray(Y, dtype=np.float32)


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

    hidden_size = config["lstm"]["hidden_size"]
    num_layers = config["lstm"]["num_layers"]
    dropout = config["lstm"]["dropout"]
    learning_rate = config["lstm"]["learning_rate"]
    epochs = config["lstm"]["epochs"]
    batch_size = config["lstm"]["batch_size"]

    print("=" * 60)
    print("LSTM TRAINING")
    print("=" * 60)

    states = np.load(DATA_PATH)

    print(f"Raw states       : {len(states)}")
    print(f"Episode length   : {episode_length}")
    print(f"Input size       : {input_size}")
    print(f"Output size      : {output_size}")
    print(f"History          : {history}")
    print(f"Horizon          : {horizon}")

    if states.ndim != 2:
        raise ValueError(
            f"Expected 2D states, got {states.shape}"
        )

    if states.shape[1] != input_size:
        raise ValueError(
            f"Expected {input_size} features, "
            f"got {states.shape[1]}"
        )

    if len(states) % episode_length != 0:
        raise ValueError(
            "State count is not divisible by episode length."
        )

    # ---------------------------------------------------------
    # Build sequences
    # ---------------------------------------------------------

    X, Y = build_sequences(
        states=states,
        episode_length=episode_length,
        history=history,
        horizon=horizon,
        input_size=input_size,
        output_size=output_size,
    )

    print()
    print(f"X shape          : {X.shape}")
    print(f"Y shape          : {Y.shape}")

    expected_per_episode = (
        episode_length
        - history
        - horizon
        + 1
    )

    expected_total = (
        (len(states) // episode_length)
        * expected_per_episode
    )

    print(
        f"Expected samples : {expected_total}"
    )

    assert len(X) == expected_total

    # ---------------------------------------------------------
    # Train / validation split
    # ---------------------------------------------------------

    split = int(0.8 * len(X))

    X_train = X[:split]
    X_val = X[split:]

    Y_train = Y[:split]
    Y_val = Y[split:]

    print()
    print(f"Train samples    : {len(X_train)}")
    print(f"Validation       : {len(X_val)}")

    # ---------------------------------------------------------
    # Normalisation
    # ---------------------------------------------------------

    x_mean = X_train.reshape(-1, input_size).mean(axis=0)
    x_std = X_train.reshape(-1, input_size).std(axis=0)

    y_mean = Y_train.reshape(-1, output_size).mean(axis=0)
    y_std = Y_train.reshape(-1, output_size).std(axis=0)

    x_std[x_std < 1e-6] = 1.0
    y_std[y_std < 1e-6] = 1.0

    X_train_norm = (
        X_train - x_mean
    ) / x_std

    X_val_norm = (
        X_val - x_mean
    ) / x_std

    Y_train_norm = (
        Y_train - y_mean
    ) / y_std

    Y_val_norm = (
        Y_val - y_mean
    ) / y_std

    # ---------------------------------------------------------
    # PyTorch tensors
    # ---------------------------------------------------------

    X_train_tensor = torch.tensor(
        X_train_norm,
        dtype=torch.float32,
    )

    Y_train_tensor = torch.tensor(
        Y_train_norm,
        dtype=torch.float32,
    )

    X_val_tensor = torch.tensor(
        X_val_norm,
        dtype=torch.float32,
    )

    Y_val_tensor = torch.tensor(
        Y_val_norm,
        dtype=torch.float32,
    )

    train_dataset = TensorDataset(
        X_train_tensor,
        Y_train_tensor,
    )

    val_dataset = TensorDataset(
        X_val_tensor,
        Y_val_tensor,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    # ---------------------------------------------------------
    # Model
    # ---------------------------------------------------------

    model = TrafficLSTM(
        input_size=input_size,
        output_size=output_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        horizon=horizon,
        dropout=dropout,
    )

    criterion = nn.SmoothL1Loss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    # ---------------------------------------------------------
    # Training
    # ---------------------------------------------------------

    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):

        model.train()

        train_loss = 0.0

        for xb, yb in train_loader:

            optimizer.zero_grad()

            prediction = model(xb)

            loss = criterion(
                prediction,
                yb,
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            train_loss += (
                loss.item()
                * xb.size(0)
            )

        train_loss /= len(train_dataset)

        # -----------------------------------------------------
        # Validation
        # -----------------------------------------------------

        model.eval()

        val_loss = 0.0

        with torch.no_grad():

            for xb, yb in val_loader:

                prediction = model(xb)

                loss = criterion(
                    prediction,
                    yb,
                )

                val_loss += (
                    loss.item()
                    * xb.size(0)
                )

        val_loss /= len(val_dataset)

        print(
            f"epoch={epoch:03d} "
            f"train={train_loss:.6f} "
            f"val={val_loss:.6f}"
        )

        # -----------------------------------------------------
        # Save best model
        # -----------------------------------------------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            checkpoint = {
                "model_state_dict":
                    model.state_dict(),

                "input_size":
                    input_size,

                "output_size":
                    output_size,

                "history":
                    history,

                "horizon":
                    horizon,

                "x_mean":
                    x_mean,

                "x_std":
                    x_std,

                "y_mean":
                    y_mean,

                "y_std":
                    y_std,
            }

            os.makedirs(
                os.path.dirname(
                    CHECKPOINT_PATH
                ),
                exist_ok=True,
            )

            torch.save(
                checkpoint,
                CHECKPOINT_PATH,
            )

    print()
    print(
        f"Best validation loss: "
        f"{best_val_loss:.6f}"
    )

    print(
        f"Best model -> "
        f"{CHECKPOINT_PATH}"
    )


if __name__ == "__main__":
    main()