from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import yaml

from env.sumo_env import SumoTrafficEnv
from models.lstm_predictor import TrafficLSTM
from models.meta_sac import DiscreteSAC


# =============================================================
# CONFIG
# =============================================================

CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

LSTM_CHECKPOINT = (
    PROJECT_ROOT
    / "checkpoints"
    / "traffic_lstm.pt"
)

META_CHECKPOINT = (
    PROJECT_ROOT
    / "checkpoints"
    / "meta_sac.pt"
)


# =============================================================
# HISTORY
# =============================================================

def padded_history(history, H, dim):

    arr = np.asarray(
        history[-H:],
        dtype=np.float32,
    )

    if len(arr) < H:

        if len(arr) > 0:

            arr = np.pad(
                arr,
                (
                    (H - len(arr), 0),
                    (0, 0),
                ),
                mode="edge",
            )

        else:

            arr = np.zeros(
                (H, dim),
                dtype=np.float32,
            )

    return arr


# =============================================================
# BUILD META STATE
# =============================================================

def build_meta_state(
    state,
    history,
    lstm,
    H,
    F,
    dim,
    x_mean,
    x_std,
    y_mean,
    y_std,
):

    hist = padded_history(
        history,
        H,
        dim,
    )

    hist_normalized = (
        hist - x_mean
    ) / (
        x_std + 1e-8
    )

    hist_normalized = hist_normalized.astype(
        np.float32
    )

    with torch.no_grad():

        prediction_normalized = lstm(
            torch.from_numpy(
                hist_normalized[None]
            )
        ).numpy()[0]

    prediction = (
        prediction_normalized
        * (y_std + 1e-8)
        + y_mean
    )

    prediction = np.maximum(
        prediction,
        0.0,
    ).astype(np.float32)

    meta_state = np.concatenate(
        [
            np.asarray(
                state,
                dtype=np.float32,
            ),
            prediction.reshape(-1),
        ]
    ).astype(np.float32)

    if meta_state.shape != (86,):
        raise ValueError(
            f"Invalid meta-state shape: "
            f"{meta_state.shape}"
        )

    return meta_state


# =============================================================
# MAIN
# =============================================================

def main():

    print()
    print("=" * 70)
    print("META-SAC DIAGNOSTIC")
    print("=" * 70)

    # ---------------------------------------------------------
    # Load config
    # ---------------------------------------------------------

    with open(CONFIG_PATH, "r") as f:
        cfg = yaml.safe_load(f)

    seed = int(
        cfg.get("seed", 42)
    )

    np.random.seed(seed)
    torch.manual_seed(seed)

    H = int(
        cfg["features"]["history_length"]
    )

    F = int(
        cfg["features"]["forecast_horizon"]
    )

    dim = int(
        cfg["features"]["input_size"]
    )

    output_size = int(
        cfg["features"]["output_size"]
    )

    # ---------------------------------------------------------
    # Load LSTM
    # ---------------------------------------------------------

    print()
    print("Loading LSTM...")

    checkpoint = torch.load(
        LSTM_CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    lstm = TrafficLSTM(
        input_size=dim,
        output_size=output_size,
        hidden_size=int(
            cfg["lstm"]["hidden_size"]
        ),
        num_layers=int(
            cfg["lstm"]["num_layers"]
        ),
        horizon=F,
        dropout=float(
            cfg["lstm"]["dropout"]
        ),
    )

    lstm.load_state_dict(
        checkpoint["model_state_dict"]
    )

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

    print("LSTM loaded.")

    # ---------------------------------------------------------
    # Load Meta-SAC
    # ---------------------------------------------------------

    print()
    print("Loading Meta-SAC...")

    meta = DiscreteSAC(
        state_dim=86,
        n_actions=4,
        lr=float(
            cfg["meta"]["actor_lr"]
        ),
        gamma=float(
            cfg["meta"]["gamma"]
        ),
        tau=float(
            cfg["meta"]["tau"]
        ),
        alpha=float(
            cfg["meta"]["alpha"]
        ),
        capacity=int(
            cfg["meta"]["replay_size"]
        ),
    )

    meta.load(
        META_CHECKPOINT
    )

    print("Meta-SAC loaded.")

    # ---------------------------------------------------------
    # Create environment
    # ---------------------------------------------------------

    env = SumoTrafficEnv(cfg)

    state, _ = env.reset(
        seed=seed
    )

    state = np.asarray(
        state,
        dtype=np.float32,
    )

    history = [
        state.copy()
    ]

    # ---------------------------------------------------------
    # Diagnostic
    # ---------------------------------------------------------

    decision_interval = int(
        cfg["meta"]["decision_interval"]
    )

    decision_count = 0

    sums = np.zeros(
        4,
        dtype=np.float64,
    )

    try:

        while decision_count < 10:

            meta_state = build_meta_state(
                state=state,
                history=history,
                lstm=lstm,
                H=H,
                F=F,
                dim=dim,
                x_mean=x_mean,
                x_std=x_std,
                y_mean=y_mean,
                y_std=y_std,
            )

            with torch.no_grad():

                probabilities = (
                    meta.probs(
                        meta_state
                    )
                    .cpu()
                    .numpy()
                )

            sums += probabilities

            selected = int(
                np.argmax(probabilities)
            )

            names = [
                "Fixed-Time",
                "Webster",
                "SOTL",
                "SAC Expert",
            ]

            print()
            print(
                f"Decision {decision_count + 1:02d}"
            )

            print(
                f"  Fixed-Time : "
                f"{probabilities[0]:.4f}"
            )

            print(
                f"  Webster    : "
                f"{probabilities[1]:.4f}"
            )

            print(
                f"  SOTL       : "
                f"{probabilities[2]:.4f}"
            )

            print(
                f"  SAC Expert : "
                f"{probabilities[3]:.4f}"
            )

            print(
                f"  Greedy     : "
                f"{names[selected]}"
            )

            # -------------------------------------------------
            # Execute SAC Expert for diagnostic trajectory
            # -------------------------------------------------

            done = False

            for _ in range(
                decision_interval
            ):

                if done:
                    break

                target_stage = 0

                (
                    next_state,
                    reward,
                    term,
                    trunc,
                    info,
                ) = env.step(
                    target_stage
                )

                done = (
                    bool(term)
                    or bool(trunc)
                )

                state = np.asarray(
                    next_state,
                    dtype=np.float32,
                )

                history.append(
                    state.copy()
                )

            decision_count += 1

            if done:
                break

    finally:

        env.close()

    # ---------------------------------------------------------
    # Summary
    # ---------------------------------------------------------

    if decision_count > 0:

        mean_probs = (
            sums / decision_count
        )

        print()
        print("=" * 70)
        print("AVERAGE ACTOR PROBABILITIES")
        print("=" * 70)

        print(
            f"Fixed-Time : {mean_probs[0]:.4f}"
        )

        print(
            f"Webster    : {mean_probs[1]:.4f}"
        )

        print(
            f"SOTL       : {mean_probs[2]:.4f}"
        )

        print(
            f"SAC Expert : {mean_probs[3]:.4f}"
        )

        print()
        print(
            f"Decisions inspected: "
            f"{decision_count}"
        )

    print("=" * 70)


if __name__ == "__main__":
    main()