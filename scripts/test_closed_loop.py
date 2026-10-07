from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from env.sumo_env import SumoTrafficEnv
from models.lstm_predictor import TrafficLSTM
from models.meta_sac import DiscreteSAC
from controllers.controller_manager import ControllerManager


LSTM_CHECKPOINT = ROOT / "checkpoints" / "traffic_lstm.pt"

CONTROLLER_NAMES = {
    0: "Fixed-Time",
    1: "Webster",
    2: "SOTL",
    3: "SAC Expert",
}


def build_lstm_features(view):
    """
    Construct the exact 14-dimensional feature vector used
    by the LSTM training pipeline.

    Order:

    0-3   densities
    4-7   queues
    8-11  arrival rates
    12    phase
    13    normalized phase time
    """

    density = np.asarray(
        view["occupancy"],
        dtype=np.float32,
    )

    queues = np.asarray(
        view["queues"],
        dtype=np.float32,
    )

    arrivals = np.asarray(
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

    return np.concatenate(
        [
            density,
            queues,
            arrivals,
            phase,
            phase_time,
        ]
    ).astype(np.float32)


def build_meta_state(
    current_traffic,
    forecast,
    phase,
    phase_time,
):
    """
    Construct the 86-dimensional Meta-SAC state.

    12 current traffic variables
    + 72 forecast variables
    + 1 phase
    + 1 phase time
    = 86
    """

    state = np.concatenate(
        [
            current_traffic,
            forecast.reshape(-1),
            np.array([phase], dtype=np.float32),
            np.array(
                [phase_time / 60.0],
                dtype=np.float32,
            ),
        ]
    )

    return state.astype(np.float32)


def main():

    print("=" * 70)
    print("CLOSED-LOOP HATCS TEST")
    print("=" * 70)

    # ---------------------------------------------------------
    # Configuration
    # ---------------------------------------------------------

    with open(ROOT / "configs" / "config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    # ---------------------------------------------------------
    # Load LSTM
    # ---------------------------------------------------------

    print("\nLoading LSTM checkpoint...")

    checkpoint = torch.load(
        LSTM_CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    input_size = checkpoint["input_size"]
    output_size = checkpoint["output_size"]
    history_length = checkpoint["history"]
    horizon = checkpoint["horizon"]

    model = TrafficLSTM(
        input_size=input_size,
        output_size=output_size,
        hidden_size=cfg["lstm"]["hidden_size"],
        num_layers=cfg["lstm"]["num_layers"],
        horizon=horizon,
        dropout=cfg["lstm"]["dropout"],
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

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

    print("PASS: LSTM loaded")

    # ---------------------------------------------------------
    # Meta-SAC
    # ---------------------------------------------------------

    meta_state_dim = (
        output_size
        + horizon * output_size
        + 2
    )

    print(
        f"Meta-SAC state dimension: "
        f"{meta_state_dim}"
    )

    meta = DiscreteSAC(
        state_dim=meta_state_dim,
        n_actions=4,
        lr=cfg["meta"]["actor_lr"],
        gamma=cfg["meta"]["gamma"],
        tau=cfg["meta"]["tau"],
        alpha=cfg["meta"]["alpha"],
        capacity=cfg["meta"]["replay_size"],
    )

    print("PASS: Meta-SAC created")

    # ---------------------------------------------------------
    # Controller Manager
    # ---------------------------------------------------------

    manager = ControllerManager(
        cfg,
        meta_state_dim=meta_state_dim,
        device="cpu",
    )

    print("PASS: Controller manager created")

    # ---------------------------------------------------------
    # SUMO
    # ---------------------------------------------------------

    print("\nStarting SUMO...")

    env = SumoTrafficEnv(
        cfg=cfg,
        gui=False,
    )

    env.reset()

    print("PASS: SUMO started")

    # ---------------------------------------------------------
    # History buffer
    # ---------------------------------------------------------

    history = []

    print("\nCollecting initial history...")

    for i in range(history_length):

        view = env.rule_view()

        features = build_lstm_features(view)

        history.append(features)

        env.step(
            int(view["phase"])
        )

        print(
            f"history={i+1:02d} | "
            f"sim_time={env.sim_time:6.1f}s | "
            f"phase={view['phase']} | "
            f"phase_time={view['phase_time']:5.1f}s"
        )

    history = np.asarray(
        history,
        dtype=np.float32,
    )

    assert history.shape == (
        history_length,
        input_size,
    )

    print(
        f"\nHistory shape: {history.shape}"
    )
    print("PASS: History collected")

    # ---------------------------------------------------------
    # Closed loop
    # ---------------------------------------------------------

    print("\n" + "=" * 70)
    print("STARTING CLOSED LOOP")
    print("=" * 70)

    controller_counts = {
        0: 0,
        1: 0,
        2: 0,
        3: 0,
    }

    previous_phase = env.stage

    for decision in range(1, 51):

        # =====================================================
        # CURRENT STATE
        # =====================================================

        view = env.rule_view()

        current_features = build_lstm_features(view)

        current_traffic = current_features[:output_size]

        # =====================================================
        # LSTM FORECAST
        # =====================================================

        x = (
            history - x_mean
        ) / x_std

        x = torch.as_tensor(
            x,
            dtype=torch.float32,
        ).unsqueeze(0)

        with torch.no_grad():

            prediction = model(x)

        prediction = (
            prediction.numpy()[0]
            * y_std
            + y_mean
        )

        forecast = np.maximum(
            prediction,
            0.0,
        ).astype(np.float32)

        # =====================================================
        # META-SAC STATE
        # =====================================================

        meta_state = build_meta_state(
            current_traffic=current_traffic,
            forecast=forecast,
            phase=view["phase"],
            phase_time=view["phase_time"],
        )

        assert meta_state.shape == (
            meta_state_dim,
        )

        # =====================================================
        # META-SAC SELECTS CONTROLLER
        # =====================================================

        controller_id = meta.act(
            meta_state,
            deterministic=True,
        )

        controller_counts[
            controller_id
        ] += 1

        # =====================================================
        # SELECTED CONTROLLER ACTS
        # =====================================================

        target_stage = manager.act(
            controller_id=controller_id,
            rule_obs=view,
            meta_state=meta_state,
        )

        # =====================================================
        # SEND ACTION TO SUMO
        # =====================================================

        obs, reward, terminated, truncated, info = env.step(
            target_stage
        )

        # =====================================================
        # UPDATE HISTORY
        # =====================================================

        new_view = env.rule_view()

        new_features = build_lstm_features(
            new_view
        )

        history = np.vstack(
            [
                history[1:],
                new_features,
            ]
        )

        # =====================================================
        # DETECT SIGNAL CHANGE
        # =====================================================

        phase_changed = (
            new_view["phase"]
            != previous_phase
        )

        if phase_changed:
            change_marker = " <--- PHASE CHANGE"
        else:
            change_marker = ""

        previous_phase = new_view["phase"]

        # =====================================================
        # PRINT
        # =====================================================

        print(
            f"decision={decision:02d} | "
            f"time={env.sim_time:6.1f}s | "
            f"phase={new_view['phase']} | "
            f"phase_time={new_view['phase_time']:5.1f}s | "
            f"controller={CONTROLLER_NAMES[controller_id]:<11} | "
            f"target={target_stage} | "
            f"reward={reward:8.3f}"
            f"{change_marker}"
        )

        if terminated or truncated:
            print("\nSUMO episode ended.")
            break

    # ---------------------------------------------------------
    # Summary
    # ---------------------------------------------------------

    print("\n" + "=" * 70)
    print("CLOSED-LOOP SUMMARY")
    print("=" * 70)

    for controller_id, count in controller_counts.items():

        print(
            f"{CONTROLLER_NAMES[controller_id]:<12}: "
            f"{count:3d} decisions"
        )

    print("\n" + "=" * 70)
    print("CLOSED-LOOP HATCS TEST COMPLETE")
    print("=" * 70)

    print("PASS: SUMO -> LSTM")
    print("PASS: LSTM -> forecast")
    print("PASS: forecast -> Meta-SAC")
    print("PASS: Meta-SAC -> controller")
    print("PASS: controller -> target stage")
    print("PASS: target stage -> SUMO")
    print("PASS: Closed-loop execution completed")

    env.close()


if __name__ == "__main__":
    main()