from __future__ import annotations

import os
import sys
import copy
import tempfile

import numpy as np
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from env.sumo_env import SumoTrafficEnv
from models.lstm_predictor import TrafficLSTM
from models.meta_sac import DiscreteSAC


# ============================================================
# CONTROLLER DEFINITIONS
# ============================================================

ACTIONS = {
    0: "Fixed-Time",
    1: "Webster",
    2: "SOTL",
    3: "SAC Expert",
}


# ============================================================
# TRAFFIC SCENARIOS
# ============================================================

SCENARIOS = {
    "balanced": {
        "north_flow": 360,
        "south_flow": 360,
        "east_flow": 240,
        "west_flow": 240,
    },

    "ns_heavy": {
        "north_flow": 600,
        "south_flow": 600,
        "east_flow": 120,
        "west_flow": 120,
    },

    "ew_heavy": {
        "north_flow": 120,
        "south_flow": 120,
        "east_flow": 600,
        "west_flow": 600,
    },

    "asymmetric": {
        "north_flow": 600,
        "south_flow": 300,
        "east_flow": 450,
        "west_flow": 150,
    },
}


# ============================================================
# LOAD CONFIG
# ============================================================

def load_config():

    config_path = os.path.join(
        ROOT,
        "configs",
        "config.yaml",
    )

    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ============================================================
# LOAD LSTM
# ============================================================

def load_lstm(cfg):

    checkpoint_path = os.path.join(
        ROOT,
        "checkpoints",
        "traffic_lstm.pt",
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    model = TrafficLSTM(
        input_size=cfg["features"]["input_size"],
        hidden_size=cfg["lstm"]["hidden_size"],
        output_size=cfg["features"]["output_size"],
        num_layers=cfg["lstm"]["num_layers"],
        dropout=cfg["lstm"]["dropout"],
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, checkpoint


# ============================================================
# LOAD META-SAC
# ============================================================

def load_meta(cfg):

    checkpoint_path = os.path.join(
        ROOT,
        "checkpoints",
        "meta_sac.pt",
    )

    meta_state_dim = (
        cfg["features"]["input_size"]
        +
        cfg["features"]["forecast_horizon"]
        *
        cfg["features"]["output_size"]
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

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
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

    meta.actor.eval()
    meta.q1.eval()
    meta.q2.eval()

    return meta


# ============================================================
# HISTORY PADDING
# ============================================================

def padded_history(history, length):

    history = list(history)

    if len(history) >= length:

        return np.asarray(
            history[-length:],
            dtype=np.float32,
        )

    if len(history) == 0:

        raise ValueError(
            "History is empty."
        )

    first = history[0]

    padding = [
        first.copy()
        for _ in range(length - len(history))
    ]

    return np.asarray(
        padding + history,
        dtype=np.float32,
    )


# ============================================================
# BUILD META STATE
# ============================================================

def build_meta_state(
    current_state,
    history,
    lstm,
    checkpoint,
    cfg,
):

    history_length = (
        cfg["features"]["history_length"]
    )

    forecast_horizon = (
        cfg["features"]["forecast_horizon"]
    )

    # --------------------------------------------------------
    # Build LSTM history
    # --------------------------------------------------------

    x = padded_history(
        history,
        history_length,
    )

    # --------------------------------------------------------
    # Normalisation statistics
    # --------------------------------------------------------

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

    x_std = np.maximum(x_std, 1e-6)
    y_std = np.maximum(y_std, 1e-6)

    # --------------------------------------------------------
    # Normalize LSTM input
    # --------------------------------------------------------

    x_norm = (
        x - x_mean
    ) / (
        x_std + 1e-8
    )

    x_tensor = torch.as_tensor(
        x_norm,
        dtype=torch.float32,
    ).unsqueeze(0)

    # --------------------------------------------------------
    # LSTM prediction
    # --------------------------------------------------------

    with torch.no_grad():

        prediction = lstm(
            x_tensor
        )

    prediction = (
        prediction
        .squeeze(0)
        .cpu()
        .numpy()
    )

    # --------------------------------------------------------
    # Denormalize prediction
    # --------------------------------------------------------

    prediction = (
        prediction
        *
        (y_std + 1e-8)
        +
        y_mean
    )

    # Traffic quantities cannot be negative.

    prediction = np.clip(
        prediction,
        0.0,
        None,
    )

    prediction = prediction.reshape(
        forecast_horizon,
        -1,
    )

    # --------------------------------------------------------
    # Current state + predicted traffic
    # --------------------------------------------------------

    state = np.concatenate(
        [
            np.asarray(
                current_state,
                dtype=np.float32,
            ),

            prediction.reshape(-1).astype(
                np.float32
            ),
        ]
    )

    if state.shape != (86,):

        raise ValueError(
            f"Expected meta state shape "
            f"(86,), got {state.shape}"
        )

    if not np.all(
        np.isfinite(state)
    ):

        raise ValueError(
            "Meta state contains NaN or Inf."
        )

    return state


# ============================================================
# CREATE TEMPORARY ROUTE FILE
# ============================================================

def create_scenario_route(
    original_route,
    scenario_values,
):

    with open(
        original_route,
        "r",
    ) as f:

        xml_text = f.read()

    import xml.etree.ElementTree as ET

    root = ET.fromstring(
        xml_text
    )

    found = set()

    for flow in root.findall("flow"):

        flow_id = flow.get("id")

        if flow_id in scenario_values:

            flow.set(
                "vehsPerHour",
                str(
                    scenario_values[flow_id]
                ),
            )

            found.add(flow_id)

    missing = (
        set(scenario_values.keys())
        - found
    )

    if missing:

        raise ValueError(
            "Could not find flow IDs: "
            + ", ".join(sorted(missing))
        )

    fd, temp_path = tempfile.mkstemp(
        suffix=".rou.xml",
        prefix="diagnostic_",
        dir=os.path.dirname(
            original_route
        ),
    )

    os.close(fd)

    tree = ET.ElementTree(root)

    tree.write(
        temp_path,
        encoding="utf-8",
        xml_declaration=True,
    )

    return temp_path


# ============================================================
# RUN ONE SCENARIO
# ============================================================

def run_scenario(
    base_cfg,
    scenario_name,
    scenario_values,
    lstm,
    lstm_checkpoint,
    meta,
):

    print()
    print("=" * 70)
    print(
        f"SCENARIO: {scenario_name.upper()}"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # Create temporary route file
    # --------------------------------------------------------

    original_route = os.path.join(
        ROOT,
        base_cfg["sumo"]["route_file"],
    )

    temp_route = create_scenario_route(
        original_route,
        scenario_values,
    )

    # --------------------------------------------------------
    # Make a separate config for this scenario
    # --------------------------------------------------------

    cfg = copy.deepcopy(
        base_cfg
    )

    # SumoTrafficEnv expects this path
    # relative to the project root.

    cfg["sumo"]["route_file"] = (
        temp_route
    )

    env = None

    try:

        env = SumoTrafficEnv(
            cfg,
            gui=False,
        )

        state, info = env.reset(
            seed=42
        )

        history = [
            state.copy()
        ]

        probabilities = []

        terminated = False
        truncated = False

        # ----------------------------------------------------
        # Inspect first 10 meta decisions
        # ----------------------------------------------------

        for decision in range(10):

            meta_state = build_meta_state(
                current_state=state,
                history=history,
                lstm=lstm,
                checkpoint=lstm_checkpoint,
                cfg=cfg,
            )

            # ------------------------------------------------
            # Actor probabilities
            # ------------------------------------------------

            with torch.no_grad():

                p = meta.probs(
                    np.asarray(
                        meta_state
                    )[None]
                )[0]

                p = (
                    p
                    .cpu()
                    .numpy()
                )

            greedy = int(
                np.argmax(p)
            )

            probabilities.append(
                p.copy()
            )

            # ------------------------------------------------
            # Print decision
            # ------------------------------------------------

            print()
            print(
                f"Decision "
                f"{decision + 1:02d}"
            )

            for action_id in range(4):

                print(
                    f"  "
                    f"{ACTIONS[action_id]:<12}: "
                    f"{p[action_id]:.4f}"
                )

            print(
                f"  Greedy     : "
                f"{ACTIONS[greedy]}"
            )

            # ------------------------------------------------
            # Advance simulation
            #
            # We deliberately use action 0 here.
            #
            # This diagnostic is measuring whether the
            # actor responds differently to the traffic
            # regime. It is NOT evaluating controllers.
            # ------------------------------------------------

            for _ in range(
                cfg["meta"]["decision_interval"]
            ):

                state, _, terminated, truncated, info = (
                    env.step(0)
                )

                history.append(
                    state.copy()
                )

                if (
                    terminated
                    or truncated
                ):
                    break

            if (
                terminated
                or truncated
            ):
                break

        # ----------------------------------------------------
        # Average probabilities
        # ----------------------------------------------------

        probabilities = np.asarray(
            probabilities,
            dtype=np.float32,
        )

        print()
        print("-" * 70)
        print(
            f"AVERAGE ACTOR PROBABILITIES "
            f"— {scenario_name.upper()}"
        )
        print("-" * 70)

        for action_id in range(4):

            print(
                f"{ACTIONS[action_id]:<12}: "
                f"{probabilities[:, action_id].mean():.4f}"
            )

        print(
            f"\nDecisions inspected: "
            f"{len(probabilities)}"
        )

        return probabilities

    finally:

        if env is not None:

            env.close()

        # ----------------------------------------------------
        # Delete temporary route file
        # ----------------------------------------------------

        if os.path.exists(
            temp_route
        ):

            os.remove(
                temp_route
            )


# ============================================================
# MAIN
# ============================================================

def main():

    cfg = load_config()

    print(
        "=" * 70
    )

    print(
        "META-SAC MULTI-SCENARIO DIAGNOSTIC"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------
    # Load LSTM
    # --------------------------------------------------------

    print(
        "\nLoading LSTM..."
    )

    lstm, lstm_checkpoint = load_lstm(
        cfg
    )

    print(
        "LSTM loaded."
    )

    # --------------------------------------------------------
    # Load Meta-SAC
    # --------------------------------------------------------

    print(
        "\nLoading Meta-SAC..."
    )

    meta = load_meta(
        cfg
    )

    print(
        "Meta-SAC loaded."
    )

    # --------------------------------------------------------
    # Run scenarios
    # --------------------------------------------------------

    all_results = {}

    for (
        scenario_name,
        scenario_values,
    ) in SCENARIOS.items():

        all_results[
            scenario_name
        ] = run_scenario(
            base_cfg=cfg,
            scenario_name=scenario_name,
            scenario_values=scenario_values,
            lstm=lstm,
            lstm_checkpoint=lstm_checkpoint,
            meta=meta,
        )

    # --------------------------------------------------------
    # Final comparison
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "FINAL SCENARIO COMPARISON"
    )
    print("=" * 70)

    print()

    header = (
        f"{'Scenario':<15}"
        f"{'Fixed':>10}"
        f"{'Webster':>10}"
        f"{'SOTL':>10}"
        f"{'SAC':>10}"
    )

    print(header)
    print("-" * 55)

    for (
        scenario_name,
        probabilities,
    ) in all_results.items():

        avg = probabilities.mean(
            axis=0
        )

        print(
            f"{scenario_name:<15}"
            f"{avg[0]:>10.4f}"
            f"{avg[1]:>10.4f}"
            f"{avg[2]:>10.4f}"
            f"{avg[3]:>10.4f}"
        )

    print()
    print("=" * 70)
    print(
        "DIAGNOSTIC COMPLETE"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()