import sys
from pathlib import Path

# ---------------------------------------------------------------------
# Project path
# ---------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import csv

import numpy as np
import torch
import yaml

from env.sumo_env import SumoTrafficEnv
from controllers.rules import (
    FixedTimeController,
    WebsterController,
    SOTLController,
)
from controllers.sac_expert import SACExpert
from models.lstm_predictor import TrafficLSTM
from models.meta_sac import DiscreteSAC


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------
def pad_history(history, H, dim):
    """
    Return the most recent H observations.

    If fewer than H observations are available, pad on the left
    using the earliest available observation.
    """
    arr = np.asarray(history[-H:], dtype=np.float32)

    if len(arr) < H:
        arr = np.pad(
            arr,
            ((H - len(arr), 0), (0, 0)),
            mode="edge",
        )

    return arr


def load_lstm_checkpoint(checkpoint_path):
    """
    Load the trained LSTM and its normalization statistics.
    """

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    required_keys = [
        "model_state_dict",
        "input_size",
        "output_size",
        "history",
        "horizon",
        "x_mean",
        "x_std",
        "y_mean",
        "y_std",
    ]

    for key in required_keys:
        if key not in checkpoint:
            raise KeyError(
                f"LSTM checkpoint is missing required key: {key}"
            )

    input_size = int(checkpoint["input_size"])
    output_size = int(checkpoint["output_size"])
    history = int(checkpoint["history"])
    horizon = int(checkpoint["horizon"])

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

    return (
        checkpoint,
        input_size,
        output_size,
        history,
        horizon,
        x_mean,
        x_std,
        y_mean,
        y_std,
    )


# ---------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------
def main():

    # ================================================================
    # Load configuration
    # ================================================================
    config_path = PROJECT_ROOT / "configs" / "config.yaml"

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    H = int(cfg["features"]["history_length"])
    F = int(cfg["features"]["forecast_horizon"])
    dim = int(cfg["features"]["input_size"])
    output_size = int(cfg["features"]["output_size"])

    print("=" * 70)
    print("HATCS-LSTM EVALUATION")
    print("=" * 70)

    print(f"Input state dimension : {dim}")
    print(f"LSTM output dimension : {output_size}")
    print(f"History length        : {H}")
    print(f"Forecast horizon      : {F}")

    # ================================================================
    # Paths
    # ================================================================
    lstm_checkpoint_path = (
        PROJECT_ROOT / "checkpoints" / "traffic_lstm.pt"
    )

    sac_checkpoint_path = (
        PROJECT_ROOT / "checkpoints" / "sac_expert.pt"
    )

    meta_checkpoint_path = (
        PROJECT_ROOT / "checkpoints" / "meta_sac.pt"
    )

    # ================================================================
    # Load LSTM
    # ================================================================
    (
        lstm_checkpoint,
        checkpoint_input_size,
        checkpoint_output_size,
        checkpoint_history,
        checkpoint_horizon,
        x_mean,
        x_std,
        y_mean,
        y_std,
    ) = load_lstm_checkpoint(lstm_checkpoint_path)

    # Validate checkpoint dimensions
    if checkpoint_input_size != dim:
        raise ValueError(
            f"LSTM checkpoint input size is "
            f"{checkpoint_input_size}, but config specifies {dim}"
        )

    if checkpoint_output_size != output_size:
        raise ValueError(
            f"LSTM checkpoint output size is "
            f"{checkpoint_output_size}, but config specifies {output_size}"
        )

    if checkpoint_history != H:
        raise ValueError(
            f"LSTM checkpoint history is "
            f"{checkpoint_history}, but config specifies {H}"
        )

    if checkpoint_horizon != F:
        raise ValueError(
            f"LSTM checkpoint horizon is "
            f"{checkpoint_horizon}, but config specifies {F}"
        )

    # ---------------------------------------------------------------
    # IMPORTANT:
    # Constructor order is:
    #
    # TrafficLSTM(
    #     input_size,
    #     output_size,
    #     hidden_size,
    #     num_layers,
    #     dropout,
    #     horizon
    # )
    # ---------------------------------------------------------------
    lstm = TrafficLSTM(
        input_size=dim,
        output_size=output_size,
        hidden_size=int(cfg["lstm"]["hidden_size"]),
        num_layers=int(cfg["lstm"]["num_layers"]),
        dropout=float(cfg["lstm"]["dropout"]),
        horizon=F,
    )

    lstm.load_state_dict(
        lstm_checkpoint["model_state_dict"]
    )

    lstm.eval()

    print("LSTM loaded successfully")
    print(
        f"  input_size={dim}, "
        f"output_size={output_size}, "
        f"horizon={F}"
    )

    # ================================================================
    # Load SAC Expert
    # ================================================================
    sac_cfg = cfg["sac"]

    sac_expert = SACExpert(
        state_dim=dim,
        lr=sac_cfg["actor_lr"],
        gamma=sac_cfg["gamma"],
        tau=sac_cfg["tau"],
        alpha=sac_cfg["alpha"],
    )

    sac_expert.load(sac_checkpoint_path)

    print("SAC Expert loaded successfully")

    # ================================================================
    # Classical controllers
    # ================================================================
    fixed = FixedTimeController(
        cycle=cfg["controllers"]["fixed"]["cycle"]
    )

    webster = WebsterController(
        min_green=cfg["controllers"]["webster"]["min_green"],
        max_green=cfg["controllers"]["webster"]["max_green"],
        lost_time=cfg["controllers"]["webster"]["lost_time"],
        cycle=cfg["controllers"]["webster"]["cycle"],
    )

    sotl = SOTLController(
        threshold=cfg["controllers"]["sotl"]["threshold"],
        margin=cfg["controllers"]["sotl"]["margin"],
        min_green=cfg["controllers"]["sotl"]["min_green"],
        max_green=cfg["controllers"]["sotl"]["max_green"],
    )

    # Controller IDs
    #
    # 0 -> Fixed-Time
    # 1 -> Webster
    # 2 -> SOTL
    # 3 -> SAC Expert
    #
    experts = [
        fixed,
        webster,
        sotl,
        sac_expert,
    ]

    # ================================================================
    # Load Meta-SAC
    # ================================================================
    #
    # Meta state:
    #
    # current state:
    #     14
    #
    # LSTM prediction:
    #     6 × 12 = 72
    #
    # total:
    #     14 + 72 = 86
    #
    meta_state_dim = dim + output_size * F

    print(
        f"Meta-SAC state dimension: {meta_state_dim}"
    )

    if meta_state_dim != 86:
        raise ValueError(
            f"Expected Meta-SAC state dimension 86, "
            f"got {meta_state_dim}"
        )

    meta = DiscreteSAC(
        meta_state_dim,
        4,
        lr=cfg["meta"]["actor_lr"],
        gamma=cfg["meta"]["gamma"],
        tau=cfg["meta"]["tau"],
        alpha=cfg["meta"]["alpha"],
        capacity=cfg["meta"]["replay_size"],
    )

    meta.load(meta_checkpoint_path)

    print("Meta-SAC loaded successfully")

    # ================================================================
    # Controller names
    # ================================================================
    names = [
        "fixed",
        "webster",
        "sotl",
        "sac",
        "HATSC-LSTM",
    ]

    # ================================================================
    # Evaluation storage
    # ================================================================
    rows = []

    evaluation_episodes = int(
        cfg["evaluation"]["episodes"]
    )

    # ================================================================
    # Evaluate each controller
    # ================================================================
    for name in names:

        print()
        print("-" * 70)
        print(f"Evaluating: {name}")
        print("-" * 70)

        env = SumoTrafficEnv(cfg, gui=False)

        episode_metrics = []

        # For HATSC-LSTM only
        selections = np.zeros(
            4,
            dtype=np.int64,
        )

        try:

            for ep in range(evaluation_episodes):

                state, _ = env.reset(
                    seed=10000 + ep
                )

                state = np.asarray(
                    state,
                    dtype=np.float32,
                )

                if state.shape != (dim,):
                    raise ValueError(
                        f"Expected environment state shape "
                        f"({dim},), got {state.shape}"
                    )

                history = [
                    state.copy()
                ]

                done = False

                total_wait = 0.0
                total_queue = 0.0
                final_throughput = 0.0
                total_reward = 0.0

                while not done:

                    # =================================================
                    # HATSC-LSTM
                    # =================================================
                    if name == "HATSC-LSTM":

                        # -------------------------------------------------
                        # 1. Build LSTM history
                        # -------------------------------------------------
                        hist = pad_history(
                            history,
                            H,
                            dim,
                        )

                        # -------------------------------------------------
                        # 2. Normalize using TRAINING statistics
                        # -------------------------------------------------
                        hist_norm = (
                            hist - x_mean
                        ) / x_std

                        hist_tensor = torch.from_numpy(
                            hist_norm[None]
                        ).float()

                        # -------------------------------------------------
                        # 3. Predict future traffic
                        # -------------------------------------------------
                        with torch.no_grad():

                            pred_norm = (
                                lstm(
                                    hist_tensor
                                )
                                .cpu()
                                .numpy()[0]
                            )

                        # -------------------------------------------------
                        # 4. Convert prediction back to original scale
                        # -------------------------------------------------
                        pred = (
                            pred_norm * y_std
                            + y_mean
                        )

                        # Prevent physically impossible negative
                        # traffic predictions.
                        pred = np.maximum(
                            pred,
                            0.0,
                        )

                        # -------------------------------------------------
                        # 5. Build Meta-SAC state
                        # -------------------------------------------------
                        traffic_scale = np.asarray(
                            [5.0] * 4 + [10.0] * 4 + [1.0] * 4,
                            dtype=np.float32,
                        )
                        current_scaled = state.copy()
                        current_scaled[:12] = (
                            current_scaled[:12] / traffic_scale
                        )
                        prediction_scaled = (
                            pred.reshape(F, 12) / traffic_scale
                        ).reshape(-1)

                        meta_state = np.concatenate(
                            [
                                current_scaled,
                                prediction_scaled,
                            ]
                        ).astype(np.float32)

                        if meta_state.shape != (
                            meta_state_dim,
                        ):
                            raise ValueError(
                                "Invalid Meta-SAC state shape: "
                                f"{meta_state.shape}; "
                                f"expected ({meta_state_dim},)"
                            )

                        # -------------------------------------------------
                        # 6. Meta-SAC selects controller
                        # -------------------------------------------------
                        idx = meta.act(
                            meta_state,
                            deterministic=True,
                        )

                        idx = int(idx)

                        if idx not in range(4):
                            raise ValueError(
                                f"Meta-SAC returned invalid "
                                f"controller ID: {idx}"
                            )

                        selections[idx] += 1

                        # -------------------------------------------------
                        # 7. Execute selected controller
                        # -------------------------------------------------
                        if idx == 3:

                            # SAC Expert expects the ORIGINAL
                            # 14-dimensional state.
                            action = sac_expert.act(
                                state
                            )

                        else:

                            # Rule-based controllers expect rule_view().
                            rule_obs = env.rule_view()

                            action = experts[idx].act(
                                rule_obs
                            )

                    # =================================================
                    # Classical / SAC baseline
                    # =================================================
                    else:

                        idx = names.index(name)

                        if idx == 3:

                            # SAC Expert receives 14-D neural state.
                            action = sac_expert.act(
                                state
                            )

                        else:

                            # Rule controllers receive rule_view().
                            rule_obs = env.rule_view()

                            action = experts[idx].act(
                                rule_obs
                            )

                    # =================================================
                    # Execute traffic-light action
                    # =================================================
                    state, reward, term, trunc, info = env.step(
                        action
                    )

                    state = np.asarray(
                        state,
                        dtype=np.float32,
                    )

                    history.append(
                        state.copy()
                    )

                    done = bool(
                        term or trunc
                    )

                    # =================================================
                    # Accumulate metrics
                    # =================================================
                    total_wait += float(
                        info["waiting"]
                    )

                    total_queue += float(
                        info["queue"]
                    )

                    final_throughput = float(
                        info["throughput"]
                    )

                    total_reward += float(
                        reward
                    )

                # -----------------------------------------------------
                # Store episode result
                # -----------------------------------------------------
                episode_metrics.append(
                    (
                        total_wait,
                        total_queue,
                        final_throughput,
                        total_reward,
                    )
                )

                print(
                    f"episode={ep + 1:02d}/{evaluation_episodes} "
                    f"waiting={total_wait:10.3f} "
                    f"queue={total_queue:10.3f} "
                    f"throughput={final_throughput:10.3f} "
                    f"reward={total_reward:10.3f}"
                )

        finally:

            env.close()

        # ================================================================
        # Mean performance
        # ================================================================
        metrics = np.asarray(
            episode_metrics,
            dtype=np.float64,
        )

        mean_waiting = float(
            np.mean(metrics[:, 0])
        )

        mean_queue = float(
            np.mean(metrics[:, 1])
        )

        mean_throughput = float(
            np.mean(metrics[:, 2])
        )

        mean_reward = float(
            np.mean(metrics[:, 3])
        )

        print()
        print(
            f"{name} mean:"
        )
        print(
            f"  waiting    = {mean_waiting:.3f}"
        )
        print(
            f"  queue      = {mean_queue:.3f}"
        )
        print(
            f"  throughput = {mean_throughput:.3f}"
        )
        print(
            f"  reward     = {mean_reward:.3f}"
        )

        if name == "HATSC-LSTM":

            print()
            print("HATSC-LSTM controller selections:")

            print(
                f"  Fixed-Time = {selections[0]}"
            )

            print(
                f"  Webster    = {selections[1]}"
            )

            print(
                f"  SOTL       = {selections[2]}"
            )

            print(
                f"  SAC Expert = {selections[3]}"
            )

        # ================================================================
        # CSV row
        # ================================================================
        rows.append(
            [
                name,
                mean_waiting,
                mean_queue,
                mean_throughput,
                mean_reward,
                int(selections[0]),
                int(selections[1]),
                int(selections[2]),
                int(selections[3]),
            ]
        )

    # ================================================================
    # Save evaluation results
    # ================================================================
    output_path = (
        PROJECT_ROOT
        / "results"
        / "evaluation.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        output_path,
        "w",
        newline="",
    ) as f:

        writer = csv.writer(f)

        writer.writerow(
            [
                "controller",
                "waiting",
                "queue",
                "throughput",
                "reward",
                "fixed_sel",
                "webster_sel",
                "sotl_sel",
                "sac_sel",
            ]
        )

        writer.writerows(rows)

    # ================================================================
    # Final summary
    # ================================================================
    print()
    print("=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)

    print()
    print(f"Results saved -> {output_path}")

    print()
    print(
        f"{'Controller':<15}"
        f"{'Waiting':>12}"
        f"{'Queue':>12}"
        f"{'Throughput':>15}"
        f"{'Reward':>12}"
    )

    print("-" * 66)

    for row in rows:

        print(
            f"{row[0]:<15}"
            f"{row[1]:>12.3f}"
            f"{row[2]:>12.3f}"
            f"{row[3]:>15.3f}"
            f"{row[4]:>12.3f}"
        )


# ---------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------
if __name__ == "__main__":
    main()