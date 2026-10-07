from __future__ import annotations

import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from env.sumo_env import SumoTrafficEnv
from models.lstm_predictor import TrafficLSTM
from models.meta_sac import DiscreteSAC
from controllers.controller_manager import ControllerManager


# ============================================================
# CONTROLLER NAMES
# ============================================================

CONTROLLERS = {
    0: "Fixed-Time",
    1: "Webster",
    2: "SOTL",
    3: "SAC Expert",
}


# ============================================================
# PAD HISTORY
# ============================================================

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


# ============================================================
# BUILD META STATE
# ============================================================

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

    # --------------------------------------------------------
    # Normalize LSTM input
    # --------------------------------------------------------

    x = (
        hist - x_mean
    ) / x_std

    x = torch.as_tensor(
        x[None],
        dtype=torch.float32,
    )

    # --------------------------------------------------------
    # LSTM prediction
    # --------------------------------------------------------

    with torch.no_grad():

        prediction = lstm(x)

    prediction = (
        prediction
        .cpu()
        .numpy()[0]
    )

    # --------------------------------------------------------
    # Denormalize prediction
    # --------------------------------------------------------

    prediction = (
        prediction * y_std
        + y_mean
    )

    prediction = np.maximum(
        prediction,
        0.0,
    )

    # --------------------------------------------------------
    # Construct 86-D Meta state
    # --------------------------------------------------------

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
            f"Expected Meta state shape (86,), "
            f"got {meta_state.shape}"
        )

    if not np.all(
        np.isfinite(meta_state)
    ):

        raise ValueError(
            "Meta state contains NaN/Inf"
        )

    return meta_state


# ============================================================
# LOAD LSTM
# ============================================================

def load_lstm(cfg):

    checkpoint_path = (
        PROJECT_ROOT
        / "checkpoints"
        / "traffic_lstm.pt"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    model = TrafficLSTM(
        input_size=14,
        output_size=12,
        hidden_size=int(
            cfg["lstm"]["hidden_size"]
        ),
        num_layers=int(
            cfg["lstm"]["num_layers"]
        ),
        horizon=6,
        dropout=float(
            cfg["lstm"]["dropout"]
        ),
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

    x_std = np.maximum(
        x_std,
        1e-6,
    )

    y_std = np.maximum(
        y_std,
        1e-6,
    )

    return (
        model,
        x_mean,
        x_std,
        y_mean,
        y_std,
    )


# ============================================================
# LOAD META SAC
# ============================================================

def load_meta(cfg):

    checkpoint_path = (
        PROJECT_ROOT
        / "checkpoints"
        / "meta_sac.pt"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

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

    return meta


# ============================================================
# MAIN
# ============================================================

def main():

    config_path = (
        PROJECT_ROOT
        / "configs"
        / "config.yaml"
    )

    with open(
        config_path,
        "r",
    ) as f:

        cfg = yaml.safe_load(f)

    print()
    print("=" * 70)
    print("META-SAC TRAINING-DATA DIAGNOSTIC")
    print("=" * 70)

    # --------------------------------------------------------
    # Load models
    # --------------------------------------------------------

    print()
    print("Loading LSTM...")

    (
        lstm,
        x_mean,
        x_std,
        y_mean,
        y_std,
    ) = load_lstm(cfg)

    print("LSTM loaded.")

    print()
    print("Loading Meta-SAC...")

    meta = load_meta(cfg)

    print("Meta-SAC loaded.")

    # --------------------------------------------------------
    # Controller manager
    # --------------------------------------------------------

    manager = ControllerManager(
        cfg,
        sac_state_dim=14,
    )

    sac_checkpoint = (
        PROJECT_ROOT
        / "checkpoints"
        / "sac_expert.pt"
    )

    manager.load_sac_expert(
        sac_checkpoint
    )

    # --------------------------------------------------------
    # Environment
    # --------------------------------------------------------

    env = SumoTrafficEnv(
        cfg
    )

    episodes = 10

    decision_interval = int(
        cfg["meta"]["decision_interval"]
    )

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    counts = defaultdict(int)

    reward_sum = defaultdict(float)

    reward_values = defaultdict(list)

    total_decisions = 0

    total_reward = 0.0

    # --------------------------------------------------------
    # Run diagnostic
    # --------------------------------------------------------

    try:

        for ep in range(
            1,
            episodes + 1,
        ):

            state, _ = env.reset(
                seed=1000 + ep
            )

            state = np.asarray(
                state,
                dtype=np.float32,
            )

            history = [
                state.copy()
            ]

            done = False

            ep_return = 0.0

            while not done:

                # --------------------------------------------
                # Build Meta state
                # --------------------------------------------

                meta_state = build_meta_state(
                    state=state,
                    history=history,
                    lstm=lstm,
                    H=12,
                    F=6,
                    dim=14,
                    x_mean=x_mean,
                    x_std=x_std,
                    y_mean=y_mean,
                    y_std=y_std,
                )

                # --------------------------------------------
                # Actor probabilities
                # --------------------------------------------

                with torch.no_grad():

                    probs = (
                        meta.probs(
                            meta_state
                        )
                        .cpu()
                        .numpy()
                    )

                # --------------------------------------------
                # Select controller
                # --------------------------------------------

                controller_id = meta.act(
                    meta_state,
                    deterministic=False,
                )

                controller_id = int(
                    controller_id
                )

                counts[
                    controller_id
                ] += 1

                total_decisions += 1

                # --------------------------------------------
                # Execute controller
                # --------------------------------------------

                interval_reward = 0.0

                interval_steps = 0

                while (
                    interval_steps
                    < decision_interval
                    and not done
                ):

                    rule_obs = (
                        env.rule_view()
                    )

                    target_stage = (
                        manager.act(
                            controller_id=controller_id,
                            rule_obs=rule_obs,
                            sac_state=state,
                        )
                    )

                    (
                        next_state,
                        reward,
                        term,
                        trunc,
                        info,
                    ) = env.step(
                        target_stage
                    )

                    reward = float(
                        reward
                    )

                    interval_reward += reward

                    ep_return += reward

                    state = np.asarray(
                        next_state,
                        dtype=np.float32,
                    )

                    history.append(
                        state.copy()
                    )

                    done = (
                        bool(term)
                        or bool(trunc)
                    )

                    interval_steps += 1

                # --------------------------------------------
                # Store statistics
                # --------------------------------------------

                reward_sum[
                    controller_id
                ] += interval_reward

                reward_values[
                    controller_id
                ].append(
                    interval_reward
                )

                total_reward += (
                    interval_reward
                )

                print(
                    f"EP {ep:02d} | "
                    f"controller="
                    f"{CONTROLLERS[controller_id]:<11} | "
                    f"reward="
                    f"{interval_reward:9.2f} | "
                    f"probs="
                    f"[{probs[0]:.2f}, "
                    f"{probs[1]:.2f}, "
                    f"{probs[2]:.2f}, "
                    f"{probs[3]:.2f}]"
                )

            print(
                f"Episode {ep:02d} complete | "
                f"return={ep_return:.2f}"
            )

    finally:

        env.close()

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print()
    print("=" * 70)
    print("ACTION / REWARD SUMMARY")
    print("=" * 70)

    print()

    print(
        f"{'Controller':<15}"
        f"{'Selections':>12}"
        f"{'Percentage':>12}"
        f"{'Mean Reward':>15}"
        f"{'Total Reward':>15}"
    )

    print("-" * 70)

    for controller_id in range(4):

        n = counts[controller_id]

        if n > 0:

            mean_reward = (
                reward_sum[controller_id]
                / n
            )

        else:

            mean_reward = 0.0

        percentage = (
            100.0 * n / total_decisions
            if total_decisions > 0
            else 0.0
        )

        print(
            f"{CONTROLLERS[controller_id]:<15}"
            f"{n:>12}"
            f"{percentage:>11.1f}%"
            f"{mean_reward:>15.2f}"
            f"{reward_sum[controller_id]:>15.2f}"
        )

    print("-" * 70)

    print()
    print(
        f"Total decisions : "
        f"{total_decisions}"
    )

    print(
        f"Total reward    : "
        f"{total_reward:.2f}"
    )

    print()
    print("=" * 70)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
    