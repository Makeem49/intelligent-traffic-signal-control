from __future__ import annotations

import os
import sys
from collections import defaultdict

import numpy as np
import torch
import yaml


# =========================================================
# PROJECT ROOT
# =========================================================

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


# =========================================================
# PROJECT IMPORTS
# =========================================================

from env.sumo_env import SumoTrafficEnv
from models.lstm_predictor import TrafficLSTM
from models.meta_sac import DiscreteSAC
from controllers.controller_manager import ControllerManager

from scripts2.train_meta import build_meta_state


# =========================================================
# CONFIGURATION
# =========================================================

# =========================================================
# FIND CONFIG FILE
# =========================================================

CONFIG_CANDIDATES = [
    os.path.join(ROOT, "config.yaml"),
    os.path.join(ROOT, "configs", "config.yaml"),
    os.path.join(ROOT, "config", "config.yaml"),
]

CONFIG_PATH = None

for candidate in CONFIG_CANDIDATES:
    if os.path.isfile(candidate):
        CONFIG_PATH = candidate
        break

if CONFIG_PATH is None:
    raise FileNotFoundError(
        "Could not find config.yaml.\n"
        "Checked:\n"
        + "\n".join(
            f"  - {path}"
            for path in CONFIG_CANDIDATES
        )
        + "\n\nRun:\n"
        "  find . -name 'config.yaml' -type f"
    )

print(
    f"Using config: {CONFIG_PATH}"
)

LSTM_CHECKPOINT = os.path.join(
    ROOT,
    "checkpoints",
    "traffic_lstm.pt",
)

SAC_EXPERT_CHECKPOINT = os.path.join(
    ROOT,
    "checkpoints",
    "sac_expert.pt",
)


# ---------------------------------------------------------
# IMPORTANT:
# This is a diagnostic run only.
# It creates a NEW Meta-SAC in memory.
# It does NOT load or overwrite meta_sac.pt.
# ---------------------------------------------------------

DIAGNOSTIC_EPISODES = 20

DECISION_INTERVAL = 15

BATCH_SIZE = 128

SEED = 42


# =========================================================
# ACTION NAMES
# =========================================================

ACTION_NAMES = {
    0: "Fixed-Time",
    1: "Webster",
    2: "SOTL",
    3: "SAC Expert",
}


N_ACTIONS = 4

META_STATE_DIM = 86


# =========================================================
# LOAD CONFIG
# =========================================================

with open(CONFIG_PATH, "r") as f:
    cfg = yaml.safe_load(f)


cfg["meta"]["decision_interval"] = DECISION_INTERVAL


# =========================================================
# HEADER
# =========================================================

print()
print("=" * 70)
print("META-SAC TRAINING-DYNAMICS DIAGNOSTIC")
print("=" * 70)

print()
print(f"Episodes        : {DIAGNOSTIC_EPISODES}")
print(f"Decision interval: {DECISION_INTERVAL}s")
print(f"Batch size      : {BATCH_SIZE}")
print(f"Meta state dim  : {META_STATE_DIM}")
print(f"Actions         : {N_ACTIONS}")
print()
print("IMPORTANT:")
print("This is a fresh diagnostic Meta-SAC.")
print("Existing meta_sac.pt is NOT loaded.")
print("Existing checkpoints will NOT be overwritten.")
print()


# =========================================================
# LOAD LSTM CHECKPOINT
# =========================================================

print("=" * 70)
print("LOADING LSTM")
print("=" * 70)

checkpoint = torch.load(
    LSTM_CHECKPOINT,
    map_location="cpu",
    weights_only=False,
)


# ---------------------------------------------------------
# Normalisation statistics
# ---------------------------------------------------------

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


# Protect against division by zero

x_std = np.maximum(
    x_std,
    1e-6,
)

y_std = np.maximum(
    y_std,
    1e-6,
)


# ---------------------------------------------------------
# Create LSTM
# ---------------------------------------------------------

lstm = TrafficLSTM(
    input_size=cfg["features"]["input_size"],
    hidden_size=cfg["lstm"]["hidden_size"],
    num_layers=cfg["lstm"]["num_layers"],
    output_size=cfg["features"]["output_size"],
    dropout=cfg["lstm"]["dropout"],
)


# ---------------------------------------------------------
# Load trained LSTM weights
# ---------------------------------------------------------

lstm.load_state_dict(
    checkpoint["model_state_dict"]
)

lstm.eval()


print("LSTM loaded successfully.")


# =========================================================
# CREATE FRESH META-SAC
# =========================================================

print()
print("=" * 70)
print("CREATING FRESH META-SAC")
print("=" * 70)

meta = DiscreteSAC(
    state_dim=META_STATE_DIM,
    n_actions=N_ACTIONS,
    lr=cfg["meta"]["actor_lr"],
    gamma=cfg["meta"]["gamma"],
    tau=cfg["meta"]["tau"],
    alpha=cfg["meta"]["alpha"],
    capacity=cfg["meta"]["replay_size"],
)


print("Fresh Meta-SAC created.")
print("Actor, critics and replay buffer start from scratch.")


# =========================================================
# CREATE ENVIRONMENT
# =========================================================

print()
print("=" * 70)
print("CREATING ENVIRONMENT")
print("=" * 70)

env = SumoTrafficEnv(
    cfg,
    gui=False,
)


# =========================================================
# CONTROLLER MANAGER
# =========================================================

manager = ControllerManager(cfg)

manager.load_sac_expert(
    SAC_EXPERT_CHECKPOINT
)

print("Controller manager loaded.")
print("SAC Expert loaded.")


# =========================================================
# GLOBAL STATISTICS
# =========================================================

# Number of times each action is selected

global_counts = np.zeros(
    N_ACTIONS,
    dtype=int,
)


# ---------------------------------------------------------
# Rewards collected for each controller
# ---------------------------------------------------------

reward_by_action = defaultdict(list)


# ---------------------------------------------------------
# Initial actor probabilities for every episode
# ---------------------------------------------------------

episode_initial_probs = []


# ---------------------------------------------------------
# Q-value history
#
# q_history[action] contains Q-values observed
# throughout the diagnostic training run.
# ---------------------------------------------------------

q_history = defaultdict(list)


# ---------------------------------------------------------
# Episode-level records
# ---------------------------------------------------------

episode_records = []


# =========================================================
# TRAINING LOOP
# =========================================================

try:

    for ep in range(DIAGNOSTIC_EPISODES):

        print()
        print("-" * 70)
        print(
            f"STARTING EPISODE {ep + 1:02d}"
        )
        print("-" * 70)


        # =================================================
        # RESET ENVIRONMENT
        # =================================================

        seed = SEED + ep

        state, info = env.reset(
            seed=seed
        )

        history = [
            state.copy()
        ]


        # =================================================
        # EPISODE STATISTICS
        # =================================================

        episode_counts = np.zeros(
            N_ACTIONS,
            dtype=int,
        )

        episode_rewards = defaultdict(
            float
        )


        done = False

        decision_number = 0


        # =================================================
        # BUILD INITIAL META STATE
        # =================================================

        meta_state = build_meta_state(
            env_state=state,
            history=history,
            lstm=lstm,
            x_mean=x_mean,
            x_std=x_std,
            y_mean=y_mean,
            y_std=y_std,
            cfg=cfg,
        )


        # -------------------------------------------------
        # Verify state dimension
        # -------------------------------------------------

        if meta_state.shape != (
            META_STATE_DIM,
        ):

            raise ValueError(
                f"Unexpected meta state shape: "
                f"{meta_state.shape}. "
                f"Expected ({META_STATE_DIM},)."
            )


        # =================================================
        # INITIAL ACTOR PROBABILITIES
        # =================================================

        with torch.no_grad():

            initial_probs = (
                meta.probs(
                    meta_state
                )
                .cpu()
                .numpy()
            )


        episode_initial_probs.append(
            initial_probs.copy()
        )


        # =================================================
        # INITIAL Q-VALUES
        #
        # IMPORTANT:
        # These are calculated BEFORE any decisions or
        # training updates occur in this episode.
        # =================================================

        with torch.no_grad():

            state_tensor = torch.as_tensor(
                meta_state,
                dtype=torch.float32,
            ).unsqueeze(0)


            q1_initial = (
                meta.q1(
                    state_tensor
                )
                .cpu()
                .numpy()[0]
            )


            q2_initial = (
                meta.q2(
                    state_tensor
                )
                .cpu()
                .numpy()[0]
            )


            q_initial = np.minimum(
                q1_initial,
                q2_initial,
            )


        print()
        print("Initial actor probabilities:")

        for action in range(N_ACTIONS):

            print(
                f"  {ACTION_NAMES[action]:12s}: "
                f"{initial_probs[action]:.4f}"
            )


        print()
        print("Initial Q-values:")

        for action in range(N_ACTIONS):

            print(
                f"  {ACTION_NAMES[action]:12s}: "
                f"Q1={q1_initial[action]:9.3f} | "
                f"Q2={q2_initial[action]:9.3f} | "
                f"Min={q_initial[action]:9.3f}"
            )


        # =================================================
        # DECISION LOOP
        # =================================================

        while not done:

            decision_number += 1


            # =============================================
            # SELECT CONTROLLER
            # =============================================

            action = meta.act(
                meta_state,
                deterministic=False,
            )


            episode_counts[action] += 1

            global_counts[action] += 1


            # =============================================
            # EXECUTE CONTROLLER
            # =============================================

            interval_reward = 0.0

            interval_steps = 0


            for _ in range(
                DECISION_INTERVAL
            ):

                if done:
                    break


                # -----------------------------------------
                # Ask selected controller for traffic
                # signal action
                # -----------------------------------------

                control_action = (
                    manager.get_action(
                        controller_id=action,
                        env=env,
                    )
                )


                # -----------------------------------------
                # Step SUMO
                # -----------------------------------------

                (
                    next_state,
                    reward,
                    terminated,
                    truncated,
                    step_info,
                ) = env.step(
                    control_action
                )


                interval_reward += float(
                    reward
                )

                interval_steps += 1


                # -----------------------------------------
                # Update history
                # -----------------------------------------

                history.append(
                    next_state.copy()
                )


                state = next_state


                done = (
                    terminated
                    or truncated
                )


            # =============================================
            # BUILD NEXT META STATE
            # =============================================

            next_meta_state = build_meta_state(
                env_state=state,
                history=history,
                lstm=lstm,
                x_mean=x_mean,
                x_std=x_std,
                y_mean=y_mean,
                y_std=y_std,
                cfg=cfg,
            )


            # =============================================
            # STORE TRANSITION
            # =============================================

            meta.rb.push(
                meta_state,
                action,
                interval_reward,
                next_meta_state,
                float(done),
            )


            # =============================================
            # UPDATE META-SAC
            # =============================================

            loss = meta.update(
                BATCH_SIZE
            )


            # =============================================
            # RECORD REWARD
            # =============================================

            reward_by_action[action].append(
                interval_reward
            )

            episode_rewards[action] += (
                interval_reward
            )


            # =============================================
            # Q-VALUE DIAGNOSTICS
            #
            # IMPORTANT:
            # These values are measured AFTER the
            # Meta-SAC update.
            # =============================================

            with torch.no_grad():

                state_tensor = torch.as_tensor(
                    next_meta_state,
                    dtype=torch.float32,
                ).unsqueeze(0)


                q1_values = (
                    meta.q1(
                        state_tensor
                    )
                    .cpu()
                    .numpy()[0]
                )


                q2_values = (
                    meta.q2(
                        state_tensor
                    )
                    .cpu()
                    .numpy()[0]
                )


                q_values = np.minimum(
                    q1_values,
                    q2_values,
                )


            # ---------------------------------------------
            # Save Q-values
            # ---------------------------------------------

            for action_id in range(
                N_ACTIONS
            ):

                q_history[action_id].append(
                    float(
                        q_values[action_id]
                    )
                )


            # =============================================
            # MOVE TO NEXT STATE
            # =============================================

            meta_state = next_meta_state


            # =============================================
            # DECISION LOG
            # =============================================

            print(
                f"  Decision {decision_number:02d} | "
                f"{ACTION_NAMES[action]:12s} | "
                f"Reward={interval_reward:9.3f} | "
                f"Replay={len(meta.rb):4d}"
            )


        # =================================================
        # EPISODE SUMMARY
        # =================================================

        print()
        print("=" * 70)
        print(
            f"EPISODE {ep + 1:02d} SUMMARY"
        )
        print("=" * 70)


        # -------------------------------------------------
        # Selections
        # -------------------------------------------------

        print()
        print("Selections:")

        for action in range(
            N_ACTIONS
        ):

            print(
                f"  {ACTION_NAMES[action]:12s}: "
                f"{episode_counts[action]:3d}"
            )


        # -------------------------------------------------
        # Reward
        # -------------------------------------------------

        print()
        print(
            "Mean reward by selected controller:"
        )

        for action in range(
            N_ACTIONS
        ):

            if episode_counts[action] > 0:

                mean_reward = (
                    episode_rewards[action]
                    / episode_counts[action]
                )

                print(
                    f"  {ACTION_NAMES[action]:12s}: "
                    f"{mean_reward:9.3f}"
                )

            else:

                print(
                    f"  {ACTION_NAMES[action]:12s}: "
                    f"NO EXPERIENCE"
                )


        # -------------------------------------------------
        # Replay
        # -------------------------------------------------

        print()
        print(
            f"Replay size: {len(meta.rb)}"
        )


        # -------------------------------------------------
        # Save episode record
        # -------------------------------------------------

        episode_records.append(
            {
                "episode": ep + 1,
                "counts": episode_counts.copy(),
                "initial_probs": initial_probs.copy(),
            }
        )


# =========================================================
# CLEANUP
# =========================================================

finally:

    env.close()


# =========================================================
# FINAL ANALYSIS
# =========================================================

print()
print()
print("=" * 70)
print("FINAL TRAINING-DYNAMICS ANALYSIS")
print("=" * 70)


# =========================================================
# TOTAL ACTION SELECTIONS
# =========================================================

print()
print("Total selections:")

total = global_counts.sum()


for action in range(
    N_ACTIONS
):

    if total > 0:

        percentage = (
            100.0
            * global_counts[action]
            / total
        )

    else:

        percentage = 0.0


    print(
        f"{ACTION_NAMES[action]:12s}: "
        f"{global_counts[action]:4d} "
        f"({percentage:5.1f}%)"
    )


# =========================================================
# MEAN OBSERVED REWARD
# =========================================================

print()
print("Mean observed reward by controller:")


for action in range(
    N_ACTIONS
):

    rewards = reward_by_action[action]


    if rewards:

        print(
            f"{ACTION_NAMES[action]:12s}: "
            f"{np.mean(rewards):9.3f} "
            f"(n={len(rewards)})"
        )

    else:

        print(
            f"{ACTION_NAMES[action]:12s}: "
            f"NO EXPERIENCE"
        )


# =========================================================
# INITIAL POLICY EVOLUTION
# =========================================================

print()
print("Initial policy evolution:")


policy_checkpoints = [
    0,
    4,
    9,
    14,
    19,
]


for idx in policy_checkpoints:

    if idx >= len(
        episode_initial_probs
    ):
        continue


    probs = episode_initial_probs[idx]


    print(
        f"Episode {idx + 1:02d}: "
        f"Fixed={probs[0]:.3f} | "
        f"Webster={probs[1]:.3f} | "
        f"SOTL={probs[2]:.3f} | "
        f"SAC={probs[3]:.3f}"
    )


# =========================================================
# MEAN LEARNED Q-VALUES
# =========================================================

print()
print("Mean learned Q-value:")


for action in range(
    N_ACTIONS
):

    values = q_history[action]


    if values:

        print(
            f"{ACTION_NAMES[action]:12s}: "
            f"{np.mean(values):9.3f} "
            f"(n={len(values)})"
        )

    else:

        print(
            f"{ACTION_NAMES[action]:12s}: "
            f"NO Q-VALUE DATA"
        )


# =========================================================
# Q-VALUE EVOLUTION
# =========================================================

print()
print("Q-value evolution:")


if len(q_history[0]) > 0:

    total_q_points = len(
        q_history[0]
    )

    q_checkpoints = [
        0,
        total_q_points // 4,
        total_q_points // 2,
        (3 * total_q_points) // 4,
        total_q_points - 1,
    ]


    # Remove duplicates while preserving order

    q_checkpoints = list(
        dict.fromkeys(
            q_checkpoints
        )
    )


    for idx in q_checkpoints:

        print(
            f"Update {idx + 1:04d}: "
            f"Fixed={q_history[0][idx]:9.3f} | "
            f"Webster={q_history[1][idx]:9.3f} | "
            f"SOTL={q_history[2][idx]:9.3f} | "
            f"SAC={q_history[3][idx]:9.3f}"
        )


# =========================================================
# REPLAY ACTION DISTRIBUTION
# =========================================================

print()
print("Replay/action distribution:")

replay_total = global_counts.sum()


for action in range(
    N_ACTIONS
):

    if replay_total > 0:

        percentage = (
            100.0
            * global_counts[action]
            / replay_total
        )

    else:

        percentage = 0.0


    print(
        f"  {ACTION_NAMES[action]:12s}: "
        f"{global_counts[action]:4d} "
        f"({percentage:5.1f}%)"
    )


# =========================================================
# DIAGNOSTIC INTERPRETATION
# =========================================================

print()
print("=" * 70)
print("DIAGNOSTIC INTERPRETATION")
print("=" * 70)

print()
print(
    "Use the following evidence to determine where "
    "Meta-SAC collapses:"
)

print()
print(
    "1. If SAC becomes dominant very early:"
)
print(
    "   -> possible exploration / early Q-value bias"
)

print()
print(
    "2. If Webster has better observed reward but "
    "SAC develops much higher Q-values:"
)
print(
    "   -> possible critic/value-estimation problem"
)

print()
print(
    "3. If Q-values remain similar but SAC probability "
    "becomes very high:"
)
print(
    "   -> possible actor-update / entropy problem"
)

print()
print(
    "4. If all controllers are explored during this "
    "diagnostic but the final policy still collapses:"
)
print(
    "   -> inspect reward scale, target calculation, "
    "and training distribution"
)

print()
print("=" * 70)
print("DIAGNOSTIC COMPLETE")
print("=" * 70)
print()