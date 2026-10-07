
from __future__ import annotations

import sys
from pathlib import Path
import subprocess

# =============================================================
# PROJECT PATH
# =============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# =============================================================
# IMPORTS
# =============================================================

import random

import numpy as np
import torch
import yaml

from env.sumo_env import SumoTrafficEnv
from models.lstm_predictor import TrafficLSTM
from models.meta_sac import DiscreteSAC
from controllers.controller_manager import ControllerManager


# =============================================================
# TRAINING SCENARIOS
# =============================================================

TRAINING_SCENARIOS = (
    "balanced",
    "ns_heavy",
    "ew_heavy",
    "asymmetric",
)


def generate_scenario(scenario_name):
    """Regenerate the SUMO route file for one training scenario."""

    generator = (
        PROJECT_ROOT
        / "scripts"
        / "generate_sumo_network.py"
    )

    subprocess.run(
        [
            sys.executable,
            str(generator),
            "--scenario",
            scenario_name,
        ],
        check=True,
    )


def build_scenario_schedule(episodes, seed):
    """Create a reproducible, balanced schedule of training scenarios."""

    rng = random.Random(seed)
    schedule = []

    full_blocks = episodes // len(TRAINING_SCENARIOS)
    remainder = episodes % len(TRAINING_SCENARIOS)

    for _ in range(full_blocks):
        block = list(TRAINING_SCENARIOS)
        rng.shuffle(block)
        schedule.extend(block)

    if remainder:
        block = list(TRAINING_SCENARIOS)
        rng.shuffle(block)
        schedule.extend(block[:remainder])

    return schedule


# =============================================================
# HISTORY
# =============================================================

def padded_history(
    history,
    H,
    dim,
):
    """
    Return the most recent H feature vectors.

    If fewer than H vectors are available, pad from
    the beginning using the first available vector.

    If no history exists, return zeros.
    """

    arr = np.asarray(
        history[-H:],
        dtype=np.float32,
    )

    # ---------------------------------------------------------
    # Pad history if necessary
    # ---------------------------------------------------------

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
# BUILD META-SAC STATE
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
    """
    Construct the Meta-SAC state.

    Current environment state:
        14 features

    LSTM prediction:
        6 future steps × 12 traffic features
        = 72 features

    Meta-SAC state:
        14 + 72 = 86 features

    The LSTM input is normalized using the same
    statistics used during LSTM training.

    The LSTM output is then converted back
    to the original traffic scale.
    """

    # ---------------------------------------------------------
    # Get most recent H observations
    # ---------------------------------------------------------

    hist = padded_history(
        history,
        H,
        dim,
    )

    # ---------------------------------------------------------
    # Normalize LSTM input
    # ---------------------------------------------------------

    hist_normalized = (
        hist - x_mean
    ) / (
        x_std + 1e-8
    )

    hist_normalized = hist_normalized.astype(
        np.float32
    )

    # ---------------------------------------------------------
    # LSTM prediction
    # ---------------------------------------------------------

    with torch.no_grad():

        prediction_normalized = lstm(
            torch.from_numpy(
                hist_normalized[None]
            )
        ).numpy()[0]

    # ---------------------------------------------------------
    # Denormalize LSTM prediction
    # ---------------------------------------------------------

    prediction = (
        prediction_normalized
        * (y_std + 1e-8)
        + y_mean
    )

    prediction = prediction.astype(
        np.float32
    )

    # ---------------------------------------------------------
    # Traffic quantities cannot be negative
    # ---------------------------------------------------------

    prediction = np.maximum(
        prediction,
        0.0,
    )

    # ---------------------------------------------------------
    # Build 86-D Meta-SAC state.
    #
    # The environment state uses three different numeric ranges:
    # queue_norm <= 5, waiting_norm <= 10, occupancy_norm <= 1.
    # The forecast contains the same twelve traffic quantities.
    # Scale the traffic features to approximately [0, 1] before
    # presenting them to Meta-SAC. Stage and elapsed are already
    # bounded in [0, 1].
    # ---------------------------------------------------------
    current_state = np.asarray(state, dtype=np.float32)
    traffic_scale = np.asarray(
        [5.0] * 4 + [10.0] * 4 + [1.0] * 4,
        dtype=np.float32,
    )

    current_scaled = current_state.copy()
    current_scaled[:12] = current_scaled[:12] / traffic_scale

    prediction_scaled = (
        prediction.reshape(F, 12) / traffic_scale
    ).reshape(-1)

    meta_state = np.concatenate(
        [
            current_scaled,
            prediction_scaled,
        ]
    ).astype(np.float32)

    # ---------------------------------------------------------
    # Safety checks
    # ---------------------------------------------------------

    if meta_state.shape != (86,):

        raise ValueError(
            "Invalid Meta-SAC state shape: "
            f"{meta_state.shape}. "
            "Expected (86,)."
        )

    if not np.all(
        np.isfinite(meta_state)
    ):

        raise ValueError(
            "Meta-SAC state contains "
            "NaN or Inf values."
        )

    return meta_state


# =============================================================
# INSPECT META-SAC (diagnostics only)
# =============================================================

def inspect_policy(
    meta,
    meta_state,
):
    """
    Return the actor's controller probabilities and the
    critic's Q-values (minimum of the twin critics) for one
    Meta-SAC state.

    Read-only: no sampling and no gradients, so calling it
    does not consume the torch RNG or change training.
    """

    state_tensor = torch.as_tensor(
        meta_state,
        dtype=torch.float32,
    ).unsqueeze(0)

    with torch.no_grad():

        probabilities = meta.actor(
            state_tensor
        )[0]

        q_values = torch.minimum(
            meta.q1(state_tensor)[0],
            meta.q2(state_tensor)[0],
        )

    return (
        probabilities.cpu().numpy(),
        q_values.cpu().numpy(),
    )


# =============================================================
# MAIN
# =============================================================

def main():

    # =========================================================
    # LOAD CONFIG
    # =========================================================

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

    # =========================================================
    # RANDOM SEED
    # =========================================================

    seed = int(
        cfg.get(
            "seed",
            42,
        )
    )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # =========================================================
    # DIMENSIONS
    # =========================================================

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
    # Validate expected dimensions
    # ---------------------------------------------------------

    if dim != 14:

        raise ValueError(
            f"Expected environment input dimension 14, "
            f"but config specifies {dim}."
        )

    if output_size != 12:

        raise ValueError(
            f"Expected LSTM output size 12, "
            f"but config specifies {output_size}."
        )

    if H != 12:

        raise ValueError(
            f"Expected history length 12, "
            f"but config specifies {H}."
        )

    if F != 6:

        raise ValueError(
            f"Expected forecast horizon 6, "
            f"but config specifies {F}."
        )

    # ---------------------------------------------------------
    # Meta-SAC dimension
    # ---------------------------------------------------------

    meta_state_dim = (
        dim
        + output_size * F
    )

    print()
    print("=" * 70)
    print("HATCS META-SAC TRAINING")
    print("=" * 70)

    print(
        f"Environment state dimension : {dim}"
    )

    print(
        f"LSTM forecast dimension     : "
        f"{output_size * F}"
    )

    print(
        f"Meta-SAC state dimension    : "
        f"{meta_state_dim}"
    )

    print(
        f"LSTM history length         : {H}"
    )

    print(
        f"LSTM forecast horizon       : {F}"
    )

    print("=" * 70)
    print()

    # =========================================================
    # LOAD LSTM
    # =========================================================

    print("Loading LSTM...")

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

    lstm_checkpoint = (
        PROJECT_ROOT
        / "checkpoints"
        / "traffic_lstm.pt"
    )

    # ---------------------------------------------------------
    # Check checkpoint exists
    # ---------------------------------------------------------

    if not lstm_checkpoint.exists():

        raise FileNotFoundError(
            "LSTM checkpoint not found:\n"
            f"{lstm_checkpoint}"
        )

    # ---------------------------------------------------------
    # Load complete checkpoint
    # ---------------------------------------------------------

    checkpoint = torch.load(
        lstm_checkpoint,
        map_location="cpu",
        weights_only=False,
    )

    # ---------------------------------------------------------
    # Validate checkpoint
    # ---------------------------------------------------------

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

    missing_keys = [
        key
        for key in required_keys
        if key not in checkpoint
    ]

    if missing_keys:

        raise KeyError(
            "LSTM checkpoint is missing required "
            f"fields: {missing_keys}"
        )

    # ---------------------------------------------------------
    # Validate checkpoint architecture
    # ---------------------------------------------------------

    checkpoint_input_size = int(
        checkpoint["input_size"]
    )

    checkpoint_output_size = int(
        checkpoint["output_size"]
    )

    checkpoint_history = int(
        checkpoint["history"]
    )

    checkpoint_horizon = int(
        checkpoint["horizon"]
    )

    if checkpoint_input_size != dim:

        raise ValueError(
            "LSTM checkpoint input size does not "
            "match configuration.\n"
            f"Checkpoint: {checkpoint_input_size}\n"
            f"Config:      {dim}"
        )

    if checkpoint_output_size != output_size:

        raise ValueError(
            "LSTM checkpoint output size does not "
            "match configuration.\n"
            f"Checkpoint: {checkpoint_output_size}\n"
            f"Config:      {output_size}"
        )

    if checkpoint_history != H:

        raise ValueError(
            "LSTM checkpoint history length does not "
            "match configuration.\n"
            f"Checkpoint: {checkpoint_history}\n"
            f"Config:      {H}"
        )

    if checkpoint_horizon != F:

        raise ValueError(
            "LSTM checkpoint forecast horizon does not "
            "match configuration.\n"
            f"Checkpoint: {checkpoint_horizon}\n"
            f"Config:      {F}"
        )

    # ---------------------------------------------------------
    # Load neural-network weights
    # ---------------------------------------------------------

    lstm.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # ---------------------------------------------------------
    # Load normalization statistics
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

    # ---------------------------------------------------------
    # Validate normalization shapes
    # ---------------------------------------------------------

    if x_mean.shape != (dim,):

        raise ValueError(
            f"x_mean has shape {x_mean.shape}; "
            f"expected ({dim},)."
        )

    if x_std.shape != (dim,):

        raise ValueError(
            f"x_std has shape {x_std.shape}; "
            f"expected ({dim},)."
        )

    if y_mean.shape != (output_size,):

        raise ValueError(
            f"y_mean has shape {y_mean.shape}; "
            f"expected ({output_size},)."
        )

    if y_std.shape != (output_size,):

        raise ValueError(
            f"y_std has shape {y_std.shape}; "
            f"expected ({output_size},)."
        )

    # ---------------------------------------------------------
    # Prevent division by zero
    # ---------------------------------------------------------

    x_std = np.maximum(
        x_std,
        1e-8,
    )

    y_std = np.maximum(
        y_std,
        1e-8,
    )

    lstm.eval()

    print(
        f"LSTM loaded -> {lstm_checkpoint}"
    )

    print(
        "LSTM normalization statistics loaded"
    )

    print(
        f"  x_mean shape: {x_mean.shape}"
    )

    print(
        f"  x_std shape : {x_std.shape}"
    )

    print(
        f"  y_mean shape: {y_mean.shape}"
    )

    print(
        f"  y_std shape : {y_std.shape}"
    )

    # =========================================================
    # CREATE META-SAC
    # =========================================================

    print()
    print("Creating Meta-SAC...")

    meta_cfg = cfg["meta"]

    meta = DiscreteSAC(
        meta_state_dim,
        4,
        actor_lr=float(
            meta_cfg["actor_lr"]
        ),
        critic_lr=float(
            meta_cfg["critic_lr"]
        ),
        gamma=float(
            meta_cfg["gamma"]
        ),
        tau=float(
            meta_cfg["tau"]
        ),
        alpha=float(
            meta_cfg["alpha"]
        ),
        capacity=int(
            meta_cfg["replay_size"]
        ),
        auto_alpha=bool(
            meta_cfg.get("auto_alpha", False)
        ),
        target_entropy_ratio=float(
            meta_cfg.get("target_entropy_ratio", 0.5)
        ),
        alpha_lr=(
            float(meta_cfg["alpha_lr"])
            if "alpha_lr" in meta_cfg
            else None
        ),
    )

    print(
        "Meta-SAC created"
    )

    print(
        f"  automatic alpha : {meta.auto_alpha} "
        f"(initial alpha={meta.alpha}, "
        f"target entropy={meta.target_entropy:.3f})"
    )

    # =========================================================
    # CONTROLLER MANAGER
    # =========================================================

    print()
    print("Creating Controller Manager...")

    manager = ControllerManager(
        cfg,
        sac_state_dim=dim,
    )

    print(
        "Controller Manager created"
    )

    # =========================================================
    # LOAD TRAINED SAC EXPERT
    # =========================================================

    sac_checkpoint = (
        PROJECT_ROOT
        / "checkpoints"
        / "sac_expert.pt"
    )

    if not sac_checkpoint.exists():

        raise FileNotFoundError(
            "SAC Expert checkpoint not found:\n"
            f"{sac_checkpoint}"
        )

    print()
    print("Loading SAC Expert...")

    manager.load_sac_expert(
        sac_checkpoint
    )

    print(
        "SAC Expert loaded successfully"
    )

    # =========================================================
    # =========================================================
    # TRAINING PARAMETERS
    # =========================================================

    episodes = int(meta_cfg["episodes"])
    decision_interval = int(meta_cfg["decision_interval"])
    batch_size = int(meta_cfg["batch_size"])

    # Gradient updates per Meta-SAC decision. Each decision costs 15
    # SUMO seconds but only one transition, so a single update per
    # decision leaves the critic badly under-trained.
    updates_per_decision = int(
        meta_cfg.get("updates_per_decision", 1)
    )

    # Meta-SAC warm-up.  The configuration can explicitly provide
    # warmup_steps; 600 is used as a safe default for this experiment.
    warmup_steps = int(
        meta_cfg.get("warmup_steps", 600)
    )

    # Counts Meta-SAC controller-selection decisions across episodes.
    global_meta_steps = 0

    # Counts gradient updates actually applied to Meta-SAC.
    meta_updates = 0

    # ---------------------------------------------------------
    # Warm-up reward diagnostics.
    #
    # These are collected across the entire warm-up period,
    # not reset at the start of each episode.
    #
    # Controller IDs:
    #   0 = Fixed-Time
    #   1 = Webster
    #   2 = SOTL
    #   3 = SAC Expert
    # ---------------------------------------------------------
    warmup_rewards = {
        0: [],
        1: [],
        2: [],
        3: [],
    }

    warmup_scenario_rewards = {
        scenario: {
            0: [],
            1: [],
            2: [],
            3: [],
        }
        for scenario in TRAINING_SCENARIOS
    }

    warmup_diagnostic_printed = False

    scenario_schedule = build_scenario_schedule(
        episodes,
        seed,
    )

    print()
    print("=" * 70)
    print("TRAINING CONFIGURATION")
    print("=" * 70)

    print(
        f"Episodes                  : {episodes}"
    )

    print(
        f"Meta decision interval    : "
        f"{decision_interval} seconds"
    )

    print(
        f"Meta batch size           : {batch_size}"
    )

    print(
        f"Meta warm-up steps        : {warmup_steps}"
    )

    print(
        f"Updates per decision      : {updates_per_decision}"
    )

    print(
        f"Training scenarios        : "
        f"{len(TRAINING_SCENARIOS)}"
    )

    print(
        "  " + ", ".join(TRAINING_SCENARIOS)
    )

    print(
        f"Meta actions              : 4"
    )

    print(
        "  0 = Fixed-Time"
    )

    print(
        "  1 = Webster"
    )

    print(
        "  2 = SOTL"
    )

    print(
        "  3 = SAC Expert"
    )

    print("=" * 70)
    print()

    # =========================================================
    # TRAINING
    # =========================================================

    for ep in range(
        1,
        episodes + 1,
    ):

        # -----------------------------------------------------
        # Select and generate this episode's traffic scenario
        # -----------------------------------------------------

        scenario_name = scenario_schedule[ep - 1]

        print()
        print(
            f"SCENARIO: {scenario_name}"
        )

        generate_scenario(
            scenario_name
        )

        # -----------------------------------------------------
        # Create a fresh SUMO environment for this scenario
        # -----------------------------------------------------

        env = SumoTrafficEnv(
            cfg
        )

        try:

            # -------------------------------------------------
            # Reset environment
            # -------------------------------------------------

            state, _ = env.reset(
                seed=seed + ep
            )

            # -------------------------------------------------
            # Validate initial state
            # -------------------------------------------------

            state = np.asarray(
                state,
                dtype=np.float32,
            )

            if state.shape != (dim,):

                raise ValueError(
                    "Environment returned invalid "
                    f"state shape: {state.shape}"
                )

            # -------------------------------------------------
            # History starts with current state
            # -------------------------------------------------

            history = [
                state.copy()
            ]

            done = False

            ep_return = 0.0

            decision_count = 0

            controller_counts = {
                0: 0,
                1: 0,
                2: 0,
                3: 0,
            }
            # Policy probabilities and Q-values seen at each
            # policy-selected decision (diagnostics only).
            episode_probs = []
            episode_q = []

            # =================================================
            # EPISODE LOOP
            # =================================================

            while not done:

                # =============================================
                # BUILD CURRENT META STATE
                # =============================================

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

                # =============================================
                # META-SAC SELECTS CONTROLLER
                # =============================================

                # -------------------------------------------------
                # Warm-up:
                #
                # During the first warmup_steps meta decisions,
                # sample all four controllers uniformly at random
                # and only collect experience (no learning).
                #
                # After warm-up, Meta-SAC controls the selection
                # and is updated after every decision.
                #
                # in_warmup is decided once, before the counter is
                # incremented, so selection and update always agree
                # on which phase this decision belongs to.
                # -------------------------------------------------

                in_warmup = (
                    global_meta_steps < warmup_steps
                )

                probs = None
                q_values = None

                if in_warmup:

                    controller_id = random.randrange(4)

                    selection_mode = "warmup"

                else:

                    # Record what the policy and critic believe
                    # BEFORE this decision's update, i.e. the
                    # distribution the controller is sampled from.
                    probs, q_values = inspect_policy(
                        meta,
                        meta_state,
                    )

                    episode_probs.append(probs)
                    episode_q.append(q_values)

                    controller_id = meta.act(
                        meta_state,
                        deterministic=False,
                    )

                    selection_mode = "policy"

                # The only place this counter is incremented:
                # exactly once per Meta-SAC decision.
                global_meta_steps += 1

                controller_id = int(
                    controller_id
                )

                if controller_id not in (
                    0,
                    1,
                    2,
                    3,
                ):

                    raise ValueError(
                        "Meta-SAC returned invalid "
                        f"controller ID: {controller_id}"
                    )

                controller_counts[
                    controller_id
                ] += 1

                decision_count += 1

                controller_name = (
                    manager.name(
                        controller_id
                    )
                )

                # =============================================
                # EXECUTE SELECTED CONTROLLER
                # =============================================

                interval_reward = 0.0

                interval_steps = 0

                # True only if SUMO itself ended the episode (no
                # vehicles left). Hitting the episode time limit is
                # a truncation, not a terminal state.
                terminal = False

                while (
                    interval_steps
                    < decision_interval
                    and not done
                ):

                    # -----------------------------------------
                    # Rule-controller observation
                    # -----------------------------------------

                    rule_obs = (
                        env.rule_view()
                    )

                    # -----------------------------------------
                    # Controller produces target stage
                    #
                    # SAC Expert receives the 14-D state.
                    # Classical controllers receive rule_obs.
                    # -----------------------------------------

                    target_stage = manager.act(
                        controller_id=controller_id,
                        rule_obs=rule_obs,
                        sac_state=state,
                    )

                    # -----------------------------------------
                    # Execute one SUMO step
                    # -----------------------------------------

                    (
                        next_state,
                        reward,
                        term,
                        trunc,
                        info,
                    ) = env.step(
                        target_stage
                    )

                    terminal = bool(term)

                    done = (
                        terminal
                        or bool(trunc)
                    )

                    reward = float(
                        reward
                    )

                    # -----------------------------------------
                    # Accumulate reward
                    # -----------------------------------------

                    interval_reward += reward

                    ep_return += reward

                    interval_steps += 1

                    # -----------------------------------------
                    # Update current state
                    # -----------------------------------------

                    state = np.asarray(
                        next_state,
                        dtype=np.float32,
                    )

                    # -----------------------------------------
                    # Update LSTM history
                    # -----------------------------------------

                    history.append(
                        state.copy()
                    )

                # =============================================
                # WARM-UP REWARD DIAGNOSTICS
                # =============================================
                #
                # Record the reward for this controller-selection
                # interval only while Meta-SAC is in its random
                # warm-up phase.
                #
                # `in_warmup` was captured before the global counter
                # was incremented, so exactly the first
                # `warmup_steps` decisions are recorded.
                # =============================================

                if in_warmup:
                    warmup_rewards[controller_id].append(
                        interval_reward
                    )

                    warmup_scenario_rewards[
                        scenario_name
                    ][controller_id].append(
                        interval_reward
                    )

                # =============================================
                # BUILD NEXT META STATE
                # =============================================

                next_meta_state = (
                    build_meta_state(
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
                )

                # =============================================
                # STORE META TRANSITION
                #
                # Store `terminal`, not `done`: when the episode
                # is cut off by the time limit, traffic is still
                # flowing, so the critic must keep bootstrapping
                # from next_meta_state instead of assuming zero
                # future reward.
                # =============================================

                meta.rb.add(
                    meta_state,
                    controller_id,
                    interval_reward,
                    next_meta_state,
                    terminal,
                )

                # =============================================
                # UPDATE META-SAC
                #
                # Skipped during warm-up: the random-controller
                # experience is only stored. Learning starts with
                # the first policy-selected decision.
                # =============================================

                loss = None

                if not in_warmup:

                    for _ in range(updates_per_decision):

                        loss = meta.update(
                            batch_size
                        )

                        if loss is not None:

                            meta_updates += 1

                # =============================================
                # LOG DECISION
                # =============================================

                loss_text = (
                    f"{loss:10.4f}"
                    if loss is not None
                    else f"{'-':>10}"
                )

                print(
                    f"  decision="
                    f"{decision_count:03d} "
                    f"controller="
                    f"{controller_name:<11} "
                    f"mode="
                    f"{selection_mode:<7} "
                    f"steps="
                    f"{interval_steps:02d} "
                    f"reward="
                    f"{interval_reward:8.3f} "
                    f"loss="
                    f"{loss_text}"
                )

                # ---------------------------------------------
                # Policy/Q diagnostics (after warm-up only:
                # during warm-up the networks are not trained).
                # Order: Fixed, Webster, SOTL, SAC Expert.
                # ---------------------------------------------

                if probs is not None:

                    print(
                        f"    diag scenario={scenario_name:<10} "
                        f"action={controller_id} "
                        f"policy=["
                        + " ".join(f"{p:.3f}" for p in probs)
                        + "] Q=["
                        + " ".join(f"{q:9.2f}" for q in q_values)
                        + "]"
                    )

                if (
                    global_meta_steps == warmup_steps
                    and not warmup_diagnostic_printed
                ):

                    warmup_diagnostic_printed = True

                    controller_names = {
                        0: "Fixed-Time",
                        1: "Webster",
                        2: "SOTL",
                        3: "SAC Expert",
                    }

                    print()
                    print("=" * 70)
                    print("WARM-UP REWARD DIAGNOSTIC")
                    print("=" * 70)
                    print(
                        "Rewards are the accumulated rewards for "
                        "each Meta-SAC decision interval."
                    )
                    print(
                        "Higher reward (less negative) is better."
                    )
                    print()

                    for cid in range(4):

                        rewards = warmup_rewards[cid]

                        if not rewards:
                            print(
                                f"{controller_names[cid]:<12} "
                                f"count=0"
                            )
                            continue

                        rewards_sorted = sorted(rewards)
                        n = len(rewards_sorted)

                        mean_reward = (
                            sum(rewards_sorted) / n
                        )

                        if n % 2 == 1:
                            median_reward = (
                                rewards_sorted[n // 2]
                            )
                        else:
                            median_reward = (
                                rewards_sorted[n // 2 - 1]
                                + rewards_sorted[n // 2]
                            ) / 2.0

                        print(
                            f"{controller_names[cid]:<12} "
                            f"count={n:4d} "
                            f"mean={mean_reward:10.3f} "
                            f"median={median_reward:10.3f}"
                        )

                    print()
                    print("WARM-UP REWARD BY SCENARIO")
                    print("-" * 70)

                    for scenario in TRAINING_SCENARIOS:

                        print(f"Scenario: {scenario}")

                        for cid in range(4):

                            rewards = (
                                warmup_scenario_rewards[
                                    scenario
                                ][cid]
                            )

                            if not rewards:
                                print(
                                    f"  "
                                    f"{controller_names[cid]:<12} "
                                    f"count=0"
                                )
                                continue

                            rewards_sorted = sorted(rewards)
                            n = len(rewards_sorted)

                            mean_reward = (
                                sum(rewards_sorted) / n
                            )

                            if n % 2 == 1:
                                median_reward = (
                                    rewards_sorted[n // 2]
                                )
                            else:
                                median_reward = (
                                    rewards_sorted[n // 2 - 1]
                                    + rewards_sorted[n // 2]
                                ) / 2.0

                            print(
                                f"  "
                                f"{controller_names[cid]:<12} "
                                f"count={n:4d} "
                                f"mean={mean_reward:10.3f} "
                                f"median={median_reward:10.3f}"
                            )

                        print()

                    print("=" * 70)
                    print(
                        f"Warm-up complete: {warmup_steps} "
                        f"random decisions stored "
                        f"(replay size={len(meta.rb)})."
                    )
                    print("Meta-SAC learning starts now.")
                    print("=" * 70)
                    print()
                    
            # =================================================
            # EPISODE SUMMARY
            # =================================================

            print()

            print(
                f"meta episode="
                f"{ep:03d} "
                f"scenario="
                f"{scenario_name:<10} "
                f"return="
                f"{ep_return:10.3f} "
                f"decisions="
                f"{decision_count:03d}"
            )

            print(
                "controller usage: "
                f"Fixed={controller_counts[0]} "
                f"Webster={controller_counts[1]} "
                f"SOTL={controller_counts[2]} "
                f"SAC={controller_counts[3]}"
            )

            if episode_probs:

                mean_probs = np.mean(episode_probs, axis=0)
                mean_q = np.mean(episode_q, axis=0)

                print(
                    "mean policy: "
                    f"Fixed={mean_probs[0]:.3f} "
                    f"Webster={mean_probs[1]:.3f} "
                    f"SOTL={mean_probs[2]:.3f} "
                    f"SAC={mean_probs[3]:.3f}"
                )

                print(
                    "mean Q     : "
                    f"Fixed={mean_q[0]:.2f} "
                    f"Webster={mean_q[1]:.2f} "
                    f"SOTL={mean_q[2]:.2f} "
                    f"SAC={mean_q[3]:.2f}"
                )

            print(
                f"replay size="
                f"{len(meta.rb)}"
            )

            print(
                f"global meta steps="
                f"{global_meta_steps}"
            )

            print(
                f"meta updates="
                f"{meta_updates}"
            )

            if meta.last_entropy is not None:

                print(
                    f"alpha={meta.alpha:.4f} "
                    f"policy entropy={meta.last_entropy:.3f} "
                    f"(target {meta.target_entropy:.3f})"
                )

            print(
                "-" * 70
            )

        finally:

            # -----------------------------------------------
            # Close this episode's SUMO instance before the
            # next scenario route file is generated.
            # -----------------------------------------------

            env.close()

    # =========================================================
    # SAVE META-SAC
    # =========================================================

    output = (
        PROJECT_ROOT
        / "checkpoints"
        / "meta_sac.pt"
    )

    output.parent.mkdir(
        exist_ok=True
    )

    meta.save(
        output
    )

    print()
    print("=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)

    print(
        f"Meta-SAC saved -> {output}"
    )

    print("=" * 70)


# =============================================================
# ENTRY POINT
# =============================================================

if __name__ == "__main__":

    main()
