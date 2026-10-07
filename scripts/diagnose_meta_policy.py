from __future__ import annotations

import csv
import inspect
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml


# =============================================================
# PROJECT PATH
# =============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# =============================================================
# PROJECT IMPORTS
# =============================================================

from env.sumo_env import SumoTrafficEnv
from models.lstm_predictor import TrafficLSTM
from models.meta_sac import DiscreteSAC


# =============================================================
# CONFIGURATION
# =============================================================

CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

LSTM_CHECKPOINT = (
    PROJECT_ROOT / "checkpoints" / "traffic_lstm.pt"
)

META_CHECKPOINT = (
    PROJECT_ROOT / "checkpoints" / "meta_sac.pt"
)

OUTPUT_DIR = PROJECT_ROOT / "results"

OUTPUT_CSV = (
    OUTPUT_DIR / "meta_policy_diagnostic.csv"
)


SCENARIOS = (
    "balanced",
    "ns_heavy",
    "ew_heavy",
    "asymmetric",
)

EPISODES_PER_SCENARIO = 3

H = 12
F = 6

CURRENT_STATE_DIM = 14
FORECAST_FEATURES = 12

STATE_DIM = (
    CURRENT_STATE_DIM
    + F * FORECAST_FEATURES
)

N_ACTIONS = 4

CONTROLLER_NAMES = (
    "Fixed-Time",
    "Webster",
    "SOTL",
    "SAC Expert",
)


# =============================================================
# SCENARIO GENERATION
# =============================================================

def generate_scenario(scenario_name: str) -> None:
    """
    Generate the SUMO scenario using the same generator
    used by train_meta.py.
    """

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


# =============================================================
# HISTORY PADDING
# =============================================================

def pad_history(
    history,
    H: int,
    dim: int,
) -> np.ndarray:

    arr = np.asarray(
        history[-H:],
        dtype=np.float32,
    )

    if len(arr) == 0:
        raise ValueError(
            "History is empty."
        )

    if len(arr) < H:
        arr = np.pad(
            arr,
            (
                (H - len(arr), 0),
                (0, 0),
            ),
            mode="edge",
        )

    return arr


# =============================================================
# LOAD CONFIG
# =============================================================

def load_config():

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Config file not found:\n{CONFIG_PATH}"
        )

    with open(
        CONFIG_PATH,
        "r",
    ) as f:
        return yaml.safe_load(f)


# =============================================================
# LOAD CHECKPOINT
# =============================================================

def load_checkpoint(path: Path):

    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found:\n{path}"
        )

    # Required for the existing checkpoints because they
    # contain NumPy objects and were saved before PyTorch 2.6.
    return torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )


# =============================================================
# FIND MODEL STATE DICT
# =============================================================

def get_state_dict(checkpoint):

    if not isinstance(checkpoint, dict):
        return checkpoint

    possible_keys = (
        "model_state_dict",
        "state_dict",
        "model",
    )

    for key in possible_keys:
        if key in checkpoint:
            value = checkpoint[key]

            if isinstance(value, dict):
                return value

    # Some checkpoints are themselves state dictionaries.
    return checkpoint


# =============================================================
# INFER LSTM DIMENSIONS
# =============================================================

def infer_lstm_dimensions(state_dict):

    input_size = None
    hidden_size = None
    output_size = None

    # ---------------------------------------------------------
    # Find LSTM input/hidden dimensions.
    #
    # Typical PyTorch LSTM:
    #
    # weight_ih_l0:
    #     shape = (4 * hidden_size, input_size)
    # ---------------------------------------------------------

    for key, value in state_dict.items():

        if (
            "weight_ih_l0" in key
            and hasattr(value, "shape")
            and len(value.shape) == 2
        ):

            hidden_size = value.shape[0] // 4
            input_size = value.shape[1]

            break

    # ---------------------------------------------------------
    # Find final Linear layer.
    #
    # The output should be:
    #
    #     F * 12 = 6 * 12 = 72
    # ---------------------------------------------------------

    linear_candidates = []

    for key, value in state_dict.items():

        if (
            key.endswith("weight")
            and hasattr(value, "shape")
            and len(value.shape) == 2
        ):

            linear_candidates.append(
                (key, value.shape)
            )

    # TrafficLSTM's output_size is the number of features
    # per forecast step. The final Linear layer emits
    # horizon * output_size values (6 * 12 = 72), so the
    # per-step size is the layer width divided by F.

    # Prefer a layer whose output is 72.
    for key, shape in linear_candidates:

        if shape[0] == F * FORECAST_FEATURES:
            output_size = shape[0] // F
            break

    # If no exact 72-output layer was found,
    # use the final linear-looking layer.
    if output_size is None:

        for key, shape in reversed(
            linear_candidates
        ):

            if (
                shape[0] >= FORECAST_FEATURES
                and shape[0] % F == 0
            ):
                output_size = shape[0] // F
                break

    if input_size is None:
        input_size = CURRENT_STATE_DIM

    if hidden_size is None:
        hidden_size = 64

    if output_size is None:
        output_size = FORECAST_FEATURES

    return (
        input_size,
        hidden_size,
        output_size,
    )


# =============================================================
# BUILD LSTM
# =============================================================

def build_lstm(checkpoint):

    state_dict = get_state_dict(
        checkpoint
    )

    (
        input_size,
        hidden_size,
        output_size,
    ) = infer_lstm_dimensions(
        state_dict
    )

    # ---------------------------------------------------------
    # Prefer the dimensions saved by train_lstm.py when the
    # checkpoint records them.
    # ---------------------------------------------------------

    saved_input_size = get_checkpoint_value(
        checkpoint,
        ("input_size",),
    )

    saved_output_size = get_checkpoint_value(
        checkpoint,
        ("output_size",),
    )

    saved_horizon = get_checkpoint_value(
        checkpoint,
        ("horizon",),
    )

    if saved_input_size is not None:
        input_size = int(saved_input_size)

    if saved_output_size is not None:
        output_size = int(saved_output_size)

    horizon = (
        int(saved_horizon)
        if saved_horizon is not None
        else F
    )

    # ---------------------------------------------------------
    # Inspect the actual constructor.
    #
    # We do not assume that the constructor uses
    # input_dim/hidden_dim/output_dim.
    # ---------------------------------------------------------

    signature = inspect.signature(
        TrafficLSTM.__init__
    )

    parameters = signature.parameters

    kwargs = {}

    # ---------------------------------------------------------
    # Input dimension aliases
    # ---------------------------------------------------------

    input_names = (
        "input_size",
        "input_dim",
        "input_features",
        "n_features",
    )

    for name in input_names:

        if name in parameters:
            kwargs[name] = input_size
            break

    # ---------------------------------------------------------
    # Hidden dimension aliases
    # ---------------------------------------------------------

    hidden_names = (
        "hidden_size",
        "hidden_dim",
        "hidden_features",
    )

    for name in hidden_names:

        if name in parameters:
            kwargs[name] = hidden_size
            break

    # ---------------------------------------------------------
    # Output dimension aliases
    # ---------------------------------------------------------

    output_names = (
        "output_size",
        "output_dim",
        "output_features",
        "n_outputs",
    )

    for name in output_names:

        if name in parameters:
            kwargs[name] = output_size
            break

    # ---------------------------------------------------------
    # Number of layers if required.
    # ---------------------------------------------------------

    if "num_layers" in parameters:

        kwargs["num_layers"] = 2

    elif "layers" in parameters:

        kwargs["layers"] = 2

    # ---------------------------------------------------------
    # Forecast horizon. The final Linear layer emits
    # horizon * output_size values.
    # ---------------------------------------------------------

    if "horizon" in parameters:

        kwargs["horizon"] = horizon

    # ---------------------------------------------------------
    # Build model.
    # ---------------------------------------------------------

    try:

        model = TrafficLSTM(
            **kwargs
        )

    except TypeError:

        # Some implementations use purely positional
        # arguments. Fall back to the standard project
        # ordering.
        model = TrafficLSTM(
            input_size,
            hidden_size,
            output_size,
        )

    # ---------------------------------------------------------
    # Load trained weights.
    # ---------------------------------------------------------

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    model.eval()

    return model


# =============================================================
# NORMALISATION
# =============================================================

def get_checkpoint_value(
    checkpoint,
    names,
):

    if not isinstance(
        checkpoint,
        dict,
    ):
        return None

    for name in names:

        if name in checkpoint:
            return checkpoint[name]

    return None


def get_normalisation(checkpoint):

    x_mean = get_checkpoint_value(
        checkpoint,
        (
            "x_mean",
            "X_mean",
            "input_mean",
        ),
    )

    x_std = get_checkpoint_value(
        checkpoint,
        (
            "x_std",
            "X_std",
            "input_std",
        ),
    )

    y_mean = get_checkpoint_value(
        checkpoint,
        (
            "y_mean",
            "Y_mean",
            "target_mean",
            "output_mean",
        ),
    )

    y_std = get_checkpoint_value(
        checkpoint,
        (
            "y_std",
            "Y_std",
            "target_std",
            "output_std",
        ),
    )

    if x_mean is None:
        raise KeyError(
            "x_mean not found in traffic_lstm.pt"
        )

    if x_std is None:
        raise KeyError(
            "x_std not found in traffic_lstm.pt"
        )

    if y_mean is None:
        raise KeyError(
            "y_mean not found in traffic_lstm.pt"
        )

    if y_std is None:
        raise KeyError(
            "y_std not found in traffic_lstm.pt"
        )

    x_mean = np.asarray(
        x_mean,
        dtype=np.float32,
    )

    x_std = np.asarray(
        x_std,
        dtype=np.float32,
    )

    y_mean = np.asarray(
        y_mean,
        dtype=np.float32,
    )

    y_std = np.asarray(
        y_std,
        dtype=np.float32,
    )

    x_std = np.where(
        x_std == 0,
        1.0,
        x_std,
    )

    y_std = np.where(
        y_std == 0,
        1.0,
        y_std,
    )

    return (
        x_mean,
        x_std,
        y_mean,
        y_std,
    )


# =============================================================
# LOAD META-SAC
# =============================================================

def load_meta_sac():

    checkpoint = load_checkpoint(
        META_CHECKPOINT
    )

    meta = DiscreteSAC(
        state_dim=STATE_DIM,
        n_actions=N_ACTIONS,
    )

    # ---------------------------------------------------------
    # Load the networks directly.
    #
    # This avoids the PyTorch 2.6 torch.load issue that could
    # occur inside a custom meta.load() implementation.
    # ---------------------------------------------------------

    if not isinstance(
        checkpoint,
        dict,
    ):
        raise ValueError(
            "Unexpected Meta-SAC checkpoint format."
        )

    if "actor" in checkpoint:
        meta.actor.load_state_dict(
            checkpoint["actor"]
        )

    if "q1" in checkpoint:
        meta.q1.load_state_dict(
            checkpoint["q1"]
        )

    if "q2" in checkpoint:
        meta.q2.load_state_dict(
            checkpoint["q2"]
        )

    if "tq1" in checkpoint:
        meta.tq1.load_state_dict(
            checkpoint["tq1"]
        )

    if "tq2" in checkpoint:
        meta.tq2.load_state_dict(
            checkpoint["tq2"]
        )

    meta.actor.eval()
    meta.q1.eval()
    meta.q2.eval()

    return meta


# =============================================================
# POLICY INSPECTION
# =============================================================

def inspect_policy(
    meta,
    state,
):

    state = np.asarray(
        state,
        dtype=np.float32,
    )

    if state.shape != (
        STATE_DIM,
    ):
        raise ValueError(
            f"Expected Meta-SAC state "
            f"shape {(STATE_DIM,)}, "
            f"got {state.shape}"
        )

    tensor = torch.from_numpy(
        state[None]
    ).float()

    with torch.no_grad():

        probs = meta.actor(
            tensor
        )[0]

        q1 = meta.q1(
            tensor
        )[0]

        q2 = meta.q2(
            tensor
        )[0]

        q_values = torch.minimum(
            q1,
            q2,
        )

    return (
        probs.cpu().numpy(),
        q_values.cpu().numpy(),
    )


# =============================================================
# BUILD META-SAC STATE
# =============================================================

def build_meta_state(
    state,
    history,
    lstm,
    x_mean,
    x_std,
    y_mean,
    y_std,
):

    state = np.asarray(
        state,
        dtype=np.float32,
    )

    if state.shape != (
        CURRENT_STATE_DIM,
    ):
        raise ValueError(
            "Environment returned an unexpected "
            f"state shape: {state.shape}"
        )

    # ---------------------------------------------------------
    # Prepare LSTM history
    # ---------------------------------------------------------

    hist = pad_history(
        history,
        H,
        CURRENT_STATE_DIM,
    )

    hist_norm = (
        hist - x_mean
    ) / x_std

    hist_tensor = torch.from_numpy(
        hist_norm[None]
    ).float()

    # ---------------------------------------------------------
    # LSTM forecast
    # ---------------------------------------------------------

    with torch.no_grad():

        pred_norm = (
            lstm(
                hist_tensor
            )
            .cpu()
            .numpy()
            .reshape(-1)
        )

    # ---------------------------------------------------------
    # Convert forecast back to original scale.
    #
    # y_mean / y_std are per-feature (12,), so denormalise
    # each forecast step before flattening back to 72.
    # ---------------------------------------------------------

    pred = (
        pred_norm.reshape(
            -1,
            FORECAST_FEATURES,
        )
        * y_std
        + y_mean
    ).reshape(-1)

    pred = np.maximum(
        pred,
        0.0,
    )

    # ---------------------------------------------------------
    # The trained model predicts:
    #
    #     6 future steps × 12 features = 72 values
    # ---------------------------------------------------------

    expected_forecast_size = (
        F * FORECAST_FEATURES
    )

    if pred.size != expected_forecast_size:

        raise ValueError(
            "Unexpected LSTM forecast size. "
            f"Expected {expected_forecast_size}, "
            f"got {pred.size}."
        )

    # ---------------------------------------------------------
    # Same traffic scaling used by evaluate.py
    # ---------------------------------------------------------

    traffic_scale = np.asarray(
        [5.0] * 4
        + [10.0] * 4
        + [1.0] * 4,
        dtype=np.float32,
    )

    # ---------------------------------------------------------
    # Scale current traffic state.
    # ---------------------------------------------------------

    current_scaled = state.copy()

    current_scaled[:12] = (
        current_scaled[:12]
        / traffic_scale
    )

    # ---------------------------------------------------------
    # Scale each forecast timestep separately.
    # ---------------------------------------------------------

    prediction_scaled = (
        pred.reshape(
            F,
            FORECAST_FEATURES,
        )
        / traffic_scale
    ).reshape(-1)

    # ---------------------------------------------------------
    # Final 86-dimensional Meta-SAC state.
    # ---------------------------------------------------------

    meta_state = np.concatenate(
        [
            current_scaled,
            prediction_scaled,
        ]
    ).astype(
        np.float32
    )

    if meta_state.shape != (
        STATE_DIM,
    ):
        raise ValueError(
            "Incorrect Meta-SAC state size. "
            f"Expected {(STATE_DIM,)}, "
            f"got {meta_state.shape}"
        )

    return meta_state


# =============================================================
# ENVIRONMENT STEP COMPATIBILITY
# =============================================================

def step_environment(
    env,
    action,
):

    result = env.step(
        action
    )

    if len(result) == 5:

        (
            next_state,
            reward,
            terminated,
            truncated,
            info,
        ) = result

        done = (
            terminated
            or truncated
        )

        return (
            next_state,
            reward,
            done,
            info,
        )

    if len(result) == 4:

        (
            next_state,
            reward,
            done,
            info,
        ) = result

        return (
            next_state,
            reward,
            done,
            info,
        )

    raise RuntimeError(
        "Unexpected environment.step() "
        f"return format: {len(result)} values."
    )


# =============================================================
# MAIN
# =============================================================

def main():

    print()
    print("=" * 70)
    print("HATCS-LSTM META-SAC POLICY DIAGNOSTIC")
    print("=" * 70)
    print()

    cfg = load_config()

    print(
        f"Config:       {CONFIG_PATH}"
    )

    print(
        f"LSTM model:   {LSTM_CHECKPOINT}"
    )

    print(
        f"Meta-SAC:     {META_CHECKPOINT}"
    )

    print(
        f"Output:       {OUTPUT_CSV}"
    )

    print()

    # =========================================================
    # LOAD LSTM
    # =========================================================

    print(
        "Loading LSTM checkpoint..."
    )

    lstm_checkpoint = load_lstm_checkpoint = (
        load_checkpoint(
            LSTM_CHECKPOINT
        )
    )

    (
        x_mean,
        x_std,
        y_mean,
        y_std,
    ) = get_normalisation(
        lstm_checkpoint
    )

    lstm = build_lstm(
        lstm_checkpoint
    )

    print(
        "LSTM loaded successfully."
    )

    # =========================================================
    # LOAD META-SAC
    # =========================================================

    print(
        "Loading Meta-SAC checkpoint..."
    )

    meta = load_meta_sac()

    print(
        "Meta-SAC loaded successfully."
    )

    print()

    # =========================================================
    # OUTPUT
    # =========================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows = []

    # =========================================================
    # SCENARIOS
    # =========================================================

    for scenario in SCENARIOS:

        print()
        print("=" * 70)
        print(
            f"SCENARIO: {scenario}"
        )
        print("=" * 70)

        generate_scenario(
            scenario
        )

        env = SumoTrafficEnv(
            cfg
        )

        scenario_probabilities = []
        scenario_q_values = []
        scenario_selected = []

        # -----------------------------------------------------
        # Episodes
        # -----------------------------------------------------

        for episode_idx in range(
            EPISODES_PER_SCENARIO
        ):

            episode = (
                episode_idx + 1
            )

            seed = (
                10000
                + episode_idx
            )

            print(
                f"Episode {episode}/"
                f"{EPISODES_PER_SCENARIO}"
            )

            reset_result = env.reset(
                seed=seed
            )

            if isinstance(
                reset_result,
                tuple,
            ):
                state = (
                    reset_result[0]
                )
            else:
                state = reset_result

            state = np.asarray(
                state,
                dtype=np.float32,
            )

            history = [
                state.copy()
            ]

            # -------------------------------------------------
            # 60 decisions, matching the evaluation setup.
            # -------------------------------------------------

            for decision in range(
                60
            ):

                meta_state = (
                    build_meta_state(
                        state=state,
                        history=history,
                        lstm=lstm,
                        x_mean=x_mean,
                        x_std=x_std,
                        y_mean=y_mean,
                        y_std=y_std,
                    )
                )

                probs, q_values = (
                    inspect_policy(
                        meta,
                        meta_state,
                    )
                )

                selected = int(
                    np.argmax(
                        probs
                    )
                )

                # -------------------------------------------------
                # Record
                # -------------------------------------------------

                rows.append(
                    {
                        "scenario": scenario,
                        "episode": episode,
                        "decision": decision + 1,
                        "selected": selected,

                        "fixed_prob": float(
                            probs[0]
                        ),
                        "webster_prob": float(
                            probs[1]
                        ),
                        "sotl_prob": float(
                            probs[2]
                        ),
                        "sac_prob": float(
                            probs[3]
                        ),

                        "fixed_q": float(
                            q_values[0]
                        ),
                        "webster_q": float(
                            q_values[1]
                        ),
                        "sotl_q": float(
                            q_values[2]
                        ),
                        "sac_q": float(
                            q_values[3]
                        ),
                    }
                )

                scenario_probabilities.append(
                    probs
                )

                scenario_q_values.append(
                    q_values
                )

                scenario_selected.append(
                    selected
                )

                # -------------------------------------------------
                # Advance SUMO.
                #
                # This is only a policy-probing diagnostic.
                # The Meta-SAC decision is NOT used as the
                # traffic controller here.
                #
                # Action 0 is used only to advance the simulation
                # and obtain real traffic states.
                # -------------------------------------------------

                (
                    next_state,
                    reward,
                    done,
                    info,
                ) = step_environment(
                    env,
                    0,
                )

                state = np.asarray(
                    next_state,
                    dtype=np.float32,
                )

                history.append(
                    state.copy()
                )

                if done:
                    break

        # Release the TraCI connection before the next
        # scenario creates a new environment.
        env.close()

        # -----------------------------------------------------
        # Scenario statistics
        # -----------------------------------------------------

        probs_array = np.asarray(
            scenario_probabilities
        )

        q_array = np.asarray(
            scenario_q_values
        )

        selected_array = np.asarray(
            scenario_selected
        )

        if len(probs_array) == 0:
            continue

        mean_probs = np.mean(
            probs_array,
            axis=0,
        )

        mean_q = np.mean(
            q_array,
            axis=0,
        )

        counts = np.bincount(
            selected_array,
            minlength=N_ACTIONS,
        )

        total = len(
            selected_array
        )

        print()
        print(
            f"{scenario} POLICY SUMMARY"
        )

        print("-" * 70)

        for i, name in enumerate(
            CONTROLLER_NAMES
        ):

            percentage = (
                100.0
                * counts[i]
                / total
            )

            print(
                f"{name:<15} "
                f"prob={mean_probs[i]:.6f} "
                f"Q={mean_q[i]:.3f} "
                f"argmax={counts[i]:4d} "
                f"({percentage:6.2f}%)"
            )

    # =========================================================
    # WRITE CSV
    # =========================================================

    fieldnames = [
        "scenario",
        "episode",
        "decision",
        "selected",

        "fixed_prob",
        "webster_prob",
        "sotl_prob",
        "sac_prob",

        "fixed_q",
        "webster_q",
        "sotl_q",
        "sac_q",
    ]

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(
            rows
        )

    # =========================================================
    # FINAL SUMMARY
    # =========================================================

    print()
    print("=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)

    for scenario in SCENARIOS:

        scenario_rows = [
            row
            for row in rows
            if row["scenario"]
            == scenario
        ]

        if not scenario_rows:
            continue

        print()
        print(
            scenario
        )

        print("-" * 70)

        prob_keys = (
            "fixed_prob",
            "webster_prob",
            "sotl_prob",
            "sac_prob",
        )

        q_keys = (
            "fixed_q",
            "webster_q",
            "sotl_q",
            "sac_q",
        )

        for i, name in enumerate(
            CONTROLLER_NAMES
        ):

            probabilities = [
                row[
                    prob_keys[i]
                ]
                for row in scenario_rows
            ]

            q_values = [
                row[
                    q_keys[i]
                ]
                for row in scenario_rows
            ]

            selected_count = sum(
                1
                for row in scenario_rows
                if int(
                    row["selected"]
                ) == i
            )

            mean_probability = (
                float(
                    np.mean(
                        probabilities
                    )
                )
            )

            mean_q_value = (
                float(
                    np.mean(
                        q_values
                    )
                )
            )

            percentage = (
                100.0
                * selected_count
                / len(
                    scenario_rows
                )
            )

            print(
                f"{name:<15} "
                f"prob={mean_probability:.6f} "
                f"Q={mean_q_value:.3f} "
                f"selected={selected_count:4d} "
                f"({percentage:6.2f}%)"
            )

    print()
    print("=" * 70)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 70)
    print()
    print(
        f"Saved to:\n{OUTPUT_CSV}"
    )
    print()


# =============================================================
# ENTRY POINT
# =============================================================

if __name__ == "__main__":
    main()