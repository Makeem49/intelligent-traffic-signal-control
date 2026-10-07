from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_scenarios import (
    SCENARIOS,
    generate_scenario,
    load_config,
    load_lstm,
    load_meta_sac,
    build_lstm_feature,
    predict_traffic,
    build_meta_state,
)

from env.sumo_env import SumoTrafficEnv


CONTROLLER_NAMES = {
    0: "Fixed-Time",
    1: "Webster",
    2: "SOTL",
    3: "SAC Expert",
}


def inspect_policy(meta, meta_state):

    state_tensor = torch.as_tensor(
        meta_state,
        dtype=torch.float32,
    ).unsqueeze(0)

    with torch.no_grad():

        probabilities = meta.actor(
            state_tensor
        )[0]

        q1 = meta.q1(
            state_tensor
        )[0]

        q2 = meta.q2(
            state_tensor
        )[0]

        q_values = torch.minimum(
            q1,
            q2,
        )

    return (
        probabilities.cpu().numpy(),
        q_values.cpu().numpy(),
    )


def main():

    cfg = load_config()

    print()
    print("=" * 80)
    print("META-SAC POLICY DIAGNOSTIC")
    print("=" * 80)

    print()
    print("Loading models...")

    # ---------------------------------------------------------------
    # IMPORTANT:
    #
    # load_lstm() returns:
    #
    #   lstm
    #   x_mean
    #   x_std
    #   y_mean
    #   y_std
    #   horizon
    # ---------------------------------------------------------------

    (
        lstm,
        x_mean,
        x_std,
        y_mean,
        y_std,
        horizon,
    ) = load_lstm(cfg)

    meta = load_meta_sac(cfg)

    print()
    print("=" * 80)
    print("MODELS READY")
    print("=" * 80)

    print()
    print("Meta-SAC actions:")

    for action_id, name in CONTROLLER_NAMES.items():
        print(
            f"  {action_id} -> {name}"
        )

    decision_interval = int(
        cfg["meta"]["decision_interval"]
    )

    print()
    print(
        f"Decision interval: "
        f"{decision_interval} seconds"
    )

    # ===============================================================
    # SCENARIO LOOP
    # ===============================================================

    for scenario_name in SCENARIOS:

        print()
        print()
        print("#" * 90)
        print(
            f"SCENARIO: {scenario_name.upper()}"
        )
        print("#" * 90)

        demand = SCENARIOS[
            scenario_name
        ]

        print()
        print("Traffic demand:")

        print(
            f"  North -> South : "
            f"{demand['north']} veh/h"
        )

        print(
            f"  South -> North : "
            f"{demand['south']} veh/h"
        )

        print(
            f"  East -> West   : "
            f"{demand['east']} veh/h"
        )

        print(
            f"  West -> East   : "
            f"{demand['west']} veh/h"
        )

        # -----------------------------------------------------------
        # Generate EXACTLY the same scenario used by evaluation.
        # -----------------------------------------------------------

        generate_scenario(
            scenario_name
        )

        env = SumoTrafficEnv(
            cfg,
            gui=False,
        )

        state, _ = env.reset(
            seed=cfg["seed"]
        )

        # -----------------------------------------------------------
        # Build the SAME initial LSTM history used by evaluation.
        # -----------------------------------------------------------

        first_feature = (
            build_lstm_feature(
                env.rule_view()
            )
        )

        history = np.repeat(
            first_feature.reshape(
                1,
                -1,
            ),
            12,
            axis=0,
        ).astype(
            np.float32
        )

        decisions = 0

        selection_counts = {
            0: 0,
            1: 0,
            2: 0,
            3: 0,
        }

        done = False

        while not done:

            # =======================================================
            # 1. LSTM FORECAST
            # =======================================================

            forecast = predict_traffic(
                lstm=lstm,
                history=history,
                x_mean=x_mean,
                x_std=x_std,
                y_mean=y_mean,
                y_std=y_std,
                horizon=horizon,
            )

            # =======================================================
            # 2. BUILD 86-D META STATE
            # =======================================================

            meta_state = build_meta_state(
                current_state=state,
                forecast=forecast,
            )

            # =======================================================
            # 3. INSPECT META-SAC
            # =======================================================

            probabilities, q_values = (
                inspect_policy(
                    meta,
                    meta_state,
                )
            )

            selected = int(
                np.argmax(probabilities)
            )

            selection_counts[
                selected
            ] += 1

            # -------------------------------------------------------
            # Current traffic information
            # -------------------------------------------------------

            rule_obs = env.rule_view()

            queues = np.asarray(
                rule_obs["queues"],
                dtype=np.float32,
            )

            ns_queue = float(
                rule_obs["ns_queue"]
            )

            ew_queue = float(
                rule_obs["ew_queue"]
            )

            total_queue = float(
                queues.sum()
            )

            print()
            print(
                f"t={env.sim_time:5.0f}s | "
                f"queue={total_queue:8.1f} | "
                f"NS={ns_queue:8.1f} | "
                f"EW={ew_queue:8.1f}"
            )

            print(
                "  policy: "
                f"Fixed={probabilities[0]:.4f}  "
                f"Webster={probabilities[1]:.4f}  "
                f"SOTL={probabilities[2]:.4f}  "
                f"SAC={probabilities[3]:.4f}"
            )

            print(
                "  Q-values: "
                f"Fixed={q_values[0]:10.3f}  "
                f"Webster={q_values[1]:10.3f}  "
                f"SOTL={q_values[2]:10.3f}  "
                f"SAC={q_values[3]:10.3f}"
            )

            print(
                f"  selected: "
                f"{selected} "
                f"({CONTROLLER_NAMES[selected]})"
            )

            decisions += 1

            # =======================================================
            # 4. EXECUTE THE SELECTED CONTROLLER
            #
            # We reproduce the real evaluation behaviour here.
            # The selected controller operates for 15 SUMO steps.
            # =======================================================

            for _ in range(
                decision_interval
            ):

                if done:
                    break

                rule_obs = env.rule_view()

                # We only need to advance SUMO.
                # The actual controller choice is not the target
                # of this diagnostic.
                #
                # Keep the current stage so that the traffic state
                # evolves without introducing another policy.
                target_stage = int(
                    state[12]
                )

                (
                    next_state,
                    reward,
                    terminated,
                    truncated,
                    info,
                ) = env.step(
                    target_stage
                )

                done = (
                    bool(terminated)
                    or bool(truncated)
                )

                if not done:

                    next_rule_obs = (
                        env.rule_view()
                    )

                    next_feature = (
                        build_lstm_feature(
                            next_rule_obs
                        )
                    )

                    history = np.concatenate(
                        [
                            history[1:],
                            next_feature.reshape(
                                1,
                                -1,
                            ),
                        ],
                        axis=0,
                    )

                state = next_state

                if done:
                    break

        env.close()

        # ===========================================================
        # SCENARIO SUMMARY
        # ===========================================================

        print()
        print("-" * 80)
        print(
            f"{scenario_name.upper()} POLICY SUMMARY"
        )
        print("-" * 80)

        total = sum(
            selection_counts.values()
        )

        for action_id in range(4):

            count = selection_counts[
                action_id
            ]

            percentage = (
                100.0 * count / total
                if total > 0
                else 0.0
            )

            print(
                f"{CONTROLLER_NAMES[action_id]:12s}: "
                f"{count:3d} "
                f"({percentage:6.2f}%)"
            )

    print()
    print()
    print("=" * 90)
    print("META-SAC POLICY DIAGNOSTIC COMPLETE")
    print("=" * 90)


if __name__ == "__main__":
    main()