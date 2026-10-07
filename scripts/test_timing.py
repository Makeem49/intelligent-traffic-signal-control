import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import yaml

from env.sumo_env import SumoTrafficEnv


def print_state(env, step):
    """Print both logical controller state and physical SUMO phase."""

    view = env.rule_view()

    logical_stage = view["phase"]
    phase_time = view["phase_time"]
    episode_time = view["episode_time"]
    in_yellow = view["in_yellow"]

    # Read the actual physical SUMO phase.
    sumo_phase = env.traci.trafficlight.getPhase(env.tls)

    phase_name = {
        0: "NS GREEN",
        1: "NS YELLOW",
        2: "EW GREEN",
        3: "EW YELLOW",
    }.get(sumo_phase, "UNKNOWN")

    print(
        f"step={step:02d} | "
        f"logical_stage={logical_stage} | "
        f"in_yellow={in_yellow} | "
        f"SUMO_phase={sumo_phase} ({phase_name}) | "
        f"stage_elapsed={phase_time:.1f}s | "
        f"sim_time={episode_time:.1f}s"
    )


def main():

    # -----------------------------------------------------
    # Load configuration
    # -----------------------------------------------------

    with open(PROJECT_ROOT / "configs/config.yaml") as f:
        cfg = yaml.safe_load(f)

    env = SumoTrafficEnv(cfg)

    try:

        # -------------------------------------------------
        # Reset
        # -------------------------------------------------

        observation, info = env.reset(seed=cfg.get("seed", 42))

        print("=" * 70)
        print("TIMING VALIDATION")
        print("=" * 70)

        view = env.rule_view()
        sumo_phase = env.traci.trafficlight.getPhase(env.tls)

        print("\nInitial state:")
        print(f"  logical stage : {view['phase']}")
        print(f"  SUMO phase    : {sumo_phase}")
        print(f"  phase time    : {view['phase_time']:.1f}s")
        print(f"  sim time      : {view['episode_time']:.1f}s")

        # =================================================
        # TEST 1 — MINIMUM GREEN
        # =================================================

        print("\n" + "-" * 70)
        print("TEST 1: MINIMUM GREEN")
        print("-" * 70)

        print(
            "\nRequesting the opposite stage repeatedly.\n"
            "The safety layer should prevent a switch before "
            "the minimum green time."
        )

        minimum_green_respected = True

        for step in range(1, 13):

            # Request EW while NS is currently green.
            action = 1

            observation, reward, terminated, truncated, info = env.step(action)

            print_state(env, step)

            view = env.rule_view()

            # Before 10 seconds, the controller must still
            # be in the original green stage.
            if step <= 10:
                if view["in_yellow"]:
                    minimum_green_respected = False

            if terminated or truncated:
                break

        if minimum_green_respected:
            print("\nPASS: Minimum green time respected.")
        else:
            print("\nFAIL: Signal switched before minimum green time.")

        # =================================================
        # TEST 2 — YELLOW TRANSITION
        # =================================================

        print("\n" + "-" * 70)
        print("TEST 2: YELLOW TRANSITION")
        print("-" * 70)

        print(
            "\nContinuing to request the opposite stage.\n"
            "The signal should transition through yellow "
            "before entering the opposite green."
        )

        yellow_seen = False
        switched_to_ew = False

        for step in range(13, 20):

            action = 1

            observation, reward, terminated, truncated, info = env.step(action)

            print_state(env, step)

            view = env.rule_view()
            sumo_phase = env.traci.trafficlight.getPhase(env.tls)

            # Correct yellow detection.
            if view["in_yellow"]:
                yellow_seen = True

            # Physical SUMO phase 2 = EW green.
            if sumo_phase == 2:
                switched_to_ew = True

            if terminated or truncated:
                break

        if yellow_seen:
            print("\nPASS: Yellow phase detected.")
        else:
            print("\nFAIL: Yellow phase was not detected.")

        if switched_to_ew:
            print("PASS: Signal transitioned to EW green.")
        else:
            print("FAIL: Signal did not transition to EW green.")

        # =================================================
        # TEST 3 — SUMO PHASE MAPPING
        # =================================================

        print("\n" + "-" * 70)
        print("TEST 3: SUMO PHASE MAPPING")
        print("-" * 70)

        phase_mapping = {
            0: "North/South GREEN",
            1: "North/South YELLOW",
            2: "East/West GREEN",
            3: "East/West YELLOW",
        }

        for phase, description in phase_mapping.items():
            print(f"SUMO phase {phase} -> {description}")

        # =================================================
        # TEST 4 — CONFIGURATION
        # =================================================

        print("\n" + "-" * 70)
        print("TEST 4: CONFIGURATION VALUES")
        print("-" * 70)

        min_green = cfg["sumo"]["min_green"]
        yellow_time = cfg["sumo"]["yellow_time"]
        max_green = cfg["sumo"]["max_green"]

        print(f"Minimum green : {min_green:.1f}s")
        print(f"Yellow time   : {yellow_time:.1f}s")
        print(f"Maximum green : {max_green:.1f}s")

        assert min_green == 10.0, (
            f"Expected min_green=10.0, got {min_green}"
        )

        assert yellow_time == 3.0, (
            f"Expected yellow_time=3.0, got {yellow_time}"
        )

        assert max_green == 60.0, (
            f"Expected max_green=60.0, got {max_green}"
        )

        print("\nPASS: Configuration values are correct.")

        print("\n" + "=" * 70)
        print("TIMING VALIDATION COMPLETE")
        print("=" * 70)

    finally:
        env.close()


if __name__ == "__main__":
    main()