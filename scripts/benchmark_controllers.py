"""
Experiment 1 -- benchmark the four low-level controllers in isolation.

Each controller runs on its own for a full episode (no Meta-SAC, no LSTM)
under every training scenario. Every controller gets the same:

    * traffic scenarios   (same generator call as scripts/train_meta.py)
    * episode length      (cfg["sumo"]["episode_seconds"])
    * SUMO random seeds   (one SUMO --seed per repetition)
    * SUMO configuration  (same network/route files and step length)
    * safety constraints  (environment min-green, max-green and yellow)

and is scored with the unchanged environment reward:

    reward = -0.50 * sum(queue) - 0.02 * sum(waiting)

This shows which controller the CURRENT Meta-SAC objective actually
favours in each scenario, before the reward or Meta-SAC is changed.

Controllers (same mapping as Meta-SAC):
    0 = Fixed-Time
    1 = Webster
    2 = SOTL
    3 = SAC Expert

Why SUMO is seeded here
-----------------------
SumoTrafficEnv.reset(seed=...) only seeds Gymnasium. SUMO is launched
without --seed, so it always uses its default seed and an episode repeated
with a different reset seed is reproduced exactly. To get genuine
repetitions, this script passes --seed to SUMO (see SeededSumoEnv)
without modifying env/sumo_env.py.

Usage
-----
    python scripts/benchmark_controllers.py
    python scripts/benchmark_controllers.py --seeds 5
    python scripts/benchmark_controllers.py --scenarios ns_heavy ew_heavy
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import yaml


# =====================================================================
# PROJECT PATH
# =====================================================================

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# =====================================================================
# PROJECT IMPORTS
# =====================================================================

from env.sumo_env import SumoTrafficEnv
from controllers.controller_manager import ControllerManager

# Same scenario list and route generation as Meta-SAC training.
from scripts.train_meta import TRAINING_SCENARIOS, generate_scenario


# =====================================================================
# CONSTANTS
# =====================================================================

CONFIG_PATH = ROOT / "configs" / "config.yaml"

SAC_CHECKPOINT = ROOT / "checkpoints" / "sac_expert.pt"

RESULTS_DIR = ROOT / "results" / "controller_benchmark"

CONTROLLER_IDS = (0, 1, 2, 3)

# Must match SumoTrafficEnv._reward(). Used only to split the reward into
# its queue and waiting parts. run_episode() checks that the split
# reproduces the environment reward at every step, so a later change to
# the environment reward fails loudly instead of being misreported.
QUEUE_COEF = 0.50
WAITING_COEF = 0.02

# Per-episode metrics, in CSV/summary order.
METRICS = (
    "reward",
    "queue_term",
    "waiting_term",
    "mean_queue",
    "mean_waiting",
    "total_queue",
    "total_waiting",
    "throughput",
    "arrived_per_interval",
    "switches",
)


# =====================================================================
# SEEDED ENVIRONMENT
# =====================================================================

class SeededSumoEnv(SumoTrafficEnv):
    """SumoTrafficEnv whose SUMO process is started with --seed.

    Only the SUMO launch command changes. Network, routes, step length,
    min/max green, yellow handling and reward are inherited unchanged.
    """

    def __init__(self, cfg, sumo_seed):

        super().__init__(cfg, gui=False)

        self.sumo_seed = int(sumo_seed)

    def _start(self):

        import traci

        launch = traci.start

        def seeded_launch(command, *args, **kwargs):

            # --no-step-log only silences SUMO's progress output.
            command = list(command) + [
                "--seed",
                str(self.sumo_seed),
                "--no-step-log",
            ]

            return launch(command, *args, **kwargs)

        traci.start = seeded_launch

        try:
            super()._start()
        finally:
            traci.start = launch


# =====================================================================
# ONE EPISODE
# =====================================================================

def run_episode(
    cfg,
    manager,
    controller_id,
    sumo_seed,
    decision_interval,
):
    """Run one full episode with a single controller in charge.

    The controller chooses the NS/EW stage at every SUMO step, exactly as
    it does inside a Meta-SAC decision interval.
    """

    env = SeededSumoEnv(cfg, sumo_seed)

    try:

        state, _ = env.reset(seed=sumo_seed)

        done = False

        steps = 0
        switches = 0

        total_reward = 0.0
        total_queue = 0.0
        total_waiting = 0.0

        last_stage = int(env.stage)

        info = {}

        while not done:

            # ---------------------------------------------------------
            # SAC Expert receives the 14-D state.
            # Classical controllers receive rule_obs.
            # ---------------------------------------------------------

            target_stage = manager.act(
                controller_id=controller_id,
                rule_obs=env.rule_view(),
                sac_state=state,
            )

            (
                state,
                reward,
                terminated,
                truncated,
                info,
            ) = env.step(target_stage)

            done = bool(terminated) or bool(truncated)

            reward = float(reward)
            queue = float(info["queue"])
            waiting = float(info["waiting"])

            # ---------------------------------------------------------
            # Reward decomposition check
            # ---------------------------------------------------------

            decomposed = (
                -QUEUE_COEF * queue
                - WAITING_COEF * waiting
            )

            if abs(reward - decomposed) > 1e-3:

                raise RuntimeError(
                    "Reward decomposition does not match "
                    "SumoTrafficEnv._reward(): "
                    f"env={reward:.4f}, "
                    f"decomposed={decomposed:.4f}. "
                    "Update QUEUE_COEF / WAITING_COEF."
                )

            total_reward += reward
            total_queue += queue
            total_waiting += waiting

            if int(info["stage"]) != last_stage:

                switches += 1
                last_stage = int(info["stage"])

            steps += 1

    finally:

        env.close()

    throughput = float(info["throughput"])

    return {
        "steps": steps,
        "reward": total_reward,
        "queue_term": -QUEUE_COEF * total_queue,
        "waiting_term": -WAITING_COEF * total_waiting,
        "mean_queue": total_queue / steps,
        "mean_waiting": total_waiting / steps,
        "total_queue": total_queue,
        "total_waiting": total_waiting,
        "throughput": throughput,
        "arrived_per_interval": (
            throughput * decision_interval / steps
        ),
        "switches": switches,
    }


# =====================================================================
# SUMMARY
# =====================================================================

def summarise(rows, scenarios, seeds, decisions_per_episode):
    """Aggregate per-episode rows into per-(scenario, controller) stats.

    Because every controller runs on the same SUMO seeds, controllers are
    compared per seed (paired), not just by their means.
    """

    summary = []
    verdicts = []

    for scenario in scenarios:

        # reward[controller_id] -> array over seeds (seed order fixed)
        reward = {
            cid: np.array([
                r["reward"]
                for seed in seeds
                for r in rows
                if r["scenario"] == scenario
                and r["controller_id"] == cid
                and r["seed"] == seed
            ])
            for cid in CONTROLLER_IDS
        }

        reward_matrix = np.stack(
            [reward[cid] for cid in CONTROLLER_IDS]
        )

        # Seeds on which each controller had the best reward.
        best_per_seed = np.argmax(reward_matrix, axis=0)

        mean_reward = {
            cid: float(reward[cid].mean())
            for cid in CONTROLLER_IDS
        }

        ranking = sorted(
            CONTROLLER_IDS,
            key=lambda cid: mean_reward[cid],
            reverse=True,
        )

        best = ranking[0]

        for cid in CONTROLLER_IDS:

            episode_rows = [
                r for r in rows
                if r["scenario"] == scenario
                and r["controller_id"] == cid
            ]

            entry = {
                "scenario": scenario,
                "controller_id": cid,
                "controller": episode_rows[0]["controller"],
                "episodes": len(episode_rows),
                "rank": ranking.index(cid) + 1,
                "wins": int(np.sum(best_per_seed == CONTROLLER_IDS.index(cid))),
                # Mean reward lost per Meta-SAC decision relative to the
                # best controller. A scale indicator for how large the
                # advantage the Meta-SAC critic must resolve is.
                "gap_per_decision": (
                    (mean_reward[cid] - mean_reward[best])
                    / decisions_per_episode
                ),
            }

            for metric in METRICS:

                values = np.array(
                    [r[metric] for r in episode_rows],
                    dtype=float,
                )

                entry[f"{metric}_mean"] = float(values.mean())
                entry[f"{metric}_std"] = float(
                    values.std(ddof=1) if len(values) > 1 else 0.0
                )

            summary.append(entry)

        # -------------------------------------------------------------
        # Paired comparison: best controller vs runner-up
        # -------------------------------------------------------------

        runner_up = ranking[1]

        diff = reward[best] - reward[runner_up]

        verdicts.append({
            "scenario": scenario,
            "best": best,
            "runner_up": runner_up,
            "diff_mean": float(diff.mean()),
            "diff_std": float(
                diff.std(ddof=1) if len(diff) > 1 else 0.0
            ),
            "diff_min": float(diff.min()),
            "best_beats_runner_up": int(np.sum(diff > 0)),
            "seeds": len(diff),
        })

    return summary, verdicts


# =====================================================================
# REPORTING
# =====================================================================

def print_report(
    summary,
    verdicts,
    scenarios,
    manager,
    decisions_per_episode,
):

    width = 150

    print()
    print("=" * width)
    print("CONTROLLER BENCHMARK  (mean ± sd over SUMO seeds; reward = queue term + waiting term)")
    print("=" * width)

    print(
        f"{'Scenario':<12}"
        f"{'Controller':<12}"
        f"{'Rank':>5}"
        f"{'Wins':>6}"
        f"{'Reward':>22}"
        f"{'Queue term':>13}"
        f"{'Wait term':>12}"
        f"{'Avg queue':>11}"
        f"{'Avg waiting':>13}"
        f"{'Throughput':>18}"
        f"{'Arr/15s':>9}"
        f"{'Switches':>10}"
        f"{'Gap/dec':>9}"
    )

    print("-" * width)

    for scenario in scenarios:

        for row in sorted(
            (r for r in summary if r["scenario"] == scenario),
            key=lambda r: r["rank"],
        ):

            reward = (
                f"{row['reward_mean']:9.1f} ± "
                f"{row['reward_std']:6.1f}"
            )

            throughput = (
                f"{row['throughput_mean']:7.1f} ± "
                f"{row['throughput_std']:4.1f}"
            )

            print(
                f"{row['scenario']:<12}"
                f"{row['controller']:<12}"
                f"{row['rank']:>5d}"
                f"{row['wins']:>3d}/{row['episodes']:<2d}"
                f"{reward:>22}"
                f"{row['queue_term_mean']:>13.1f}"
                f"{row['waiting_term_mean']:>12.1f}"
                f"{row['mean_queue_mean']:>11.2f}"
                f"{row['mean_waiting_mean']:>13.1f}"
                f"{throughput:>18}"
                f"{row['arrived_per_interval_mean']:>9.2f}"
                f"{row['switches_mean']:>10.1f}"
                f"{row['gap_per_decision']:>9.2f}"
            )

        print("-" * width)

    # -----------------------------------------------------------------
    # Best controller per scenario (reward), with paired evidence
    # -----------------------------------------------------------------

    print()
    print("BEST CONTROLLER BY REWARD (paired over identical SUMO seeds)")
    print("-" * width)

    for v in verdicts:

        best = manager.name(v["best"])
        runner_up = manager.name(v["runner_up"])

        print(
            f"{v['scenario']:<12}"
            f"{best:<12}"
            f"beats {runner_up:<11} by "
            f"{v['diff_mean']:7.1f} ± {v['diff_std']:5.1f} per episode "
            f"({v['diff_mean'] / decisions_per_episode:5.2f} per decision), "
            f"on {v['best_beats_runner_up']}/{v['seeds']} seeds, "
            f"worst-seed margin {v['diff_min']:7.1f}"
        )

    # -----------------------------------------------------------------
    # Does the reward agree with the individual traffic metrics?
    # -----------------------------------------------------------------

    print()
    print("BEST CONTROLLER PER METRIC")
    print("-" * width)

    print(
        f"{'Scenario':<12}"
        f"{'Reward':<14}"
        f"{'Avg queue':<14}"
        f"{'Avg waiting':<14}"
        f"{'Throughput':<14}"
    )

    for scenario in scenarios:

        rows = [r for r in summary if r["scenario"] == scenario]

        def best_by(metric, higher_is_better):

            pick = max if higher_is_better else min

            return pick(rows, key=lambda r: r[f"{metric}_mean"])["controller"]

        print(
            f"{scenario:<12}"
            f"{best_by('reward', True):<14}"
            f"{best_by('mean_queue', False):<14}"
            f"{best_by('mean_waiting', False):<14}"
            f"{best_by('throughput', True):<14}"
        )

    print("=" * width)


def write_csv(path, rows):

    with open(path, "w", newline="") as f:

        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# =====================================================================
# MAIN
# =====================================================================

def main():

    with open(CONFIG_PATH, "r") as f:
        cfg = yaml.safe_load(f)

    parser = argparse.ArgumentParser(
        description="Benchmark Fixed-Time, Webster, SOTL and SAC Expert "
                    "independently under every training scenario."
    )

    parser.add_argument(
        "--seeds",
        type=int,
        default=int(cfg["evaluation"]["episodes"]),
        help="Repetitions per controller/scenario, each with its own "
             "SUMO seed (default: evaluation.episodes in config.yaml).",
    )

    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=TRAINING_SCENARIOS,
        default=list(TRAINING_SCENARIOS),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS_DIR,
    )

    args = parser.parse_args()

    if args.seeds < 1:
        parser.error("--seeds must be at least 1")

    # -----------------------------------------------------------------
    # Experiment settings
    # -----------------------------------------------------------------

    base_seed = int(cfg.get("seed", 42))

    seeds = [base_seed + i for i in range(args.seeds)]

    episode_seconds = int(cfg["sumo"]["episode_seconds"])

    decision_interval = int(cfg["meta"]["decision_interval"])

    decisions_per_episode = episode_seconds // decision_interval

    print()
    print("=" * 70)
    print("EXPERIMENT 1: CONTROLLER BENCHMARK")
    print("=" * 70)
    print(f"Scenarios              : {', '.join(args.scenarios)}")
    print(f"SUMO seeds             : {seeds}")
    print(f"Episode length         : {episode_seconds} s")
    print(f"Meta decision interval : {decision_interval} s "
          f"({decisions_per_episode} decisions/episode)")
    print(f"Min/max green, yellow  : {cfg['sumo']['min_green']} / "
          f"{cfg['sumo']['max_green']} / {cfg['sumo']['yellow_time']} s")
    print(f"Reward                 : -{QUEUE_COEF} * queue "
          f"- {WAITING_COEF} * waiting (per step)")
    print("=" * 70)

    # -----------------------------------------------------------------
    # Controllers
    # -----------------------------------------------------------------

    manager = ControllerManager(cfg, sac_state_dim=14, device="cpu")

    if not SAC_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"SAC Expert checkpoint not found:\n{SAC_CHECKPOINT}"
        )

    manager.load_sac_expert(SAC_CHECKPOINT)

    # -----------------------------------------------------------------
    # Run
    # -----------------------------------------------------------------

    rows = []

    for scenario in args.scenarios:

        print()
        print(f"SCENARIO: {scenario}")

        generate_scenario(scenario)

        for seed in seeds:

            for cid in CONTROLLER_IDS:

                result = run_episode(
                    cfg=cfg,
                    manager=manager,
                    controller_id=cid,
                    sumo_seed=seed,
                    decision_interval=decision_interval,
                )

                row = {
                    "scenario": scenario,
                    "controller_id": cid,
                    "controller": manager.name(cid),
                    "seed": seed,
                    **result,
                }

                rows.append(row)

                print(
                    f"  {scenario:<11} seed={seed} "
                    f"{row['controller']:<11} "
                    f"reward={row['reward']:9.1f} "
                    f"avg_queue={row['mean_queue']:6.2f} "
                    f"avg_waiting={row['mean_waiting']:7.1f} "
                    f"throughput={row['throughput']:5.0f} "
                    f"switches={row['switches']:3d}"
                )

    # -----------------------------------------------------------------
    # Summarise, report, save
    # -----------------------------------------------------------------

    summary, verdicts = summarise(
        rows,
        args.scenarios,
        seeds,
        decisions_per_episode,
    )

    print_report(
        summary,
        verdicts,
        args.scenarios,
        manager,
        decisions_per_episode,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    episodes_csv = args.output_dir / "benchmark_episodes.csv"
    summary_csv = args.output_dir / "benchmark_summary.csv"

    write_csv(episodes_csv, rows)
    write_csv(summary_csv, summary)

    print()
    print(f"Per-episode results -> {episodes_csv}")
    print(f"Summary             -> {summary_csv}")


if __name__ == "__main__":
    main()
