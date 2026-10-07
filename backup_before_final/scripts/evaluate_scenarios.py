# """
# Multi-scenario evaluation for HATCS-LSTM.

# Architecture:

#     SUMO traffic state
#           |
#           v
#         LSTM
#           |
#           v
#     Traffic forecast
#           |
#           v
#      Meta-SAC
#           |
#           v
#     Controller choice
#       /    |    |    \
#  Fixed  Webster SOTL SAC
#  Time             Expert
#           |
#           v
#    Traffic signal

# Meta-SAC makes one controller-selection decision every 15 seconds.

# The selected controller then operates every SUMO simulation step
# during that 15-second interval.

# Controllers:
#     0 = Fixed-Time
#     1 = Webster
#     2 = SOTL
#     3 = SAC Expert
# """

# from __future__ import annotations

# import argparse
# import csv
# import subprocess
# import sys
# from pathlib import Path

# import numpy as np
# import torch
# import yaml


# # =====================================================================
# # PROJECT PATH
# # =====================================================================

# ROOT = Path(__file__).resolve().parents[1]

# if str(ROOT) not in sys.path:
#     sys.path.insert(0, str(ROOT))


# # =====================================================================
# # PROJECT IMPORTS
# # =====================================================================

# from env.sumo_env import SumoTrafficEnv
# from models.lstm_predictor import TrafficLSTM
# from models.meta_sac import DiscreteSAC
# from controllers.controller_manager import ControllerManager
# from scripts.train_meta import build_meta_state


# # =====================================================================
# # FILE PATHS
# # =====================================================================

# CONFIG_PATH = ROOT / "configs" / "config.yaml"

# LSTM_CHECKPOINT = (
#     ROOT / "checkpoints" / "traffic_lstm.pt"
# )

# META_CHECKPOINT = (
#     ROOT / "checkpoints" / "meta_sac.pt"
# )

# SAC_CHECKPOINT = (
#     ROOT / "checkpoints" / "sac_expert.pt"
# )

# NETWORK_GENERATOR = (
#     ROOT / "scripts" / "generate_sumo_network.py"
# )

# RESULTS_DIR = (
#     ROOT / "results" / "multi_scenario"
# )

# RESULTS_DIR.mkdir(
#     parents=True,
#     exist_ok=True,
# )

# RESULTS_FILE = (
#     RESULTS_DIR / "multi_scenario_results.csv"
# )


# # =====================================================================
# # TRAFFIC SCENARIOS
# # =====================================================================

# SCENARIOS = {

#     "balanced": {
#         "north": 360,
#         "south": 360,
#         "east": 240,
#         "west": 240,
#     },

#     "ns_heavy": {
#         "north": 600,
#         "south": 600,
#         "east": 150,
#         "west": 150,
#     },

#     "ew_heavy": {
#         "north": 150,
#         "south": 150,
#         "east": 600,
#         "west": 600,
#     },

#     "asymmetric": {
#         "north": 600,
#         "south": 200,
#         "east": 500,
#         "west": 100,
#     },
# }


# # =====================================================================
# # CONTROLLER NAMES
# # =====================================================================

# CONTROLLER_NAMES = {
#     0: "Fixed-Time",
#     1: "Webster",
#     2: "SOTL",
#     3: "SAC Expert",
# }


# # =====================================================================
# # LOAD CONFIG
# # =====================================================================

# def load_config():
#     with open(
#         CONFIG_PATH,
#         "r",
#     ) as f:
#         return yaml.safe_load(f)


# # =====================================================================
# # META-SAC STATE
# # =====================================================================
# #
# # The 86-D Meta-SAC state is built with the SAME function used in
# # training (scripts/train_meta.py). The LSTM was trained on the
# # environment's normalised 14-D observation, so its history must be
# # a list of env observations, not raw rule_view() values. Sharing the
# # function guarantees evaluation sees the state distribution the
# # policy was trained on.
# # =====================================================================


# # =====================================================================
# # LOAD LSTM
# # =====================================================================

# def load_lstm(cfg):

#     print()
#     print("=" * 70)
#     print("LOADING LSTM")
#     print("=" * 70)

#     checkpoint = torch.load(
#         LSTM_CHECKPOINT,
#         map_location="cpu",
#         weights_only=False,
#     )

#     required_keys = {
#         "model_state_dict",
#         "input_size",
#         "output_size",
#         "history",
#         "horizon",
#         "x_mean",
#         "x_std",
#         "y_mean",
#         "y_std",
#     }

#     missing = (
#         required_keys
#         - set(checkpoint.keys())
#     )

#     if missing:
#         raise RuntimeError(
#             "LSTM checkpoint missing keys: "
#             f"{missing}"
#         )

#     input_size = int(
#         checkpoint["input_size"]
#     )

#     output_size = int(
#         checkpoint["output_size"]
#     )

#     history_length = int(
#         checkpoint["history"]
#     )

#     horizon = int(
#         checkpoint["horizon"]
#     )

#     # ---------------------------------------------------------------
#     # Validate architecture.
#     # ---------------------------------------------------------------

#     if input_size != 14:
#         raise ValueError(
#             f"Expected LSTM input size 14, "
#             f"got {input_size}"
#         )

#     if output_size != 12:
#         raise ValueError(
#             f"Expected LSTM output size 12, "
#             f"got {output_size}"
#         )

#     if history_length != 12:
#         raise ValueError(
#             f"Expected history length 12, "
#             f"got {history_length}"
#         )

#     if horizon != 6:
#         raise ValueError(
#             f"Expected forecast horizon 6, "
#             f"got {horizon}"
#         )

#     # ---------------------------------------------------------------
#     # Construct LSTM.
#     # ---------------------------------------------------------------

#     lstm = TrafficLSTM(
#         input_size=input_size,
#         output_size=output_size,
#         hidden_size=int(
#             cfg["lstm"]["hidden_size"]
#         ),
#         num_layers=int(
#             cfg["lstm"]["num_layers"]
#         ),
#         dropout=float(
#             cfg["lstm"]["dropout"]
#         ),
#         horizon=horizon,
#     )

#     lstm.load_state_dict(
#         checkpoint["model_state_dict"]
#     )

#     lstm.eval()

#     # ---------------------------------------------------------------
#     # Load normalization statistics.
#     # ---------------------------------------------------------------

#     x_mean = np.asarray(
#         checkpoint["x_mean"],
#         dtype=np.float32,
#     )

#     x_std = np.asarray(
#         checkpoint["x_std"],
#         dtype=np.float32,
#     )

#     y_mean = np.asarray(
#         checkpoint["y_mean"],
#         dtype=np.float32,
#     )

#     y_std = np.asarray(
#         checkpoint["y_std"],
#         dtype=np.float32,
#     )

#     x_std = np.maximum(
#         x_std,
#         1e-6,
#     )

#     y_std = np.maximum(
#         y_std,
#         1e-6,
#     )

#     print("LSTM loaded successfully")
#     print(
#         f"Input size : {input_size}"
#     )
#     print(
#         f"Output size: {output_size}"
#     )
#     print(
#         f"History    : {history_length}"
#     )
#     print(
#         f"Horizon    : {horizon}"
#     )

#     return (
#         lstm,
#         x_mean,
#         x_std,
#         y_mean,
#         y_std,
#         horizon,
#     )


# # =====================================================================
# # LOAD META-SAC
# # =====================================================================

# def load_meta_sac(cfg, checkpoint_path=META_CHECKPOINT):

#     print()
#     print("=" * 70)
#     print("LOADING META-SAC")
#     print("=" * 70)
#     print(f"Checkpoint: {checkpoint_path}")

#     # ---------------------------------------------------------------
#     # Meta-SAC state dimension.
#     # ---------------------------------------------------------------

#     meta_state_dim = (
#         14
#         + (12 * 6)
#     )

#     if meta_state_dim != 86:
#         raise RuntimeError(
#             "Expected Meta-SAC state dimension 86, "
#             f"got {meta_state_dim}"
#         )

#     meta_cfg = cfg["meta"]

#     # ---------------------------------------------------------------
#     # IMPORTANT:
#     #
#     # DiscreteSAC constructor uses ONE learning rate:
#     #
#     #     lr
#     #
#     # It does NOT use actor_lr / critic_lr arguments.
#     # ---------------------------------------------------------------

#     meta = DiscreteSAC(
#         state_dim=meta_state_dim,
#         n_actions=4,
#         lr=float(
#             meta_cfg["actor_lr"]
#         ),
#         gamma=float(
#             meta_cfg["gamma"]
#         ),
#         tau=float(
#             meta_cfg["tau"]
#         ),
#         alpha=float(
#             meta_cfg["alpha"]
#         ),
#         capacity=int(
#             meta_cfg["replay_size"]
#         ),
#         device="cpu",
#     )

#     checkpoint = torch.load(
#         checkpoint_path,
#         map_location="cpu",
#         weights_only=False,
#     )

#     required_keys = {
#         "actor",
#         "q1",
#         "q2",
#         "tq1",
#         "tq2",
#     }

#     missing = (
#         required_keys
#         - set(checkpoint.keys())
#     )

#     if missing:
#         raise RuntimeError(
#             "Meta-SAC checkpoint missing keys: "
#             f"{missing}"
#         )

#     # ---------------------------------------------------------------
#     # Load actor.
#     # ---------------------------------------------------------------

#     meta.actor.load_state_dict(
#         checkpoint["actor"]
#     )

#     # ---------------------------------------------------------------
#     # Load critics.
#     # ---------------------------------------------------------------

#     meta.q1.load_state_dict(
#         checkpoint["q1"]
#     )

#     meta.q2.load_state_dict(
#         checkpoint["q2"]
#     )

#     meta.tq1.load_state_dict(
#         checkpoint["tq1"]
#     )

#     meta.tq2.load_state_dict(
#         checkpoint["tq2"]
#     )

#     # ---------------------------------------------------------------
#     # Evaluation mode.
#     # ---------------------------------------------------------------

#     meta.actor.eval()
#     meta.q1.eval()
#     meta.q2.eval()
#     meta.tq1.eval()
#     meta.tq2.eval()

#     print("Meta-SAC loaded successfully")
#     print(
#         f"State dimension: {meta_state_dim}"
#     )

#     print()
#     print("Actions:")
#     print("  0 -> Fixed-Time")
#     print("  1 -> Webster")
#     print("  2 -> SOTL")
#     print("  3 -> SAC Expert")

#     return meta


# # =====================================================================
# # GENERATE SCENARIO
# # =====================================================================

# def generate_scenario(
#     scenario_name,
# ):

#     print()
#     print("=" * 70)
#     print(
#         f"GENERATING SCENARIO: "
#         f"{scenario_name.upper()}"
#     )
#     print("=" * 70)

#     subprocess.run(
#         [
#             sys.executable,
#             str(NETWORK_GENERATOR),
#             "--scenario",
#             scenario_name,
#         ],
#         cwd=ROOT,
#         check=True,
#     )


# # =====================================================================
# # RUN BASELINE CONTROLLER
# # =====================================================================

# def run_single_controller(
#     cfg,
#     controller_id,
#     manager,
#     episodes,
#     scenario_name,
# ):
#     """
#     Evaluate one baseline controller.

#     The controller makes a decision at every SUMO step.

#     This means:

#         SUMO step
#             |
#             v
#         controller
#             |
#             v
#         traffic signal
#     """

#     controller_name = (
#         CONTROLLER_NAMES[
#             controller_id
#         ]
#     )

#     print()
#     print("-" * 70)
#     print(
#         f"EVALUATING {controller_name.upper()}"
#     )
#     print(
#         f"Scenario: {scenario_name}"
#     )
#     print("-" * 70)

#     episode_returns = []
#     episode_waiting = []
#     episode_queue = []
#     episode_throughput = []

#     for episode in range(
#         episodes
#     ):

#         env = SumoTrafficEnv(
#             cfg,
#             gui=False,
#         )

#         state, reset_info = env.reset(
#             seed=cfg["seed"] + episode
#         )

#         done = False

#         total_reward = 0.0
#         total_waiting = 0.0
#         total_queue = 0.0
#         final_throughput = 0.0

#         steps = 0

#         while not done:

#             # -------------------------------------------------------
#             # Current rule-controller observation.
#             # -------------------------------------------------------

#             rule_obs = env.rule_view()

#             # -------------------------------------------------------
#             # Controller chooses target stage.
#             # -------------------------------------------------------

#             target_stage = manager.act(
#                 controller_id,
#                 rule_obs,
#                 state,
#             )

#             # -------------------------------------------------------
#             # IMPORTANT:
#             #
#             # Gymnasium step API returns FIVE values:
#             #
#             # observation
#             # reward
#             # terminated
#             # truncated
#             # info
#             # -------------------------------------------------------

#             (
#                 next_state,
#                 reward,
#                 terminated,
#                 truncated,
#                 info,
#             ) = env.step(
#                 target_stage
#             )

#             # -------------------------------------------------------
#             # Combine terminated + truncated.
#             # -------------------------------------------------------

#             done = (
#                 bool(terminated)
#                 or bool(truncated)
#             )

#             # -------------------------------------------------------
#             # Metrics.
#             # -------------------------------------------------------

#             total_reward += float(
#                 reward
#             )

#             total_waiting += float(
#                 info.get(
#                     "waiting",
#                     0.0,
#                 )
#             )

#             total_queue += float(
#                 info.get(
#                     "queue",
#                     0.0,
#                 )
#             )

#             final_throughput = float(
#                 info.get(
#                     "throughput",
#                     final_throughput,
#                 )
#             )

#             state = next_state

#             steps += 1

#         # -----------------------------------------------------------
#         # Environment closes automatically at termination/truncation,
#         # but close explicitly as an additional safeguard.
#         # -----------------------------------------------------------

#         env.close()

#         episode_returns.append(
#             total_reward
#         )

#         episode_waiting.append(
#             total_waiting
#         )

#         episode_queue.append(
#             total_queue
#         )

#         episode_throughput.append(
#             final_throughput
#         )

#         print(
#             f"episode={episode + 1:02d} "
#             f"return={total_reward:10.3f} "
#             f"waiting={total_waiting:10.1f} "
#             f"queue={total_queue:8.1f} "
#             f"throughput={final_throughput:8.1f} "
#             f"steps={steps}"
#         )

#     return {
#         "controller": controller_name,

#         "waiting": float(
#             np.mean(
#                 episode_waiting
#             )
#         ),

#         "queue": float(
#             np.mean(
#                 episode_queue
#             )
#         ),

#         "throughput": float(
#             np.mean(
#                 episode_throughput
#             )
#         ),

#         "reward": float(
#             np.mean(
#                 episode_returns
#             )
#         ),

#         "fixed_sel": 0,
#         "webster_sel": 0,
#         "sotl_sel": 0,
#         "sac_sel": 0,
#     }


# # =====================================================================
# # RUN HATCS-LSTM
# # =====================================================================

# def run_hatcs(
#     cfg,
#     manager,
#     meta,
#     lstm,
#     x_mean,
#     x_std,
#     y_mean,
#     y_std,
#     horizon,
#     episodes,
#     scenario_name,
# ):
#     """
#     Evaluate the complete HATCS-LSTM system.

#     Every 15 seconds:

#         current traffic state
#                   +
#         LSTM forecast
#                   |
#                   v
#               Meta-SAC
#                   |
#                   v
#         controller selection
#                   |
#                   v
#         selected controller
#                   |
#             15 seconds
#                   |
#                   v
#               SUMO

#     The selected controller itself acts every SUMO step.
#     """

#     print()
#     print("-" * 70)
#     print("EVALUATING HATCS-LSTM")
#     print(
#         f"Scenario: {scenario_name}"
#     )
#     print("-" * 70)

#     decision_interval = int(
#         cfg["meta"]["decision_interval"]
#     )

#     if decision_interval != 15:

#         raise ValueError(
#             "The trained Meta-SAC uses a "
#             f"15-second decision interval, "
#             f"but config contains "
#             f"{decision_interval}."
#         )

#     episode_seconds = int(
#         cfg["sumo"]["episode_seconds"]
#     )

#     if (
#         episode_seconds
#         % decision_interval
#         != 0
#     ):

#         raise ValueError(
#             "Episode duration must be divisible "
#             "by the Meta-SAC decision interval."
#         )

#     decisions_per_episode = (
#         episode_seconds
#         // decision_interval
#     )

#     # ---------------------------------------------------------------
#     # Global selection counters.
#     # ---------------------------------------------------------------

#     selection_counts = {
#         0: 0,
#         1: 0,
#         2: 0,
#         3: 0,
#     }

#     episode_returns = []
#     episode_waiting = []
#     episode_queue = []
#     episode_throughput = []

#     # =================================================================
#     # EPISODES
#     # =================================================================

#     for episode in range(
#         episodes
#     ):

#         print()
#         print(
#             f"Starting HATCS episode "
#             f"{episode + 1}/{episodes}"
#         )

#         env = SumoTrafficEnv(
#             cfg,
#             gui=False,
#         )

#         # -------------------------------------------------------------
#         # Gymnasium reset API:
#         #
#         # observation, info
#         # -------------------------------------------------------------

#         state, reset_info = env.reset(
#             seed=cfg["seed"] + episode
#         )

#         # -------------------------------------------------------------
#         # Initial LSTM history (same as training).
#         #
#         # History holds the environment's normalised 14-D
#         # observations. build_meta_state() pads it to 12 steps
#         # by repeating the oldest observation.
#         # -------------------------------------------------------------

#         state = np.asarray(
#             state,
#             dtype=np.float32,
#         )

#         history = [
#             state.copy()
#         ]

#         done = False

#         total_reward = 0.0
#         total_waiting = 0.0
#         total_queue = 0.0
#         final_throughput = 0.0

#         decisions = 0
#         steps = 0

#         # =============================================================
#         # META DECISION LOOP
#         # =============================================================

#         while not done:

#             # =========================================================
#             # 1-2. LSTM FORECAST + 86-D META STATE (same as training)
#             # =========================================================

#             meta_state = build_meta_state(
#                 state=state,
#                 history=history,
#                 lstm=lstm,
#                 H=int(cfg["features"]["history_length"]),
#                 F=horizon,
#                 dim=int(cfg["features"]["input_size"]),
#                 x_mean=x_mean,
#                 x_std=x_std,
#                 y_mean=y_mean,
#                 y_std=y_std,
#             )

#             # =========================================================
#             # 3. META-SAC SELECTS CONTROLLER
#             # =========================================================

#             controller_id = int(
#                 meta.act(
#                     meta_state,
#                     deterministic=True,
#                 )
#             )

#             if controller_id not in (
#                 0,
#                 1,
#                 2,
#                 3,
#             ):

#                 raise ValueError(
#                     "Meta-SAC returned invalid "
#                     f"controller ID: {controller_id}"
#                 )

#             controller_name = (
#                 CONTROLLER_NAMES[
#                     controller_id
#                 ]
#             )

#             selection_counts[
#                 controller_id
#             ] += 1

#             decisions += 1

#             # =========================================================
#             # 4. EXECUTE SELECTED CONTROLLER
#             # =========================================================

#             interval_reward = 0.0
#             interval_steps = 0

#             for _ in range(
#                 decision_interval
#             ):

#                 if done:
#                     break

#                 # -----------------------------------------------------
#                 # Rule-controller observation.
#                 # -----------------------------------------------------

#                 rule_obs = (
#                     env.rule_view()
#                 )

#                 # -----------------------------------------------------
#                 # IMPORTANT:
#                 #
#                 # Classical controllers use rule_obs.
#                 #
#                 # SAC Expert uses the raw 14-D state.
#                 #
#                 # Meta-SAC's 86-D state is NOT passed to SAC Expert.
#                 # -----------------------------------------------------

#                 target_stage = manager.act(
#                     controller_id,
#                     rule_obs,
#                     state,
#                 )

#                 # -----------------------------------------------------
#                 # Gymnasium 5-value step API.
#                 # -----------------------------------------------------

#                 (
#                     next_state,
#                     reward,
#                     terminated,
#                     truncated,
#                     info,
#                 ) = env.step(
#                     target_stage
#                 )

#                 # -----------------------------------------------------
#                 # Episode status.
#                 # -----------------------------------------------------

#                 done = (
#                     bool(terminated)
#                     or bool(truncated)
#                 )

#                 # -----------------------------------------------------
#                 # Reward.
#                 # -----------------------------------------------------

#                 reward = float(
#                     reward
#                 )

#                 interval_reward += (
#                     reward
#                 )

#                 total_reward += (
#                     reward
#                 )

#                 # -----------------------------------------------------
#                 # Metrics.
#                 # -----------------------------------------------------

#                 total_waiting += float(
#                     info.get(
#                         "waiting",
#                         0.0,
#                     )
#                 )

#                 total_queue += float(
#                     info.get(
#                         "queue",
#                         0.0,
#                     )
#                 )

#                 final_throughput = float(
#                     info.get(
#                         "throughput",
#                         final_throughput,
#                     )
#                 )

#                 # -----------------------------------------------------
#                 # Update current state and LSTM history (same as
#                 # training: append the new 14-D env observation).
#                 # -----------------------------------------------------

#                 state = np.asarray(
#                     next_state,
#                     dtype=np.float32,
#                 )

#                 history.append(
#                     state.copy()
#                 )

#                 steps += 1
#                 interval_steps += 1

#             # =========================================================
#             # DECISION LOG
#             # =========================================================

#             print(
#                 f"episode={episode + 1:02d} "
#                 f"decision={decisions:03d} "
#                 f"controller={controller_name:12s} "
#                 f"steps={interval_steps:02d} "
#                 f"interval_reward="
#                 f"{interval_reward:9.3f} "
#                 f"time={steps:04d}"
#             )

#         # -------------------------------------------------------------
#         # Close environment.
#         # -------------------------------------------------------------

#         env.close()

#         # -------------------------------------------------------------
#         # Validate number of Meta-SAC decisions.
#         # -------------------------------------------------------------

#         if decisions != decisions_per_episode:

#             raise RuntimeError(
#                 f"Episode {episode + 1} produced "
#                 f"{decisions} Meta-SAC decisions. "
#                 f"Expected "
#                 f"{decisions_per_episode}."
#             )

#         # -------------------------------------------------------------
#         # Save episode results.
#         # -------------------------------------------------------------

#         episode_returns.append(
#             total_reward
#         )

#         episode_waiting.append(
#             total_waiting
#         )

#         episode_queue.append(
#             total_queue
#         )

#         episode_throughput.append(
#             final_throughput
#         )

#         print()
#         print(
#             f"Episode {episode + 1} complete"
#         )

#         print(
#             f"  return         = "
#             f"{total_reward:.3f}"
#         )

#         print(
#             f"  waiting        = "
#             f"{total_waiting:.1f}"
#         )

#         print(
#             f"  queue          = "
#             f"{total_queue:.1f}"
#         )

#         print(
#             f"  throughput     = "
#             f"{final_throughput:.1f}"
#         )

#         print(
#             f"  meta decisions = "
#             f"{decisions}"
#         )

#     # =================================================================
#     # VALIDATE TOTAL SELECTIONS
#     # =================================================================

#     total_selections = sum(
#         selection_counts.values()
#     )

#     expected_selections = (
#         episodes
#         * decisions_per_episode
#     )

#     if total_selections != (
#         expected_selections
#     ):

#         raise RuntimeError(
#             "Invalid total number of controller "
#             f"selections. "
#             f"Expected {expected_selections}, "
#             f"got {total_selections}."
#         )

#     # =================================================================
#     # RETURN RESULT
#     # =================================================================

#     return {
#         "controller": "HATCS-LSTM",

#         "waiting": float(
#             np.mean(
#                 episode_waiting
#             )
#         ),

#         "queue": float(
#             np.mean(
#                 episode_queue
#             )
#         ),

#         "throughput": float(
#             np.mean(
#                 episode_throughput
#             )
#         ),

#         "reward": float(
#             np.mean(
#                 episode_returns
#             )
#         ),

#         "fixed_sel": selection_counts[0],
#         "webster_sel": selection_counts[1],
#         "sotl_sel": selection_counts[2],
#         "sac_sel": selection_counts[3],
#     }


# # =====================================================================
# # MAIN
# # =====================================================================

# def main():

#     parser = argparse.ArgumentParser(
#         description="Evaluate the four baseline controllers and "
#                     "HATCS-LSTM under every traffic scenario."
#     )

#     parser.add_argument(
#         "--meta-checkpoint",
#         type=Path,
#         default=META_CHECKPOINT,
#         help="Meta-SAC checkpoint to evaluate "
#              f"(default: checkpoints/{META_CHECKPOINT.name}).",
#     )

#     parser.add_argument(
#         "--output",
#         type=Path,
#         default=RESULTS_FILE,
#         help="Results CSV to write "
#              f"(default: results/multi_scenario/{RESULTS_FILE.name}).",
#     )

#     args = parser.parse_args()

#     print()
#     print("=" * 80)
#     print(
#         "MULTI-SCENARIO HATCS-LSTM EVALUATION"
#     )
#     print("=" * 80)

#     # =================================================================
#     # CONFIG
#     # =================================================================

#     cfg = load_config()

#     episodes = int(
#         cfg["evaluation"]["episodes"]
#     )

#     episode_seconds = int(
#         cfg["sumo"]["episode_seconds"]
#     )

#     decision_interval = int(
#         cfg["meta"]["decision_interval"]
#     )

#     print()
#     print(
#         f"Episodes per controller : "
#         f"{episodes}"
#     )

#     print(
#         f"Episode duration        : "
#         f"{episode_seconds} seconds"
#     )

#     print(
#         f"Meta decision interval  : "
#         f"{decision_interval} seconds"
#     )

#     # =================================================================
#     # EXPERIMENT VALIDATION
#     # =================================================================

#     if (
#         episode_seconds
#         % decision_interval
#         != 0
#     ):

#         raise ValueError(
#             "Episode duration must be exactly "
#             "divisible by the Meta-SAC decision "
#             "interval."
#         )

#     decisions_per_episode = (
#         episode_seconds
#         // decision_interval
#     )

#     expected_hatsc_selections = (
#         episodes
#         * decisions_per_episode
#     )

#     print(
#         f"Meta decisions / episode: "
#         f"{decisions_per_episode}"
#     )

#     print(
#         f"Expected HATCS selections: "
#         f"{expected_hatsc_selections}"
#     )

#     # =================================================================
#     # CHECKPOINT VALIDATION
#     # =================================================================

#     checkpoints = {
#         "LSTM": LSTM_CHECKPOINT,
#         "Meta-SAC": args.meta_checkpoint,
#         "SAC Expert": SAC_CHECKPOINT,
#     }

#     for name, path in checkpoints.items():

#         if not path.exists():

#             raise FileNotFoundError(
#                 f"{name} checkpoint not found:\n"
#                 f"{path}"
#             )

#     # =================================================================
#     # LOAD MODELS
#     # =================================================================

#     (
#         lstm,
#         x_mean,
#         x_std,
#         y_mean,
#         y_std,
#         horizon,
#     ) = load_lstm(
#         cfg
#     )

#     meta = load_meta_sac(
#         cfg,
#         args.meta_checkpoint,
#     )

#     # ---------------------------------------------------------------
#     # ControllerManager expects 14-D SAC Expert input.
#     # ---------------------------------------------------------------

#     manager = ControllerManager(
#         cfg,
#         sac_state_dim=14,
#         device="cpu",
#     )

#     manager.load_sac_expert(
#         SAC_CHECKPOINT
#     )

#     print()
#     print("=" * 70)
#     print("MODELS READY")
#     print("=" * 70)

#     # =================================================================
#     # RESULTS
#     # =================================================================

#     all_results = []

#     # =================================================================
#     # SCENARIO LOOP
#     # =================================================================

#     for (
#         scenario_name,
#         demand,
#     ) in SCENARIOS.items():

#         print()
#         print()
#         print("#" * 80)
#         print(
#             f"SCENARIO: "
#             f"{scenario_name.upper()}"
#         )
#         print("#" * 80)

#         print()
#         print("Traffic demand:")

#         print(
#             f"  North -> South : "
#             f"{demand['north']} veh/h"
#         )

#         print(
#             f"  South -> North : "
#             f"{demand['south']} veh/h"
#         )

#         print(
#             f"  East  -> West  : "
#             f"{demand['east']} veh/h"
#         )

#         print(
#             f"  West  -> East  : "
#             f"{demand['west']} veh/h"
#         )

#         # -------------------------------------------------------------
#         # Generate SUMO network for this scenario.
#         # -------------------------------------------------------------

#         generate_scenario(
#             scenario_name
#         )

#         # =============================================================
#         # BASELINE EVALUATION
#         # =============================================================

#         for controller_id in (
#             0,
#             1,
#             2,
#             3,
#         ):

#             result = (
#                 run_single_controller(
#                     cfg=cfg,
#                     controller_id=controller_id,
#                     manager=manager,
#                     episodes=episodes,
#                     scenario_name=scenario_name,
#                 )
#             )

#             result[
#                 "scenario"
#             ] = scenario_name

#             all_results.append(
#                 result
#             )

#         # =============================================================
#         # HATCS-LSTM
#         # =============================================================

#         result = run_hatcs(
#             cfg=cfg,
#             manager=manager,
#             meta=meta,
#             lstm=lstm,
#             x_mean=x_mean,
#             x_std=x_std,
#             y_mean=y_mean,
#             y_std=y_std,
#             horizon=horizon,
#             episodes=episodes,
#             scenario_name=scenario_name,
#         )

#         result[
#             "scenario"
#         ] = scenario_name

#         all_results.append(
#             result
#         )

#     # =================================================================
#     # SAVE CSV
#     # =================================================================

#     fieldnames = [
#         "scenario",
#         "controller",
#         "waiting",
#         "queue",
#         "throughput",
#         "reward",
#         "fixed_sel",
#         "webster_sel",
#         "sotl_sel",
#         "sac_sel",
#     ]

#     args.output.parent.mkdir(
#         parents=True,
#         exist_ok=True,
#     )

#     with open(
#         args.output,
#         "w",
#         newline="",
#     ) as f:

#         writer = csv.DictWriter(
#             f,
#             fieldnames=fieldnames,
#         )

#         writer.writeheader()

#         for row in all_results:

#             writer.writerow(
#                 {
#                     field: row.get(
#                         field,
#                         0,
#                     )
#                     for field in fieldnames
#                 }
#             )

#     # =================================================================
#     # PRINT RESULTS
#     # =================================================================

#     print()
#     print()
#     print("=" * 110)
#     print(
#         "MULTI-SCENARIO RESULTS"
#     )
#     print("=" * 110)

#     print(
#         f"{'Scenario':15s}"
#         f"{'Controller':15s}"
#         f"{'Waiting':>14s}"
#         f"{'Queue':>14s}"
#         f"{'Throughput':>16s}"
#         f"{'Reward':>14s}"
#     )

#     print("-" * 110)

#     for row in all_results:

#         print(
#             f"{row['scenario']:15s}"
#             f"{row['controller']:15s}"
#             f"{row['waiting']:14.1f}"
#             f"{row['queue']:14.1f}"
#             f"{row['throughput']:16.1f}"
#             f"{row['reward']:14.3f}"
#         )

#     print("-" * 110)

#     # =================================================================
#     # HATCS SELECTION DISTRIBUTION
#     # =================================================================

#     print()
#     print(
#         "HATCS-LSTM CONTROLLER SELECTIONS"
#     )

#     print("-" * 80)

#     for row in all_results:

#         if (
#             row["controller"]
#             != "HATCS-LSTM"
#         ):
#             continue

#         total = (
#             row["fixed_sel"]
#             + row["webster_sel"]
#             + row["sotl_sel"]
#             + row["sac_sel"]
#         )

#         print()
#         print(
#             f"Scenario: "
#             f"{row['scenario']}"
#         )

#         print(
#             f"  Fixed-Time : "
#             f"{row['fixed_sel']:4d}"
#         )

#         print(
#             f"  Webster    : "
#             f"{row['webster_sel']:4d}"
#         )

#         print(
#             f"  SOTL       : "
#             f"{row['sotl_sel']:4d}"
#         )

#         print(
#             f"  SAC Expert : "
#             f"{row['sac_sel']:4d}"
#         )

#         print(
#             f"  TOTAL      : "
#             f"{total:4d}"
#         )

#         if total != (
#             expected_hatsc_selections
#         ):

#             raise RuntimeError(
#                 f"Invalid selection count for "
#                 f"{row['scenario']}: "
#                 f"{total}. "
#                 f"Expected "
#                 f"{expected_hatsc_selections}."
#             )

#     # =================================================================
#     # COMPLETE
#     # =================================================================

#     print()
#     print("=" * 110)
#     print(
#         "MULTI-SCENARIO EVALUATION COMPLETE"
#     )
#     print("=" * 110)

#     print()
#     print(
#         f"Results saved to:"
#     )

#     print(
#         args.output
#     )


# # =====================================================================
# # ENTRY POINT
# # =====================================================================

# if __name__ == "__main__":
#     main()

"""
Multi-scenario evaluation for HATCS-LSTM.

Architecture:

    SUMO traffic state
          |
          v
        LSTM
          |
          v
    Traffic forecast
          |
          v
     Meta-SAC
          |
          v
    Controller choice
      /    |    |    \
 Fixed  Webster SOTL SAC
 Time             Expert
          |
          v
   Traffic signal

Meta-SAC makes one controller-selection decision every 15 seconds.

The selected controller then operates every SUMO simulation step
during that 15-second interval.

Controllers:
    0 = Fixed-Time
    1 = Webster
    2 = SOTL
    3 = SAC Expert

Modes:

    Normal:
        python scripts/evaluate_scenarios.py

        Runs:
            Fixed-Time
            Webster
            SOTL
            SAC Expert
            HATCS-LSTM

        Requires:
            traffic_lstm.pt
            meta_sac.pt
            sac_expert.pt

    Baselines only:
        python scripts/evaluate_scenarios.py --baselines-only

        Runs:
            Fixed-Time
            Webster
            SOTL
            SAC Expert

        Requires:
            sac_expert.pt

        Does NOT require:
            traffic_lstm.pt
            meta_sac.pt
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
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
from models.lstm_predictor import TrafficLSTM
from models.meta_sac import DiscreteSAC
from controllers.controller_manager import ControllerManager
from scripts.train_meta import build_meta_state


# =====================================================================
# FILE PATHS
# =====================================================================

CONFIG_PATH = ROOT / "configs" / "config.yaml"

LSTM_CHECKPOINT = (
    ROOT / "checkpoints" / "traffic_lstm.pt"
)

META_CHECKPOINT = (
    ROOT / "checkpoints" / "meta_sac.pt"
)

SAC_CHECKPOINT = (
    ROOT / "checkpoints" / "sac_expert.pt"
)

NETWORK_GENERATOR = (
    ROOT / "scripts" / "generate_sumo_network.py"
)

RESULTS_DIR = (
    ROOT / "results" / "multi_scenario"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

RESULTS_FILE = (
    RESULTS_DIR / "multi_scenario_results.csv"
)

BASELINE_RESULTS_FILE = (
    RESULTS_DIR / "baseline_results.csv"
)


# =====================================================================
# TRAFFIC SCENARIOS
# =====================================================================

SCENARIOS = {

    "balanced": {
        "north": 360,
        "south": 360,
        "east": 240,
        "west": 240,
    },

    "ns_heavy": {
        "north": 600,
        "south": 600,
        "east": 150,
        "west": 150,
    },

    "ew_heavy": {
        "north": 150,
        "south": 150,
        "east": 600,
        "west": 600,
    },

    "asymmetric": {
        "north": 600,
        "south": 200,
        "east": 500,
        "west": 100,
    },
}


# =====================================================================
# CONTROLLER NAMES
# =====================================================================

CONTROLLER_NAMES = {
    0: "Fixed-Time",
    1: "Webster",
    2: "SOTL",
    3: "SAC Expert",
}


# =====================================================================
# ARGUMENT PARSER
# =====================================================================

def parse_args():
    """
    Parse command-line arguments.

    --baselines-only
        Evaluate only the four individual controllers.
        This skips LSTM and Meta-SAC completely.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate HATCS-LSTM across multiple traffic "
            "scenarios, or evaluate only the baseline controllers."
        )
    )

    parser.add_argument(
        "--baselines-only",
        action="store_true",
        help=(
            "Run only Fixed-Time, Webster, SOTL and "
            "SAC Expert. Does not require the LSTM or "
            "Meta-SAC checkpoints."
        ),
    )

    return parser.parse_args()


# =====================================================================
# LOAD CONFIG
# =====================================================================

def load_config():

    with open(
        CONFIG_PATH,
        "r",
    ) as f:

        return yaml.safe_load(f)


# =====================================================================
# LOAD LSTM
# =====================================================================

def load_lstm(cfg):

    print()
    print("=" * 70)
    print("LOADING LSTM")
    print("=" * 70)

    checkpoint = torch.load(
        LSTM_CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    required_keys = {
        "model_state_dict",
        "input_size",
        "output_size",
        "history",
        "horizon",
        "x_mean",
        "x_std",
        "y_mean",
        "y_std",
    }

    missing = (
        required_keys
        - set(checkpoint.keys())
    )

    if missing:
        raise RuntimeError(
            "LSTM checkpoint missing keys: "
            f"{missing}"
        )

    input_size = int(
        checkpoint["input_size"]
    )

    output_size = int(
        checkpoint["output_size"]
    )

    history_length = int(
        checkpoint["history"]
    )

    horizon = int(
        checkpoint["horizon"]
    )

    # ---------------------------------------------------------------
    # Validate architecture.
    # ---------------------------------------------------------------

    if input_size != 14:
        raise ValueError(
            f"Expected LSTM input size 14, "
            f"got {input_size}"
        )

    if output_size != 12:
        raise ValueError(
            f"Expected LSTM output size 12, "
            f"got {output_size}"
        )

    if history_length != 12:
        raise ValueError(
            f"Expected history length 12, "
            f"got {history_length}"
        )

    if horizon != 6:
        raise ValueError(
            f"Expected forecast horizon 6, "
            f"got {horizon}"
        )

    # ---------------------------------------------------------------
    # Construct LSTM.
    # ---------------------------------------------------------------

    lstm = TrafficLSTM(
        input_size=input_size,
        output_size=output_size,
        hidden_size=int(
            cfg["lstm"]["hidden_size"]
        ),
        num_layers=int(
            cfg["lstm"]["num_layers"]
        ),
        dropout=float(
            cfg["lstm"]["dropout"]
        ),
        horizon=horizon,
    )

    lstm.load_state_dict(
        checkpoint["model_state_dict"]
    )

    lstm.eval()

    # ---------------------------------------------------------------
    # Load normalization statistics.
    # ---------------------------------------------------------------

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

    print("LSTM loaded successfully")

    print(
        f"Input size : {input_size}"
    )

    print(
        f"Output size: {output_size}"
    )

    print(
        f"History    : {history_length}"
    )

    print(
        f"Horizon    : {horizon}"
    )

    return (
        lstm,
        x_mean,
        x_std,
        y_mean,
        y_std,
        horizon,
    )


# =====================================================================
# LOAD META-SAC
# =====================================================================

def load_meta_sac(
    cfg,
    checkpoint_path=META_CHECKPOINT,
):

    print()
    print("=" * 70)
    print("LOADING META-SAC")
    print("=" * 70)

    print(
        f"Checkpoint: {checkpoint_path}"
    )

    # ---------------------------------------------------------------
    # Meta-SAC state dimension.
    # ---------------------------------------------------------------

    meta_state_dim = (
        14
        + (12 * 6)
    )

    if meta_state_dim != 86:

        raise RuntimeError(
            "Expected Meta-SAC state dimension 86, "
            f"got {meta_state_dim}"
        )

    meta_cfg = cfg["meta"]

    # ---------------------------------------------------------------
    # Discrete SAC.
    # ---------------------------------------------------------------

    meta = DiscreteSAC(
        state_dim=meta_state_dim,
        n_actions=4,
        lr=float(
            meta_cfg["actor_lr"]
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
        device="cpu",
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    required_keys = {
        "actor",
        "q1",
        "q2",
        "tq1",
        "tq2",
    }

    missing = (
        required_keys
        - set(checkpoint.keys())
    )

    if missing:

        raise RuntimeError(
            "Meta-SAC checkpoint missing keys: "
            f"{missing}"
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

    meta.actor.eval()
    meta.q1.eval()
    meta.q2.eval()
    meta.tq1.eval()
    meta.tq2.eval()

    print(
        "Meta-SAC loaded successfully"
    )

    print(
        f"State dimension: {meta_state_dim}"
    )

    print()
    print("Actions:")
    print("  0 -> Fixed-Time")
    print("  1 -> Webster")
    print("  2 -> SOTL")
    print("  3 -> SAC Expert")

    return meta


# =====================================================================
# GENERATE SCENARIO
# =====================================================================

def generate_scenario(
    scenario_name,
):

    print()
    print("=" * 70)

    print(
        f"GENERATING SCENARIO: "
        f"{scenario_name.upper()}"
    )

    print("=" * 70)

    subprocess.run(
        [
            sys.executable,
            str(NETWORK_GENERATOR),
            "--scenario",
            scenario_name,
        ],
        cwd=ROOT,
        check=True,
    )


# =====================================================================
# RUN BASELINE CONTROLLER
# =====================================================================

def run_single_controller(
    cfg,
    controller_id,
    manager,
    episodes,
    scenario_name,
):
    """
    Evaluate one controller independently.

    The controller operates at every SUMO simulation step.
    """

    controller_name = (
        CONTROLLER_NAMES[
            controller_id
        ]
    )

    print()
    print("-" * 70)

    print(
        f"EVALUATING "
        f"{controller_name.upper()}"
    )

    print(
        f"Scenario: {scenario_name}"
    )

    print("-" * 70)

    episode_returns = []
    episode_waiting = []
    episode_queue = []
    episode_throughput = []

    for episode in range(
        episodes
    ):

        env = SumoTrafficEnv(
            cfg,
            gui=False,
        )

        state, reset_info = env.reset(
            seed=cfg["seed"] + episode
        )

        done = False

        total_reward = 0.0
        total_waiting = 0.0
        total_queue = 0.0
        final_throughput = 0.0

        steps = 0

        while not done:

            # -------------------------------------------------------
            # Current rule-controller observation.
            # -------------------------------------------------------

            rule_obs = env.rule_view()

            # -------------------------------------------------------
            # Controller selects target stage.
            # -------------------------------------------------------

            target_stage = manager.act(
                controller_id,
                rule_obs,
                state,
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

            total_reward += float(
                reward
            )

            total_waiting += float(
                info.get(
                    "waiting",
                    0.0,
                )
            )

            total_queue += float(
                info.get(
                    "queue",
                    0.0,
                )
            )

            final_throughput = float(
                info.get(
                    "throughput",
                    final_throughput,
                )
            )

            state = next_state

            steps += 1

        env.close()

        episode_returns.append(
            total_reward
        )

        episode_waiting.append(
            total_waiting
        )

        episode_queue.append(
            total_queue
        )

        episode_throughput.append(
            final_throughput
        )

        print(
            f"episode={episode + 1:02d} "
            f"return={total_reward:10.3f} "
            f"waiting={total_waiting:10.1f} "
            f"queue={total_queue:8.1f} "
            f"throughput={final_throughput:8.1f} "
            f"steps={steps}"
        )

    return {
        "controller": controller_name,

        "waiting": float(
            np.mean(
                episode_waiting
            )
        ),

        "queue": float(
            np.mean(
                episode_queue
            )
        ),

        "throughput": float(
            np.mean(
                episode_throughput
            )
        ),

        "reward": float(
            np.mean(
                episode_returns
            )
        ),

        "fixed_sel": 0,
        "webster_sel": 0,
        "sotl_sel": 0,
        "sac_sel": 0,
    }


# =====================================================================
# RUN HATCS-LSTM
# =====================================================================

def run_hatcs(
    cfg,
    manager,
    meta,
    lstm,
    x_mean,
    x_std,
    y_mean,
    y_std,
    horizon,
    episodes,
    scenario_name,
):
    """
    Evaluate the complete HATCS-LSTM system.

    Every 15 seconds:

        current traffic state
                  +
        LSTM forecast
                  |
                  v
              Meta-SAC
                  |
                  v
        controller selection
                  |
                  v
        selected controller
                  |
            15 seconds
                  |
                  v
                 SUMO
    """

    print()
    print("-" * 70)

    print(
        "EVALUATING HATCS-LSTM"
    )

    print(
        f"Scenario: {scenario_name}"
    )

    print("-" * 70)

    decision_interval = int(
        cfg["meta"]["decision_interval"]
    )

    if decision_interval != 15:

        raise ValueError(
            "The trained Meta-SAC uses a "
            "15-second decision interval, "
            f"but config contains "
            f"{decision_interval}."
        )

    episode_seconds = int(
        cfg["sumo"]["episode_seconds"]
    )

    if (
        episode_seconds
        % decision_interval
        != 0
    ):

        raise ValueError(
            "Episode duration must be divisible "
            "by the Meta-SAC decision interval."
        )

    decisions_per_episode = (
        episode_seconds
        // decision_interval
    )

    selection_counts = {
        0: 0,
        1: 0,
        2: 0,
        3: 0,
    }

    episode_returns = []
    episode_waiting = []
    episode_queue = []
    episode_throughput = []

    for episode in range(
        episodes
    ):

        print()
        print(
            f"Starting HATCS episode "
            f"{episode + 1}/{episodes}"
        )

        env = SumoTrafficEnv(
            cfg,
            gui=False,
        )

        state, reset_info = env.reset(
            seed=cfg["seed"] + episode
        )

        state = np.asarray(
            state,
            dtype=np.float32,
        )

        history = [
            state.copy()
        ]

        done = False

        total_reward = 0.0
        total_waiting = 0.0
        total_queue = 0.0
        final_throughput = 0.0

        decisions = 0
        steps = 0

        while not done:

            # =========================================================
            # Build the same 86-D state used during training.
            # =========================================================

            meta_state = build_meta_state(
                state=state,
                history=history,
                lstm=lstm,
                H=int(
                    cfg["features"][
                        "history_length"
                    ]
                ),
                F=horizon,
                dim=int(
                    cfg["features"][
                        "input_size"
                    ]
                ),
                x_mean=x_mean,
                x_std=x_std,
                y_mean=y_mean,
                y_std=y_std,
            )

            # =========================================================
            # Meta-SAC selects controller.
            # =========================================================

            controller_id = int(
                meta.act(
                    meta_state,
                    deterministic=True,
                )
            )

            if controller_id not in (
                0,
                1,
                2,
                3,
            ):

                raise ValueError(
                    "Meta-SAC returned invalid "
                    f"controller ID: "
                    f"{controller_id}"
                )

            controller_name = (
                CONTROLLER_NAMES[
                    controller_id
                ]
            )

            selection_counts[
                controller_id
            ] += 1

            decisions += 1

            # =========================================================
            # Selected controller operates for 15 SUMO steps.
            # =========================================================

            interval_reward = 0.0
            interval_steps = 0

            for _ in range(
                decision_interval
            ):

                if done:
                    break

                rule_obs = (
                    env.rule_view()
                )

                target_stage = manager.act(
                    controller_id,
                    rule_obs,
                    state,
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

                reward = float(
                    reward
                )

                interval_reward += reward
                total_reward += reward

                total_waiting += float(
                    info.get(
                        "waiting",
                        0.0,
                    )
                )

                total_queue += float(
                    info.get(
                        "queue",
                        0.0,
                    )
                )

                final_throughput = float(
                    info.get(
                        "throughput",
                        final_throughput,
                    )
                )

                state = np.asarray(
                    next_state,
                    dtype=np.float32,
                )

                history.append(
                    state.copy()
                )

                steps += 1
                interval_steps += 1

            print(
                f"episode={episode + 1:02d} "
                f"decision={decisions:03d} "
                f"controller={controller_name:12s} "
                f"steps={interval_steps:02d} "
                f"interval_reward="
                f"{interval_reward:9.3f} "
                f"time={steps:04d}"
            )

        env.close()

        if decisions != decisions_per_episode:

            raise RuntimeError(
                f"Episode {episode + 1} produced "
                f"{decisions} Meta-SAC decisions. "
                f"Expected "
                f"{decisions_per_episode}."
            )

        episode_returns.append(
            total_reward
        )

        episode_waiting.append(
            total_waiting
        )

        episode_queue.append(
            total_queue
        )

        episode_throughput.append(
            final_throughput
        )

        print()
        print(
            f"Episode {episode + 1} complete"
        )

        print(
            f"  return         = "
            f"{total_reward:.3f}"
        )

        print(
            f"  waiting        = "
            f"{total_waiting:.1f}"
        )

        print(
            f"  queue          = "
            f"{total_queue:.1f}"
        )

        print(
            f"  throughput     = "
            f"{final_throughput:.1f}"
        )

        print(
            f"  meta decisions = "
            f"{decisions}"
        )

    total_selections = sum(
        selection_counts.values()
    )

    expected_selections = (
        episodes
        * decisions_per_episode
    )

    if total_selections != (
        expected_selections
    ):

        raise RuntimeError(
            "Invalid total number of "
            "controller selections. "
            f"Expected {expected_selections}, "
            f"got {total_selections}."
        )

    return {
        "controller": "HATCS-LSTM",

        "waiting": float(
            np.mean(
                episode_waiting
            )
        ),

        "queue": float(
            np.mean(
                episode_queue
            )
        ),

        "throughput": float(
            np.mean(
                episode_throughput
            )
        ),

        "reward": float(
            np.mean(
                episode_returns
            )
        ),

        "fixed_sel": selection_counts[0],
        "webster_sel": selection_counts[1],
        "sotl_sel": selection_counts[2],
        "sac_sel": selection_counts[3],
    }


# =====================================================================
# SAVE RESULTS
# =====================================================================

def save_results(
    results,
    output_file,
):

    fieldnames = [
        "scenario",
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

    with open(
        output_file,
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for row in results:

            writer.writerow(
                {
                    field: row.get(
                        field,
                        0,
                    )
                    for field in fieldnames
                }
            )


# =====================================================================
# PRINT RESULTS
# =====================================================================

def print_results(
    all_results,
):

    print()
    print()
    print("=" * 110)
    print(
        "MULTI-SCENARIO RESULTS"
    )
    print("=" * 110)

    print(
        f"{'Scenario':15s}"
        f"{'Controller':15s}"
        f"{'Waiting':>14s}"
        f"{'Queue':>14s}"
        f"{'Throughput':>16s}"
        f"{'Reward':>14s}"
    )

    print("-" * 110)

    for row in all_results:

        print(
            f"{row['scenario']:15s}"
            f"{row['controller']:15s}"
            f"{row['waiting']:14.1f}"
            f"{row['queue']:14.1f}"
            f"{row['throughput']:16.1f}"
            f"{row['reward']:14.3f}"
        )

    print("-" * 110)


# =====================================================================
# PRINT HATCS SELECTION DISTRIBUTION
# =====================================================================

def print_hatcs_selection_distribution(
    all_results,
    expected_hatsc_selections,
):

    print()
    print(
        "HATCS-LSTM CONTROLLER SELECTIONS"
    )

    print("-" * 80)

    for row in all_results:

        if (
            row["controller"]
            != "HATCS-LSTM"
        ):
            continue

        total = (
            row["fixed_sel"]
            + row["webster_sel"]
            + row["sotl_sel"]
            + row["sac_sel"]
        )

        print()
        print(
            f"Scenario: "
            f"{row['scenario']}"
        )

        print(
            f"  Fixed-Time : "
            f"{row['fixed_sel']:4d}"
        )

        print(
            f"  Webster    : "
            f"{row['webster_sel']:4d}"
        )

        print(
            f"  SOTL       : "
            f"{row['sotl_sel']:4d}"
        )

        print(
            f"  SAC Expert : "
            f"{row['sac_sel']:4d}"
        )

        print(
            f"  TOTAL      : "
            f"{total:4d}"
        )

        if total != (
            expected_hatsc_selections
        ):

            raise RuntimeError(
                f"Invalid selection count for "
                f"{row['scenario']}: "
                f"{total}. "
                f"Expected "
                f"{expected_hatsc_selections}."
            )


# =====================================================================
# CHECKPOINT VALIDATION
# =====================================================================

def validate_baseline_checkpoint():

    if not SAC_CHECKPOINT.exists():

        raise FileNotFoundError(
            "SAC Expert checkpoint not found:\n"
            f"{SAC_CHECKPOINT}"
        )


def validate_full_checkpoints():

    checkpoints = {
        "LSTM": LSTM_CHECKPOINT,
        "Meta-SAC": META_CHECKPOINT,
        "SAC Expert": SAC_CHECKPOINT,
    }

    for name, path in checkpoints.items():

        if not path.exists():

            raise FileNotFoundError(
                f"{name} checkpoint not found:\n"
                f"{path}"
            )


# =====================================================================
# RUN BASELINE-ONLY EVALUATION
# =====================================================================

def run_baselines_only(
    cfg,
    episodes,
):

    print()
    print("=" * 80)
    print(
        "BASELINE-ONLY MULTI-SCENARIO EVALUATION"
    )
    print("=" * 80)

    print()
    print(
        "Meta-SAC checkpoint will NOT be loaded."
    )

    print(
        "LSTM checkpoint will NOT be loaded."
    )

    print()

    # ---------------------------------------------------------------
    # Only SAC Expert checkpoint is required.
    # ---------------------------------------------------------------

    validate_baseline_checkpoint()

    # ---------------------------------------------------------------
    # ControllerManager is still required because SAC Expert
    # needs its trained checkpoint.
    # ---------------------------------------------------------------

    manager = ControllerManager(
        cfg,
        sac_state_dim=14,
        device="cpu",
    )

    manager.load_sac_expert(
        SAC_CHECKPOINT
    )

    print()
    print("=" * 70)
    print("BASELINE CONTROLLERS READY")
    print("=" * 70)

    all_results = []

    # ---------------------------------------------------------------
    # Run every traffic scenario.
    # ---------------------------------------------------------------

    for (
        scenario_name,
        demand,
    ) in SCENARIOS.items():

        print()
        print()
        print("#" * 80)

        print(
            f"SCENARIO: "
            f"{scenario_name.upper()}"
        )

        print("#" * 80)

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
            f"  East  -> West  : "
            f"{demand['east']} veh/h"
        )

        print(
            f"  West  -> East  : "
            f"{demand['west']} veh/h"
        )

        # -----------------------------------------------------------
        # Generate scenario.
        # -----------------------------------------------------------

        generate_scenario(
            scenario_name
        )

        # -----------------------------------------------------------
        # Evaluate all four controllers.
        # -----------------------------------------------------------

        for controller_id in (
            0,
            1,
            2,
            3,
        ):

            result = (
                run_single_controller(
                    cfg=cfg,
                    controller_id=controller_id,
                    manager=manager,
                    episodes=episodes,
                    scenario_name=scenario_name,
                )
            )

            result[
                "scenario"
            ] = scenario_name

            all_results.append(
                result
            )

    # ---------------------------------------------------------------
    # Save baseline results separately.
    # ---------------------------------------------------------------

    save_results(
        all_results,
        BASELINE_RESULTS_FILE,
    )

    # ---------------------------------------------------------------
    # Print results.
    # ---------------------------------------------------------------

    print_results(
        all_results
    )

    print()
    print("=" * 110)
    print(
        "BASELINE EVALUATION COMPLETE"
    )
    print("=" * 110)

    print()
    print(
        "Results saved to:"
    )

    print(
        BASELINE_RESULTS_FILE
    )


# =====================================================================
# RUN FULL HATCS EVALUATION
# =====================================================================

def run_full_evaluation(
    cfg,
    episodes,
):

    print()
    print("=" * 80)
    print(
        "MULTI-SCENARIO HATCS-LSTM EVALUATION"
    )
    print("=" * 80)

    episode_seconds = int(
        cfg["sumo"]["episode_seconds"]
    )

    decision_interval = int(
        cfg["meta"]["decision_interval"]
    )

    print()
    print(
        f"Episodes per controller : "
        f"{episodes}"
    )

    print(
        f"Episode duration        : "
        f"{episode_seconds} seconds"
    )

    print(
        f"Meta decision interval  : "
        f"{decision_interval} seconds"
    )

    # ---------------------------------------------------------------
    # Experiment validation.
    # ---------------------------------------------------------------

    if (
        episode_seconds
        % decision_interval
        != 0
    ):

        raise ValueError(
            "Episode duration must be exactly "
            "divisible by the Meta-SAC decision "
            "interval."
        )

    decisions_per_episode = (
        episode_seconds
        // decision_interval
    )

    expected_hatsc_selections = (
        episodes
        * decisions_per_episode
    )

    print(
        f"Meta decisions / episode: "
        f"{decisions_per_episode}"
    )

    print(
        f"Expected HATCS selections: "
        f"{expected_hatsc_selections}"
    )

    # ---------------------------------------------------------------
    # Full evaluation requires all checkpoints.
    # ---------------------------------------------------------------

    validate_full_checkpoints()

    # ---------------------------------------------------------------
    # Load LSTM.
    # ---------------------------------------------------------------

    (
        lstm,
        x_mean,
        x_std,
        y_mean,
        y_std,
        horizon,
    ) = load_lstm(
        cfg
    )

    # ---------------------------------------------------------------
    # Load Meta-SAC.
    # ---------------------------------------------------------------

    meta = load_meta_sac(
        cfg
    )

    # ---------------------------------------------------------------
    # Controller manager.
    # ---------------------------------------------------------------

    manager = ControllerManager(
        cfg,
        sac_state_dim=14,
        device="cpu",
    )

    manager.load_sac_expert(
        SAC_CHECKPOINT
    )

    print()
    print("=" * 70)
    print("MODELS READY")
    print("=" * 70)

    all_results = []

    # ---------------------------------------------------------------
    # Scenario loop.
    # ---------------------------------------------------------------

    for (
        scenario_name,
        demand,
    ) in SCENARIOS.items():

        print()
        print()
        print("#" * 80)

        print(
            f"SCENARIO: "
            f"{scenario_name.upper()}"
        )

        print("#" * 80)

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
            f"  East  -> West  : "
            f"{demand['east']} veh/h"
        )

        print(
            f"  West  -> East  : "
            f"{demand['west']} veh/h"
        )

        # -----------------------------------------------------------
        # Generate scenario.
        # -----------------------------------------------------------

        generate_scenario(
            scenario_name
        )

        # -----------------------------------------------------------
        # Baseline controllers.
        # -----------------------------------------------------------

        for controller_id in (
            0,
            1,
            2,
            3,
        ):

            result = (
                run_single_controller(
                    cfg=cfg,
                    controller_id=controller_id,
                    manager=manager,
                    episodes=episodes,
                    scenario_name=scenario_name,
                )
            )

            result[
                "scenario"
            ] = scenario_name

            all_results.append(
                result
            )

        # -----------------------------------------------------------
        # Complete HATCS-LSTM.
        # -----------------------------------------------------------

        result = run_hatcs(
            cfg=cfg,
            manager=manager,
            meta=meta,
            lstm=lstm,
            x_mean=x_mean,
            x_std=x_std,
            y_mean=y_mean,
            y_std=y_std,
            horizon=horizon,
            episodes=episodes,
            scenario_name=scenario_name,
        )

        result[
            "scenario"
        ] = scenario_name

        all_results.append(
            result
        )

    # ---------------------------------------------------------------
    # Save complete results.
    # ---------------------------------------------------------------

    save_results(
        all_results,
        RESULTS_FILE,
    )

    # ---------------------------------------------------------------
    # Print complete results.
    # ---------------------------------------------------------------

    print_results(
        all_results
    )

    # ---------------------------------------------------------------
    # HATCS selection distribution.
    # ---------------------------------------------------------------

    print_hatcs_selection_distribution(
        all_results,
        expected_hatsc_selections,
    )

    print()
    print("=" * 110)
    print(
        "MULTI-SCENARIO EVALUATION COMPLETE"
    )
    print("=" * 110)

    print()
    print(
        "Results saved to:"
    )

    print(
        RESULTS_FILE
    )


# =====================================================================
# MAIN
# =====================================================================

def main():

    args = parse_args()

    # ---------------------------------------------------------------
    # Load configuration.
    # ---------------------------------------------------------------

    cfg = load_config()

    episodes = int(
        cfg["evaluation"]["episodes"]
    )

    # ---------------------------------------------------------------
    # BASELINES-ONLY MODE
    #
    # IMPORTANT:
    #
    # This branch happens BEFORE any LSTM or Meta-SAC loading.
    # Therefore meta_sac.pt and traffic_lstm.pt are not required.
    # ---------------------------------------------------------------

    if args.baselines_only:

        run_baselines_only(
            cfg=cfg,
            episodes=episodes,
        )

        return

    # ---------------------------------------------------------------
    # NORMAL FULL EVALUATION
    # ---------------------------------------------------------------

    run_full_evaluation(
        cfg=cfg,
        episodes=episodes,
    )


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":
    main()