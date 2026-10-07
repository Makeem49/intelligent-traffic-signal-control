from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class SumoTrafficEnv(gym.Env):
    """Robust single-intersection SUMO environment.

    Action 0 = North/South green.
    Action 1 = East/West green.

    SUMO phases:
        0 = North/South green
        1 = North/South yellow
        2 = East/West green
        3 = East/West yellow

    The environment advances SUMO exactly one simulation step per
    ``step()`` call. Yellow transitions are handled internally.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, cfg: dict[str, Any], gui: bool = False):
        super().__init__()

        self.cfg = cfg
        self.gui = gui

        sumo_cfg = cfg["sumo"]
        int_cfg = cfg["intersection"]

        # --------------------------------------------------------------
        # Project root
        # --------------------------------------------------------------
        # env/sumo_env.py -> project_root/env/sumo_env.py
        self.project_root = Path(__file__).resolve().parents[1]

        # --------------------------------------------------------------
        # SUMO configuration
        # --------------------------------------------------------------
        self.binary = (
            sumo_cfg["gui_binary"]
            if gui
            else sumo_cfg["binary"]
        )

        self.net_file = self._resolve_path(
            sumo_cfg["net_file"]
        )

        self.route_file = self._resolve_path(
            sumo_cfg["route_file"]
        )

        self.step_len = float(
            sumo_cfg.get("step_length", 1.0)
        )

        self.episode_seconds = float(
            sumo_cfg.get("episode_seconds", 900)
        )

        self.max_steps = int(
            round(self.episode_seconds / self.step_len)
        )

        self.min_green = float(
            sumo_cfg.get("min_green", 10.0)
        )

        self.max_green = float(
            sumo_cfg.get("max_green", 60.0)
        )

        self.yellow = float(
            sumo_cfg.get("yellow_time", 3.0)
        )

        # --------------------------------------------------------------
        # Intersection configuration
        # --------------------------------------------------------------
        self.tls = int_cfg["tls_id"]

        self.lanes = list(
            int_cfg["incoming_lanes"]
        )

        self.lane_length = float(
            int_cfg.get("lane_length", 500.0)
        )

        # --------------------------------------------------------------
        # Gym spaces
        # --------------------------------------------------------------
        #
        # 4 queue values
        # 4 waiting-time values
        # 4 occupancy values
        # 1 current stage
        # 1 normalised stage elapsed time
        #
        # Total = 14
        #
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(14,),
            dtype=np.float32,
        )

        # 0 = NS
        # 1 = EW
        self.action_space = spaces.Discrete(2)

        # --------------------------------------------------------------
        # Runtime state
        # --------------------------------------------------------------
        self.traci = None

        self.step_count = 0
        self.sim_time = 0.0
        self.total_arrived = 0

        self.stage = 0
        self.stage_elapsed = 0.0

        self.in_yellow = False
        self.yellow_remaining = 0.0

        self.pending_stage: int | None = None

        self._running = False

        # Cumulative number of vehicles that have completed
        # their routes during this episode.
        self.total_arrived = 0

    # ==================================================================
    # Path handling
    # ==================================================================

    def _resolve_path(self, path_value: str | Path) -> Path:
        """Resolve a configuration path relative to the project root."""

        path = Path(path_value)

        if path.is_absolute():
            return path

        return self.project_root / path

    # ==================================================================
    # TraCI lifecycle
    # ==================================================================

    def _close_connection(self) -> None:
        """Safely close the current TraCI connection."""

        if self.traci is not None:
            try:
                self.traci.close()
            except Exception:
                pass

        self.traci = None
        self._running = False

    def _start(self) -> None:
        """Start a fresh SUMO/TraCI connection."""

        # Prevent:
        #
        # Connection 'default' is already active
        #
        self._close_connection()

        import traci

        # --------------------------------------------------------------
        # Check SUMO files
        # --------------------------------------------------------------

        if not self.net_file.exists():
            raise FileNotFoundError(
                f"SUMO network not found: {self.net_file}"
            )

        if not self.route_file.exists():
            raise FileNotFoundError(
                f"SUMO route file not found: {self.route_file}"
            )

        # --------------------------------------------------------------
        # SUMO_HOME
        # --------------------------------------------------------------
        #
        # We do NOT pass env=... to traci.start().
        #
        # Your installed TraCI version does not support:
        #
        #     traci.start(command, env=env)
        #
        # Instead, we update the current Python process environment.
        # --------------------------------------------------------------

        sumo_home = os.environ.get("SUMO_HOME")

        if sumo_home:
            os.environ["SUMO_HOME"] = sumo_home

        # --------------------------------------------------------------
        # SUMO command
        # --------------------------------------------------------------

        command = [
            self.binary,
            "-n",
            str(self.net_file),
            "-r",
            str(self.route_file),
            "--step-length",
            str(self.step_len),
            "--no-warnings",
        ]

        # --------------------------------------------------------------
        # Start TraCI
        # --------------------------------------------------------------
        #
        # IMPORTANT:
        # Do NOT use env=env here.
        # --------------------------------------------------------------

        traci.start(command)

        self.traci = traci
        self._running = True

    def close(self) -> None:
        """Close SUMO."""

        self._close_connection()

    # ==================================================================
    # Traffic-light control
    # ==================================================================

    def _set_green(self, stage: int) -> None:
        """Set the requested green phase."""

        stage = int(stage)

        if stage == 0:
            phase = 0
        else:
            phase = 2

        self.traci.trafficlight.setPhase(
            self.tls,
            phase,
        )

        # The network's static program ends each green after 30 s and
        # would advance to yellow/the other green on its own, leaving
        # self.stage out of sync with the real signal. Hold the green
        # until this environment requests a change (max-green is
        # enforced in step()).
        self.traci.trafficlight.setPhaseDuration(
            self.tls,
            self.episode_seconds,
        )

    def _set_yellow(self) -> None:
        """Set the yellow phase for the current green stage."""

        if self.stage == 0:
            phase = 1
        else:
            phase = 3

        self.traci.trafficlight.setPhase(
            self.tls,
            phase,
        )

    def _request_stage(self, desired: int) -> None:
        """Request a change to the desired traffic-light stage."""

        desired = int(desired)

        if desired not in (0, 1):
            raise ValueError(
                "Action must be 0 (NS) or 1 (EW)"
            )

        # If we are already transitioning, remember the newest request.
        if self.in_yellow:
            self.pending_stage = desired
            return

        # No need to switch if already on the requested stage.
        if desired == self.stage:
            return

        # Do not allow switching before minimum green.
        if self.stage_elapsed < self.min_green:
            return

        # Start yellow transition.
        self.pending_stage = desired
        self.in_yellow = True
        self.yellow_remaining = self.yellow

        self._set_yellow()
        self.traci.trafficlight.setPhaseDuration(
        self.tls,
        self.yellow,
        )

    def _finish_yellow_if_needed(self) -> None:
        """Complete a yellow transition when its time expires."""

        if not self.in_yellow:
            return

        self.yellow_remaining = max(
            0.0,
            self.yellow_remaining - self.step_len,
        )

        if self.yellow_remaining <= 1e-9:

            # Switch to requested stage.
            self.stage = int(
                self.pending_stage
                if self.pending_stage is not None
                else self.stage
            )

            self.pending_stage = None

            self.in_yellow = False
            self.stage_elapsed = 0.0

            self._set_green(self.stage)

    # ==================================================================
    # Traffic features
    # ==================================================================

    def _raw_features(
        self,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """Read raw lane-level traffic features from SUMO."""

        queues = []
        waiting = []
        occupancy = []
        vehicles = []

        for lane in self.lanes:

            queues.append(
                float(
                    self.traci.lane.getLastStepHaltingNumber(
                        lane
                    )
                )
            )

            waiting.append(
                float(
                    self.traci.lane.getWaitingTime(
                        lane
                    )
                )
            )

            occupancy.append(
                float(
                    self.traci.lane.getLastStepOccupancy(
                        lane
                    )
                )
            )

            vehicles.append(
                float(
                    self.traci.lane.getLastStepVehicleNumber(
                        lane
                    )
                )
            )

        return (
            np.asarray(queues, dtype=np.float32),
            np.asarray(waiting, dtype=np.float32),
            np.asarray(occupancy, dtype=np.float32),
            np.asarray(vehicles, dtype=np.float32),
        )

    def _obs(self) -> np.ndarray:
        """Construct the 14-dimensional learning observation."""

        queues, waiting, occupancy, _ = self._raw_features()

        # --------------------------------------------------------------
        # Normalisation
        # --------------------------------------------------------------

        queue_norm = np.clip(
            queues / 30.0,
            0.0,
            5.0,
        )

        waiting_norm = np.clip(
            waiting / 300.0,
            0.0,
            10.0,
        )

        occupancy_norm = np.clip(
            occupancy / 100.0,
            0.0,
            1.0,
        )

        stage = np.array(
            [float(self.stage)],
            dtype=np.float32,
        )

        elapsed = np.array(
            [
                min(
                    self.stage_elapsed / self.max_green,
                    1.0,
                )
            ],
            dtype=np.float32,
        )

        observation = np.concatenate(
            [
                queue_norm,
                waiting_norm,
                occupancy_norm,
                stage,
                elapsed,
            ]
        )

        return observation.astype(np.float32)

    # ==================================================================
    # Reward
    # ==================================================================

    def _reward(self) -> float:
        """Calculate the traffic-control reward."""

        queues, waiting, _, _ = self._raw_features()

        reward = (
            -0.50 * float(queues.sum())
            -0.02 * float(waiting.sum())
        )

        return float(reward)

    # ==================================================================
    # Rule-controller interface
    # ==================================================================

    def rule_view(self) -> dict[str, Any]:
        """Return traffic information used by rule controllers."""

        queues, waiting, occupancy, vehicles = (
            self._raw_features()
        )

        ns_queue = float(
            queues[0] + queues[1]
        )

        ew_queue = float(
            queues[2] + queues[3]
        )

        return {
            "queues": queues.astype(np.float32),

            "waiting": waiting.astype(np.float32),

            "occupancy": occupancy.astype(np.float32),

            "vehicles": vehicles.astype(np.float32),

            # Used as a simple arrival proxy in the current
            # controller implementation.
            "arrivals": vehicles.astype(np.float32),

            "ns_queue": ns_queue,

            "ew_queue": ew_queue,

            "phase": int(self.stage),

            "phase_time": float(
                self.stage_elapsed
            ),

            "episode_time": float(
                self.sim_time
            ),

            "in_yellow": bool(
                self.in_yellow
            ),

            "min_green": float(
                self.min_green
            ),

            "max_green": float(
                self.max_green
            ),
        }

    # ==================================================================
    # Gymnasium API
    # ==================================================================

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ):
        """Reset the SUMO simulation."""

        super().reset(seed=seed)

        # Always start from a completely clean connection.
        self._close_connection()

        self._start()

        # Reset environment state.
        self.step_count = 0
        self.sim_time = 0.0
        self.total_arrived = 0

        self.stage = 0
        self.stage_elapsed = 0.0

        self.in_yellow = False
        self.yellow_remaining = 0.0
        self.pending_stage = None

        # Start with North/South green.
        self._set_green(0)

        observation = self._obs()

        info = {
            "stage": self.stage,
            "episode_time": self.sim_time,
        }

        return observation, info

    def step(self, action: int):
        """Advance SUMO exactly one simulation step."""

        if not self._running or self.traci is None:
            raise RuntimeError(
                "SUMO is not running. "
                "Call reset() first."
            )

        desired = int(action)

        if desired not in (0, 1):
            raise ValueError(
                "Action must be 0 or 1"
            )

        # --------------------------------------------------------------
        # Request controller action
        # --------------------------------------------------------------

        self._request_stage(desired)

        # --------------------------------------------------------------
        # Maximum-green protection
        # --------------------------------------------------------------

        if (
            not self.in_yellow
            and self.stage_elapsed >= self.max_green
        ):
            self._request_stage(
                1 - self.stage
            )

        # --------------------------------------------------------------
        # Advance SUMO exactly once
        # --------------------------------------------------------------

        self.traci.simulationStep()

        # Count vehicles that completed their routes during this step.
        arrived_this_step = self.traci.simulation.getArrivedNumber()
        self.total_arrived += int(arrived_this_step)

        self.step_count += 1

        self.sim_time = (
            self.step_count * self.step_len
        )

        # --------------------------------------------------------------
        # Update yellow/stage timing
        # --------------------------------------------------------------

        if self.in_yellow:

            # Yellow consumes simulation time.
            self._finish_yellow_if_needed()

        else:

            self.stage_elapsed += self.step_len

        # --------------------------------------------------------------
        # Observation/reward
        # --------------------------------------------------------------

        observation = self._obs()

        reward = self._reward()

        # --------------------------------------------------------------
        # Episode termination
        # --------------------------------------------------------------

        sim_done = (
            self.traci.simulation.getMinExpectedNumber()
            == 0
        )

        time_done = (
            self.step_count >= self.max_steps
        )

        terminated = bool(sim_done)

        truncated = bool(
            time_done and not terminated
        )

        # --------------------------------------------------------------
        # Metrics
        # --------------------------------------------------------------

        queues, waiting, _, vehicles = (
            self._raw_features()
        )

        info = {
            "queue": float(
                queues.sum()
            ),

            "waiting": float(
                waiting.sum()
            ),

            # Cumulative number of vehicles that completed their routes.
            "throughput": float(
                self.total_arrived
            ),

            # Vehicles that completed their routes during this step only.
            "arrived_this_step": int(
                arrived_this_step
            ),

            "stage": int(
                self.stage
            ),

            "stage_time": float(
                self.stage_elapsed
            ),

            "yellow": float(
                self.yellow_remaining
                if self.in_yellow
                else 0.0
            ),

            "episode_time": float(
                self.sim_time
            ),
        }

        # --------------------------------------------------------------
        # Close SUMO when episode ends
        # --------------------------------------------------------------

        if terminated or truncated:
            self.close()

        return (
            observation,
            reward,
            terminated,
            truncated,
            info,
        )