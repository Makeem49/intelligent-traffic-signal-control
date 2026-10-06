from __future__ import annotations

import numpy as np


class FixedTimeController:
    name = "fixed"

    def __init__(self, cycle: float = 60.0):
        self.cycle = float(cycle)
        self.stage_duration = self.cycle / 2.0

    def act(self, obs):
        t = float(obs.get("episode_time", 0.0))
        return 0 if (t % self.cycle) < self.stage_duration else 1


class WebsterController:
    """Demand-based Webster-style split controller for a two-phase junction.

    This implementation uses observed directional demand to allocate a cycle,
    with minimum/maximum green constraints. It is intentionally deterministic
    so it provides a reproducible classical baseline.
    """

    name = "webster"

    def __init__(self, min_green=10.0, max_green=60.0, lost_time=4.0, cycle=60.0):
        self.min_green = float(min_green)
        self.max_green = float(max_green)
        self.lost_time = float(lost_time)
        self.cycle = float(cycle)

    def act(self, obs):
        q = np.asarray(obs["queues"], dtype=float)
        ns = float(q[:2].sum())
        ew = float(q[2:].sum())
        current = int(obs["phase"])
        elapsed = float(obs["phase_time"])

        if elapsed < self.min_green:
            return current

        total = ns + ew
        if total <= 1e-9:
            return 1 - current if elapsed >= self.max_green else current

        effective_cycle = max(2 * self.min_green + self.lost_time, self.cycle)
        available = max(2 * self.min_green, effective_cycle - self.lost_time)
        ns_green = np.clip(available * ns / total, self.min_green, self.max_green)
        ew_green = np.clip(available - ns_green, self.min_green, self.max_green)

        target = float(ns_green if current == 0 else ew_green)
        if elapsed >= target:
            return 1 - current
        return current


class SOTLController:
    name = "sotl"

    def __init__(self, threshold=5.0, margin=2.0, min_green=10.0, max_green=60.0):
        self.threshold = float(threshold)
        self.margin = float(margin)
        self.min_green = float(min_green)
        self.max_green = float(max_green)

    def act(self, obs):
        q = np.asarray(obs["queues"], dtype=float)
        ns = float(q[:2].sum())
        ew = float(q[2:].sum())
        current = int(obs["phase"])
        elapsed = float(obs["phase_time"])

        if elapsed < self.min_green:
            return current
        if elapsed >= self.max_green:
            return 1 - current

        if max(ns, ew) < self.threshold:
            return current

        if current == 0 and ew > ns + self.margin:
            return 1
        if current == 1 and ns > ew + self.margin:
            return 0
        return current
