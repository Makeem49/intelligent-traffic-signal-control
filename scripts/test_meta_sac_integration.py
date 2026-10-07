from __future__ import annotations

import sys
from pathlib import Path

# ------------------------------------------------------------
# Project root
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import numpy as np
import torch

from models.meta_sac import DiscreteSAC


# ============================================================
# Configuration
# ============================================================

STATE_DIM = 86
N_ACTIONS = 4

CONTROLLERS = {
    0: "Fixed-Time",
    1: "Webster",
    2: "SOTL",
    3: "SAC Expert",
}


# ============================================================
# Create Meta-SAC
# ============================================================

print("=" * 60)
print("META-SAC INFERENCE TEST")
print("=" * 60)

print()
print("Creating Meta-SAC...")

agent = DiscreteSAC(
    state_dim=STATE_DIM,
    n_actions=N_ACTIONS,
)

print("Meta-SAC created successfully.")


# ============================================================
# Create test state
# ============================================================

print()
print("=" * 60)
print("TEST STATE")
print("=" * 60)

state = np.random.randn(STATE_DIM).astype(np.float32)

print(f"State shape: {state.shape}")
print(f"Expected   : ({STATE_DIM},)")


if state.shape != (STATE_DIM,):
    raise RuntimeError(
        f"Wrong state shape: {state.shape}"
    )

print("PASS: State dimension is correct.")


# ============================================================
# Actor probabilities
# ============================================================

print()
print("=" * 60)
print("META-SAC ACTION PROBABILITIES")
print("=" * 60)

with torch.no_grad():
    probabilities = agent.probs(state)

probabilities = probabilities.cpu().numpy()

print()

for action, probability in enumerate(probabilities):
    print(
        f"{action} -> "
        f"{CONTROLLERS[action]:<12} "
        f"{probability:.6f}"
    )


# ============================================================
# Validate probabilities
# ============================================================

print()

if probabilities.shape != (N_ACTIONS,):
    raise RuntimeError(
        f"Wrong probability shape: {probabilities.shape}"
    )

if not np.all(np.isfinite(probabilities)):
    raise RuntimeError(
        "NaN or Inf detected in probabilities."
    )

if np.any(probabilities < 0.0):
    raise RuntimeError(
        "Negative probability detected."
    )

probability_sum = probabilities.sum()

print(f"Probability sum: {probability_sum:.6f}")

if not np.isclose(probability_sum, 1.0, atol=1e-5):
    raise RuntimeError(
        f"Probabilities do not sum to 1: {probability_sum}"
    )

print("PASS: Four valid probabilities produced.")
print("PASS: Probabilities sum to 1.")


# ============================================================
# Deterministic action
# ============================================================

print()
print("=" * 60)
print("DETERMINISTIC ACTION")
print("=" * 60)

det_action = agent.act(
    state,
    deterministic=True,
)

print(
    f"Selected action: {det_action} "
    f"({CONTROLLERS[det_action]})"
)

expected_action = int(np.argmax(probabilities))

print(
    f"Expected action : {expected_action} "
    f"({CONTROLLERS[expected_action]})"
)

if det_action != expected_action:
    raise RuntimeError(
        "Deterministic action does not match "
        "highest-probability action."
    )

print("PASS: Deterministic action is correct.")


# ============================================================
# Stochastic actions
# ============================================================

print()
print("=" * 60)
print("STOCHASTIC ACTION SAMPLING")
print("=" * 60)

samples = []

for _ in range(20):
    action = agent.act(
        state,
        deterministic=False,
    )

    samples.append(action)

    print(
        f"sample={len(samples):02d} "
        f"action={action} "
        f"controller={CONTROLLERS[action]}"
    )


# ============================================================
# Validate sampled actions
# ============================================================

if not all(
    action in CONTROLLERS
    for action in samples
):
    raise RuntimeError(
        "Invalid action produced."
    )

print()
print("PASS: All sampled actions are valid.")


# ============================================================
# Final result
# ============================================================

print()
print("=" * 60)
print("META-SAC INFERENCE TEST COMPLETE")
print("=" * 60)

print()
print("PASS: 86-D state accepted.")
print("PASS: Actor produced 4 controller probabilities.")
print("PASS: Probabilities are valid.")
print("PASS: Deterministic controller selection works.")
print("PASS: Stochastic controller selection works.")