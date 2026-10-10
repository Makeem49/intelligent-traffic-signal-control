"""Audit 2: counterfactual (ground-truth) Q-values vs the learned critic.

Full SUMO episodes are exactly reproducible from a fresh start, so Q^pi(s_k, a)
is measured by replay: follow continuation controller `pi` for k decision
intervals, run controller `a` for interval k, then follow `pi` to the end.
(SUMO saveState/loadState was not reproducible here, so it is not used.)

Usage: python audit_counterfactual.py <project_root> <meta_ckpt> <cont_id> [stride] [scenarios]
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(sys.argv[1]).resolve()
META_CKPT = Path(sys.argv[2]).resolve()
CONT = int(sys.argv[3])
STRIDE = int(sys.argv[4]) if len(sys.argv) > 4 else 3
SCENARIOS = (tuple(sys.argv[5].split(",")) if len(sys.argv) > 5
             else ("balanced", "ns_heavy", "ew_heavy", "asymmetric"))
sys.path.insert(0, str(ROOT))

from env.sumo_env import SumoTrafficEnv  # noqa: E402
from controllers.controller_manager import ControllerManager  # noqa: E402
from models.lstm_predictor import TrafficLSTM  # noqa: E402
from models.meta_sac import DiscreteSAC  # noqa: E402
from scripts.train_meta import build_meta_state  # noqa: E402

NAMES = ("Fixed", "Webster", "SOTL", "SAC")
GAMMA = 0.99

cfg = yaml.safe_load(open(ROOT / "configs/config.yaml"))
interval = int(cfg["meta"]["decision_interval"])
manager = ControllerManager(cfg, sac_state_dim=14)
manager.load_sac_expert(ROOT / "checkpoints/sac_expert.pt")

ck = torch.load(ROOT / "checkpoints/traffic_lstm.pt", map_location="cpu", weights_only=False)
lstm = TrafficLSTM(input_size=14, output_size=12, hidden_size=cfg["lstm"]["hidden_size"],
                   num_layers=cfg["lstm"]["num_layers"], horizon=6, dropout=cfg["lstm"]["dropout"])
lstm.load_state_dict(ck["model_state_dict"]); lstm.eval()
norm = dict(x_mean=np.asarray(ck["x_mean"], np.float32), x_std=np.maximum(np.asarray(ck["x_std"], np.float32), 1e-8),
            y_mean=np.asarray(ck["y_mean"], np.float32), y_std=np.maximum(np.asarray(ck["y_std"], np.float32), 1e-8))

meta = DiscreteSAC(86, 4)
meta.load(META_CKPT)


def policy_action(ms):
    """Deterministic HATCS choice, as in evaluate_scenarios.py."""
    return meta.act(ms, deterministic=True)


def episode(deviate_at=None, deviate_to=None, collect=False):
    """Interval rewards for one episode, exactly as train_meta.py executes it.

    CONT == -1 continues with the trained HATCS policy (actor argmax)."""
    env = SumoTrafficEnv(cfg)
    state, _ = env.reset(seed=cfg["seed"])
    history = [state.copy()]
    rewards, meta_states, actions, done, k = [], [], [], False, 0
    while not done:
        ms = None
        if collect or CONT == -1:
            ms = build_meta_state(state=state, history=history, lstm=lstm,
                                  H=12, F=6, dim=14, **norm)
        if collect:
            meta_states.append(ms)
        cont = policy_action(ms) if CONT == -1 else CONT
        cid = deviate_to if k == deviate_at else cont
        actions.append(cont)
        total, steps = 0.0, 0
        while steps < interval and not done:
            target = manager.act(controller_id=cid, rule_obs=env.rule_view(), sac_state=state)
            state, r, term, trunc, _ = env.step(target)
            total += float(r); steps += 1
            history.append(state.copy())
            done = term or trunc
        rewards.append(total)
        k += 1
    env.close()
    return np.array(rewards), meta_states, actions


def rtg(rewards, k):
    return float(sum(GAMMA ** j * r for j, r in enumerate(rewards[k:])))


cont_name = "HATCS policy" if CONT == -1 else NAMES[CONT]
print(f"continuation policy = {cont_name}, checkpoint = {META_CKPT.name}, stride = {STRIDE}")
for scenario in SCENARIOS:
    subprocess.run([sys.executable, str(ROOT / "scripts/generate_sumo_network.py"),
                    "--scenario", scenario], check=True, capture_output=True)
    base, meta_states, base_actions = episode(collect=True)
    points = list(range(0, len(base), STRIDE))
    tq = np.zeros((len(points), 4)); cq = np.zeros((len(points), 4)); pr = np.zeros((len(points), 4))
    ref = np.zeros(len(points), dtype=int)  # continuation action at each point
    prefix_err = 0.0
    for i, k in enumerate(points):
        x = torch.as_tensor(meta_states[k])[None]
        with torch.no_grad():
            pr[i] = meta.actor(x)[0].numpy()
            cq[i] = torch.minimum(meta.q1(x), meta.q2(x))[0].numpy()
        ref[i] = base_actions[k]
        for a in range(4):
            if a == ref[i]:
                tq[i, a] = rtg(base, k)
                continue
            rew, _, _ = episode(deviate_at=k, deviate_to=a)
            prefix_err = max(prefix_err, float(np.abs(rew[:k] - base[:k]).max()) if k else 0.0)
            tq[i, a] = rtg(rew, k)

    best = tq.argmax(1)
    rows_idx = np.arange(len(points))
    adv_true = tq - tq[rows_idx, ref][:, None]
    adv_crit = cq - cq[rows_idx, ref][:, None]
    # Does the critic rank actions like the truth? Centre each state's
    # Q-values and correlate across all (state, action) pairs.
    ct = (tq - tq.mean(1, keepdims=True)).ravel(); cc = (cq - cq.mean(1, keepdims=True)).ravel()
    rank_corr = np.corrcoef(ct, cc)[0, 1] if ct.std() > 0 and cc.std() > 0 else float("nan")
    print(f"\n=== {scenario}  ({len(points)} decision points, replay prefix max error={prefix_err:.2e}) ===")
    print("true best controller at each point (one-interval deviation):",
          " ".join(f"{NAMES[a]}={int((best == a).sum())}" for a in range(4)))
    print(f"{'':10}{'true Q':>10}{'true adv':>10}{'adv>0 %':>9}{'critic Q':>10}{'critic adv':>11}{'policy p':>10}")
    for a in range(4):
        print(f"{NAMES[a]:<10}{tq[:, a].mean():10.2f}{adv_true[:, a].mean():10.2f}"
              f"{100 * (adv_true[:, a] > 1e-6).mean():9.1f}{cq[:, a].mean():10.2f}"
              f"{adv_crit[:, a].mean():11.2f}{pr[:, a].mean():10.3f}")
    gap_t = tq[:, 3] - tq[:, 1]; gap_c = cq[:, 3] - cq[:, 1]
    corr = np.corrcoef(gap_t, gap_c)[0, 1] if gap_t.std() > 0 and gap_c.std() > 0 else float("nan")
    print(f"SAC-minus-Webster Q gap: true mean={gap_t.mean():.2f} sd={gap_t.std():.2f} | "
          f"critic mean={gap_c.mean():.2f} sd={gap_c.std():.3f} | corr={corr:.2f}")
    print("per-point true SAC-minus-Webster gap:", " ".join(f"{g:.1f}" for g in gap_t))
    print(f"critic-vs-true correlation of within-state action values (all actions): {rank_corr:.2f}")
    print(f"critic's best action == true best action at {100 * np.mean(cq.argmax(1) == best):.0f}% of points; "
          f"policy action counts: " + " ".join(f"{NAMES[a]}={int((ref == a).sum())}" for a in range(4)))
    sys.stdout.flush()
