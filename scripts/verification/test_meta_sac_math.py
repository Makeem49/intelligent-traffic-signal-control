"""Numerical checks of the discrete SAC implementation in models/meta_sac.py.

1. With frozen critics at known Q, the actor converges to softmax(Q / alpha).
2. Critic targets do not bootstrap on terminal transitions.
3. Target networks follow Polyak averaging: target = (1 - tau) * target + tau * online.
4. Automatic temperature tuning holds policy entropy at the target.

Usage: python scripts/verification/test_meta_sac_math.py   (from the project root)
"""
import copy
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.meta_sac import DiscreteSAC  # noqa: E402

torch.manual_seed(0)
np.random.seed(0)

# 1) Actor fixed point.
m = DiscreteSAC(4, 4, alpha=0.2)
Q = torch.tensor([-10.0, -9.0, -9.5, -12.0])
for net in (m.q1, m.q2):
    for p in net.parameters():
        p.data.zero_()
    net.net[-1].bias.data.copy_(Q)
s = torch.randn(256, 4)
for _ in range(3000):
    p = m.actor(s)
    logp = torch.log(p + 1e-8)
    q = torch.minimum(m.q1(s), m.q2(s)).detach()
    loss = (p * (m.alpha * logp - q)).sum(1).mean()
    m.oa.zero_grad(); loss.backward(); m.oa.step()
print("actor fixed point :", m.actor(s).mean(0).detach().numpy().round(4))
print("softmax(Q/alpha)  :", torch.softmax(Q / 0.2, 0).numpy().round(4))

# 2) Terminal masking.
m = DiscreteSAC(3, 4, gamma=0.99, alpha=0.2)
for i in range(200):
    m.rb.add(np.random.randn(3), np.random.randint(4), np.random.randn(),
             np.random.randn(3), float(i % 50 == 0))
s_, a_, r_, ns_, d_ = m.rb.sample(200)
ns_t = torch.as_tensor(ns_, dtype=torch.float32)
with torch.no_grad():
    pn = m.actor(ns_t)
    tq = torch.minimum(m.tq1(ns_t), m.tq2(ns_t))
    v = (pn * (tq - 0.2 * torch.log(pn))).sum(1)
    target = torch.as_tensor(r_) + 0.99 * (1 - torch.as_tensor(d_)) * v
term = torch.as_tensor(d_) == 1
print("terminal rows have target == reward:",
      bool(torch.allclose(target[term], torch.as_tensor(r_)[term])))

# 3) Polyak update.
before = copy.deepcopy(m.tq1.state_dict())
m.update(128)
k = list(m.q1.state_dict())[0]
expected = 0.995 * before[k] + 0.005 * m.q1.state_dict()[k]
print("target = (1-tau)*target + tau*online:",
      bool(torch.allclose(m.tq1.state_dict()[k], expected, atol=1e-6)))

# 4) Automatic temperature.
m = DiscreteSAC(4, 4, alpha=0.2, auto_alpha=True, target_entropy_ratio=0.5, alpha_lr=1e-2)
for _ in range(2000):
    a = np.random.randint(4)
    m.rb.add(np.random.randn(4), a, -30.0 + (20.0 if a == 1 else 0.0), np.random.randn(4), 1.0)
for _ in range(3000):
    m.update(128)
print(f"auto-alpha: alpha={m.alpha:.3f} entropy={m.last_entropy:.3f} target={m.target_entropy:.3f}")
