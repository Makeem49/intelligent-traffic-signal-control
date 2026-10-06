from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class Actor(nn.Module):
    """Scalar-action Gaussian policy; action is squashed to [-1, 1]."""
    def __init__(self, state_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 2),
        )

    def forward(self, x):
        mu, log_std = self.net(x).chunk(2, dim=-1)
        return mu, log_std.clamp(-5.0, 2.0)

    def sample(self, x):
        mu, log_std = self(x)
        dist = torch.distributions.Normal(mu, log_std.exp())
        z = dist.rsample()
        action = torch.tanh(z)
        log_prob = dist.log_prob(z) - torch.log(1 - action.pow(2) + 1e-6)
        return action, log_prob.sum(dim=-1, keepdim=True)


class QNet(nn.Module):
    def __init__(self, state_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + 1, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, state, action):
        return self.net(torch.cat([state, action], dim=-1))


class SACExpert:
    """Continuous SAC expert whose scalar action selects one of two phases."""
    name = "sac"

    def __init__(self, state_dim, lr=3e-4, gamma=.99, tau=.005, alpha=.2, device="cpu"):
        self.dev = torch.device(device)
        self.gamma, self.tau, self.alpha = gamma, tau, alpha
        self.actor = Actor(state_dim).to(self.dev)
        self.q1 = QNet(state_dim).to(self.dev)
        self.q2 = QNet(state_dim).to(self.dev)
        self.tq1 = QNet(state_dim).to(self.dev)
        self.tq2 = QNet(state_dim).to(self.dev)
        self.tq1.load_state_dict(self.q1.state_dict())
        self.tq2.load_state_dict(self.q2.state_dict())
        self.oa = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.o1 = torch.optim.Adam(self.q1.parameters(), lr=lr)
        self.o2 = torch.optim.Adam(self.q2.parameters(), lr=lr)

    def act(self, state, deterministic=True):
        x = torch.as_tensor(np.asarray(state), dtype=torch.float32, device=self.dev).unsqueeze(0)
        with torch.no_grad():
            mu, _ = self.actor(x)
            raw = torch.tanh(mu) if deterministic else self.actor.sample(x)[0]
        return 0 if float(raw[0, 0]) >= 0 else 1

    def sample_action(self, state):
        x = torch.as_tensor(np.asarray(state), dtype=torch.float32, device=self.dev).unsqueeze(0)
        a, _ = self.actor.sample(x)
        return float(a[0, 0].detach().cpu())

    def update(self, replay, batch_size):
        if len(replay) < batch_size:
            return None
        s, a, r, ns, d = replay.sample(batch_size)
        s = torch.as_tensor(s, dtype=torch.float32, device=self.dev)
        ns = torch.as_tensor(ns, dtype=torch.float32, device=self.dev)
        a = torch.as_tensor(a, dtype=torch.float32, device=self.dev).view(-1, 1)
        r = torch.as_tensor(r, dtype=torch.float32, device=self.dev).view(-1, 1)
        d = torch.as_tensor(d, dtype=torch.float32, device=self.dev).view(-1, 1)

        with torch.no_grad():
            na, nlogp = self.actor.sample(ns)
            tq = torch.minimum(self.tq1(ns, na), self.tq2(ns, na))
            target = r + self.gamma * (1 - d) * (tq - self.alpha * nlogp)

        l1 = ((self.q1(s, a) - target) ** 2).mean()
        l2 = ((self.q2(s, a) - target) ** 2).mean()
        self.o1.zero_grad(); l1.backward(); self.o1.step()
        self.o2.zero_grad(); l2.backward(); self.o2.step()

        na, logp = self.actor.sample(s)
        actor_loss = (self.alpha * logp - torch.minimum(self.q1(s, na), self.q2(s, na))).mean()
        self.oa.zero_grad(); actor_loss.backward(); self.oa.step()

        with torch.no_grad():
            for src, tgt in [(self.q1, self.tq1), (self.q2, self.tq2)]:
                for tp, p in zip(tgt.parameters(), src.parameters()):
                    tp.mul_(1 - self.tau).add_(self.tau * p)
        return float((l1 + l2).detach().cpu())

    def save(self, path):
        torch.save({"actor": self.actor.state_dict(), "q1": self.q1.state_dict(),
                    "q2": self.q2.state_dict(), "tq1": self.tq1.state_dict(),
                    "tq2": self.tq2.state_dict()}, path)

    def load(self, path):
        d = torch.load(path, map_location=self.dev)
        for key, module in [("actor", self.actor), ("q1", self.q1), ("q2", self.q2),
                            ("tq1", self.tq1), ("tq2", self.tq2)]:
            module.load_state_dict(d[key])
