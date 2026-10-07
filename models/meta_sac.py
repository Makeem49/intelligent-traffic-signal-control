from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from utils.replay import ReplayBuffer


class CatActor(nn.Module):
    def __init__(self, state_dim, n_actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, n_actions),
        )

    def forward(self, state):
        return torch.softmax(self.net(state), dim=-1)


class CatQ(nn.Module):
    def __init__(self, state_dim, n_actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, n_actions),
        )

    def forward(self, state):
        return self.net(state)


class DiscreteSAC:
    """Discrete SAC for selecting fixed/Webster/SOTL/SAC."""
    def __init__(
        self,
        state_dim,
        n_actions,
        lr=3e-4,
        actor_lr=None,
        critic_lr=None,
        gamma=.99,
        tau=.005,
        alpha=.2,
        capacity=100000,
        device="cpu",
        auto_alpha=False,
        target_entropy_ratio=0.5,
        alpha_lr=None,
    ):
        self.dev = torch.device(device)
        self.gamma, self.tau, self.alpha = gamma, tau, alpha
        self.actor = CatActor(state_dim, n_actions).to(self.dev)
        self.q1 = CatQ(state_dim, n_actions).to(self.dev)
        self.q2 = CatQ(state_dim, n_actions).to(self.dev)
        self.tq1 = CatQ(state_dim, n_actions).to(self.dev)
        self.tq2 = CatQ(state_dim, n_actions).to(self.dev)
        self.tq1.load_state_dict(self.q1.state_dict())
        self.tq2.load_state_dict(self.q2.state_dict())
        # `lr` is retained for backwards compatibility with older
        # checkpoints/scripts. New code can configure actor and critic
        # learning rates independently.
        actor_lr = lr if actor_lr is None else actor_lr
        critic_lr = lr if critic_lr is None else critic_lr

        self.oa = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.o1 = torch.optim.Adam(self.q1.parameters(), lr=critic_lr)
        self.o2 = torch.optim.Adam(self.q2.parameters(), lr=critic_lr)
        self.rb = ReplayBuffer(capacity)

        # Automatic temperature tuning (Haarnoja et al., 2018; discrete
        # form: Christodoulou, 2019). A fixed alpha only has meaning
        # relative to the reward scale; with interval rewards of order
        # -10 to -60, alpha=0.2 makes the policy effectively greedy on an
        # untrained critic. Tuning alpha to a target entropy keeps the
        # policy exploring until the critic separates the controllers.
        self.auto_alpha = bool(auto_alpha)
        self.target_entropy = float(target_entropy_ratio) * float(np.log(n_actions))
        self.log_alpha = torch.tensor(
            float(np.log(alpha)), device=self.dev, requires_grad=self.auto_alpha
        )
        if self.auto_alpha:
            self.o_alpha = torch.optim.Adam(
                [self.log_alpha], lr=actor_lr if alpha_lr is None else alpha_lr
            )
        self.last_entropy = None

    def probs(self, state):
        x = torch.as_tensor(state, dtype=torch.float32, device=self.dev)
        return self.actor(x)

    def act(self, state, deterministic=False):
        with torch.no_grad():
            p = self.probs(np.asarray(state)[None])[0]
        if deterministic:
            return int(torch.argmax(p).item())
        return int(torch.distributions.Categorical(probs=p).sample().item())

    def update(self, batch=128):
        if len(self.rb) < batch:
            return None
        s, a, r, ns, d = self.rb.sample(batch)
        s = torch.as_tensor(s, dtype=torch.float32, device=self.dev)
        ns = torch.as_tensor(ns, dtype=torch.float32, device=self.dev)
        a = torch.as_tensor(a, dtype=torch.long, device=self.dev).view(-1, 1)
        r = torch.as_tensor(r, dtype=torch.float32, device=self.dev).view(-1, 1)
        d = torch.as_tensor(d, dtype=torch.float32, device=self.dev).view(-1, 1)

        with torch.no_grad():
            p_next = self.actor(ns)
            logp_next = torch.log(p_next + 1e-8)
            tq = torch.minimum(self.tq1(ns), self.tq2(ns))
            v_next = (p_next * (tq - self.alpha * logp_next)).sum(dim=1, keepdim=True)
            target = r + self.gamma * (1 - d) * v_next

        q1 = self.q1(s).gather(1, a)
        q2 = self.q2(s).gather(1, a)
        l1 = ((q1 - target) ** 2).mean()
        l2 = ((q2 - target) ** 2).mean()
        self.o1.zero_grad(); l1.backward(); self.o1.step()
        self.o2.zero_grad(); l2.backward(); self.o2.step()

        p = self.actor(s)
        logp = torch.log(p + 1e-8)
        q = torch.minimum(self.q1(s), self.q2(s)).detach()
        actor_loss = (p * (self.alpha * logp - q)).sum(dim=1).mean()
        self.oa.zero_grad(); actor_loss.backward(); self.oa.step()

        entropy = -(p * logp).sum(dim=1).mean().detach()
        self.last_entropy = float(entropy.cpu())
        if self.auto_alpha:
            # Raises alpha when entropy is below target, lowers it above.
            alpha_loss = self.log_alpha * (entropy - self.target_entropy)
            self.o_alpha.zero_grad(); alpha_loss.backward(); self.o_alpha.step()
            self.alpha = float(self.log_alpha.exp().detach().cpu())

        with torch.no_grad():
            for src, tgt in [(self.q1, self.tq1), (self.q2, self.tq2)]:
                for tp, psrc in zip(tgt.parameters(), src.parameters()):
                    tp.mul_(1 - self.tau).add_(self.tau * psrc)
        return float((l1 + l2).detach().cpu())

    def save(self, path):
        torch.save({"actor": self.actor.state_dict(), "q1": self.q1.state_dict(),
                    "q2": self.q2.state_dict(), "tq1": self.tq1.state_dict(),
                    "tq2": self.tq2.state_dict(), "alpha": float(self.alpha)}, path)

    def load(self, path):
        d = torch.load(path, map_location=self.dev)
        for key, module in [("actor", self.actor), ("q1", self.q1), ("q2", self.q2),
                            ("tq1", self.tq1), ("tq2", self.tq2)]:
            module.load_state_dict(d[key])
        if "alpha" in d:
            self.alpha = float(d["alpha"])
            with torch.no_grad():
                self.log_alpha.fill_(float(np.log(self.alpha)))
