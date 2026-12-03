"""Soft-Actor-Critic with the networks and hyperparameters of the paper (Tables III, IV, V)."""
import copy, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def glorot(m):                                   # MATLAB default initialiser
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        nn.init.zeros_(m.bias)


class Critic(nn.Module):
    """Table III: [obs(19) ; act(2)] -> 256 ReLU -> 256 ReLU -> 128 ReLU -> 1 linear"""
    def __init__(self, obs_dim=19, act_dim=2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim + act_dim, 256), nn.ReLU(),
                                 nn.Linear(256, 256), nn.ReLU(),
                                 nn.Linear(256, 128), nn.ReLU(),
                                 nn.Linear(128, 1))
        self.apply(glorot)

    def forward(self, o, a):
        return self.net(torch.cat([o, a], dim=-1)).squeeze(-1)


class Actor(nn.Module):
    """Table IV: common 256 Tanh, 256 Tanh; mean path 128 Tanh, 128 Tanh, 2 Tanh; std path 128 Tanh, 128 Tanh, 2 Softplus"""
    def __init__(self, obs_dim=19, act_dim=2):
        super().__init__()
        self.common = nn.Sequential(nn.Linear(obs_dim, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh())
        self.mean = nn.Sequential(nn.Linear(256, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(),
                                  nn.Linear(128, act_dim), nn.Tanh())
        self.std = nn.Sequential(nn.Linear(256, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(),
                                 nn.Linear(128, act_dim), nn.Softplus())
        self.apply(glorot)

    def forward(self, o):
        h = self.common(o)
        return self.mean(h), self.std(h) + 1e-6

    def sample(self, o):
        """u ~ N(mean, std);  a = tanh(u)  (tanh-squashed Gaussian, as in the MATLAB SAC agent)"""
        mu, std = self(o)
        u = mu + std * torch.randn_like(mu)
        a = torch.tanh(u)
        logp = (-0.5 * ((u - mu) / std) ** 2 - torch.log(std) - 0.5 * math.log(2 * math.pi)).sum(-1)
        logp = logp - (2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))).sum(-1)   # log(1 - tanh(u)^2)
        return a, logp


class SAC:
    def __init__(self, obs_dim=19, act_dim=2, gamma=0.992, tau=0.1, lr_critic=1e-3, lr_actor=1e-4,
                 lr_alpha=3e-4, target_entropy=-2.0, seed=0, device="cpu"):
        torch.manual_seed(seed)
        self.dev = torch.device(device)
        self.gamma, self.tau, self.target_entropy = gamma, tau, target_entropy
        self.actor = Actor(obs_dim, act_dim).to(self.dev)
        self.q1, self.q2 = Critic(obs_dim, act_dim).to(self.dev), Critic(obs_dim, act_dim).to(self.dev)
        self.q1_t, self.q2_t = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        for p in list(self.q1_t.parameters()) + list(self.q2_t.parameters()):
            p.requires_grad_(False)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.dev)       # entropy weight starts at 1
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.opt_c = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr_critic)
        self.opt_al = torch.optim.Adam([self.log_alpha], lr=lr_alpha)

    @property
    def alpha(self):
        return self.log_alpha.exp()

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.dev).unsqueeze(0)
        if deterministic:                       # inference: mean path only (paper Sec. V-B)
            a = torch.tanh(self.actor(o)[0])
        else:
            a, _ = self.actor.sample(o)
        return a.squeeze(0).cpu().numpy()

    def update(self, b):
        t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=self.dev)
        o, a, R, o2, done, gpow = t(b["o"]), t(b["a"]), t(b["R"]), t(b["o2"]), t(b["done"]), t(b["gpow"])
        alpha = self.alpha.detach()

        # ---- critics: N-step target ----------------------------------------------------------
        with torch.no_grad():
            a2, logp2 = self.actor.sample(o2)
            q_next = torch.min(self.q1_t(o2, a2), self.q2_t(o2, a2)) - alpha * logp2
            y = R + (1.0 - done) * gpow * q_next
        loss_c = F.mse_loss(self.q1(o, a), y) + F.mse_loss(self.q2(o, a), y)
        self.opt_c.zero_grad(); loss_c.backward(); self.opt_c.step()

        # ---- actor ---------------------------------------------------------------------------
        a_new, logp = self.actor.sample(o)
        q_new = torch.min(self.q1(o, a_new), self.q2(o, a_new))
        loss_a = (alpha * logp - q_new).mean()
        self.opt_a.zero_grad(); loss_a.backward(); self.opt_a.step()

        # ---- entropy weight (automatic tuning) -----------------------------------------------
        loss_al = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.opt_al.zero_grad(); loss_al.backward(); self.opt_al.step()

        # ---- target networks, smoothing factor tau = 0.1 (Table V) -----------------------------
        with torch.no_grad():
            for net, tgt in ((self.q1, self.q1_t), (self.q2, self.q2_t)):
                for p, pt in zip(net.parameters(), tgt.parameters()):
                    pt.mul_(1.0 - self.tau).add_(self.tau * p)
        return dict(loss_c=loss_c.item(), loss_a=loss_a.item(), alpha=float(self.alpha.item()),
                    entropy=float(-logp.mean().item()))

    def save(self, path):
        torch.save(self.actor.state_dict(), path)

    def load_actor(self, path):
        self.actor.load_state_dict(torch.load(path, map_location=self.dev))
