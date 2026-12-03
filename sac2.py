"""SAC with what the curriculum stages need on top of sac.SAC: critic-only updates and full checkpoints."""
import math
import torch
import torch.nn.functional as F
from sac import SAC


class SAC2(SAC):
    def set_alpha(self, value):
        with torch.no_grad():
            self.log_alpha.fill_(math.log(value))

    def update_critics(self, b):
        """critic-only update (actor and entropy weight frozen). Used to give the actor of the previous stage
        sensible critics before it is trained further (the stage-1 run did not save its critics)."""
        t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=self.dev)
        o, a, R, o2, done, gpow = t(b["o"]), t(b["a"]), t(b["R"]), t(b["o2"]), t(b["done"]), t(b["gpow"])
        alpha = self.alpha.detach()
        with torch.no_grad():
            a2, logp2 = self.actor.sample(o2)
            q_next = torch.min(self.q1_t(o2, a2), self.q2_t(o2, a2)) - alpha * logp2
            y = R + (1.0 - done) * gpow * q_next
        loss_c = F.mse_loss(self.q1(o, a), y) + F.mse_loss(self.q2(o, a), y)
        self.opt_c.zero_grad(); loss_c.backward(); self.opt_c.step()
        with torch.no_grad():
            for net, tgt in ((self.q1, self.q1_t), (self.q2, self.q2_t)):
                for p, pt in zip(net.parameters(), tgt.parameters()):
                    pt.mul_(1.0 - self.tau).add_(self.tau * p)
        return loss_c.item()

    def save_state(self, path):
        torch.save({"actor": self.actor.state_dict(), "q1": self.q1.state_dict(), "q2": self.q2.state_dict(),
                    "q1_t": self.q1_t.state_dict(), "q2_t": self.q2_t.state_dict(), "log_alpha": self.log_alpha.detach().cpu(),
                    "opt_a": self.opt_a.state_dict(), "opt_c": self.opt_c.state_dict(), "opt_al": self.opt_al.state_dict()}, path)

    def load_state(self, path):
        d = torch.load(path, map_location=self.dev)
        self.actor.load_state_dict(d["actor"]); self.q1.load_state_dict(d["q1"]); self.q2.load_state_dict(d["q2"])
        self.q1_t.load_state_dict(d["q1_t"]); self.q2_t.load_state_dict(d["q2_t"])
        with torch.no_grad():
            self.log_alpha.copy_(d["log_alpha"].to(self.dev))
        self.opt_a.load_state_dict(d["opt_a"]); self.opt_c.load_state_dict(d["opt_c"]); self.opt_al.load_state_dict(d["opt_al"])
