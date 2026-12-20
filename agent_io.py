"""agent_io.py - load an actor of either observation size (19 inputs, or 29 for attempt 6) and widen a 19-input actor."""
import torch
from sac import SAC
from env_gen2 import OBS_DIM, OBS_DIM_WIDE


def actor_obs_dim(path):
    return int(torch.load(path, map_location="cpu")["common.0.weight"].shape[1])


def load_agent(path):
    """returns (agent, wide): wide=True if the actor was trained with the 10 extra inputs of attempt 6.
    An actor with a history of observations (57 or 87 inputs) also sets env_gen2.HISTORY, so that every environment
    created afterwards gives it the stacked observation."""
    import env_gen2
    d = actor_obs_dim(path); ag = SAC(obs_dim=d); ag.load_actor(path)
    for base in (OBS_DIM, OBS_DIM_WIDE):
        if d % base == 0 and d // base > 1 and (d // base) * base == d and not (base == OBS_DIM and d == OBS_DIM_WIDE):
            env_gen2.HISTORY = d // base
            return ag, base == OBS_DIM_WIDE
    env_gen2.HISTORY = 1
    return ag, d == OBS_DIM_WIDE


def load_actor_widened(agent, path):
    """copy a 19-input actor into a 29-input actor; the weights of the 10 new inputs start at zero,
    so the widened actor produces exactly the same actions as the original one until it is trained"""
    sd = torch.load(path, map_location="cpu"); w = sd["common.0.weight"]
    if w.shape[1] == OBS_DIM:
        nw = torch.zeros(w.shape[0], OBS_DIM_WIDE, dtype=w.dtype); nw[:, :OBS_DIM] = w; sd["common.0.weight"] = nw
    agent.actor.load_state_dict(sd)


def load_actor_history(agent, path, history, wide):
    """copy a 19- or 29-input actor (a 19-input one is first widened if wide) into an actor that sees the last
    `history` observations; the weights of the earlier observations start at zero, so it acts exactly as before"""
    sd = torch.load(path, map_location="cpu"); w = sd["common.0.weight"]; base = OBS_DIM_WIDE if wide else OBS_DIM
    if w.shape[1] == OBS_DIM and wide:
        nw = torch.zeros(w.shape[0], OBS_DIM_WIDE, dtype=w.dtype); nw[:, :OBS_DIM] = w; w = nw
    assert w.shape[1] == base, f"starting actor has {w.shape[1]} inputs, expected {base}"
    nw = torch.zeros(w.shape[0], base * history, dtype=w.dtype); nw[:, :base] = w; sd["common.0.weight"] = nw
    agent.actor.load_state_dict(sd)
