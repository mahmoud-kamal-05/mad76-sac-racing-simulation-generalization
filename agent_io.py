"""agent_io.py - load an actor of either observation size (19 inputs, or 29 for attempt 6) and widen a 19-input actor."""
import torch
from sac import SAC
from env_gen2 import OBS_DIM, OBS_DIM_WIDE


def actor_obs_dim(path):
    return int(torch.load(path, map_location="cpu")["common.0.weight"].shape[1])


def load_agent(path):
    """returns (agent, wide): wide=True if the actor was trained with the 10 extra inputs of attempt 6"""
    d = actor_obs_dim(path); ag = SAC(obs_dim=d); ag.load_actor(path)
    return ag, d == OBS_DIM_WIDE


def load_actor_widened(agent, path):
    """copy a 19-input actor into a 29-input actor; the weights of the 10 new inputs start at zero,
    so the widened actor produces exactly the same actions as the original one until it is trained"""
    sd = torch.load(path, map_location="cpu"); w = sd["common.0.weight"]
    if w.shape[1] == OBS_DIM:
        nw = torch.zeros(w.shape[0], OBS_DIM_WIDE, dtype=w.dtype); nw[:, :OBS_DIM] = w; sd["common.0.weight"] = nw
    agent.actor.load_state_dict(sd)
