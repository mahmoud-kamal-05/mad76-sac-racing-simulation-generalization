"""Checkpoint helpers (NumPy/JSON only): save and load the replay buffer and the training progress."""
import json, os
import numpy as np


def save_buffer(b, path):
    n = b.size
    np.savez(path, o=b.o[:n], a=b.a[:n], R=b.R[:n], o2=b.o2[:n], done=b.done[:n], gpow=b.gpow[:n], ptr=b.ptr, size=n)


def load_buffer(b, path):
    d = np.load(path); n = int(d["size"])
    b.o[:n], b.a[:n], b.R[:n], b.o2[:n], b.done[:n], b.gpow[:n] = d["o"], d["a"], d["R"], d["o2"], d["done"], d["gpow"]
    b.size, b.ptr = n, int(d["ptr"]); b.win.clear()


def save_progress(path, **kw):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(kw, f)
    os.replace(tmp, path)                          # atomic: a crash cannot leave a half-written file


def load_progress(path):
    with open(path) as f:
        return json.load(f)
