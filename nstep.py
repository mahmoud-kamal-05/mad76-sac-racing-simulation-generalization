"""Replay buffer that stores N-step transitions (N-step returns, paper Sec. II/V-C, ref. [15]).

Each stored entry:  (s_t, a_t, R, s_{t+n}, done, gamma^n)   with   R = sum_{k<n} gamma^k r_{t+k}
critic target:      y = R + (1 - done) * gamma^n * ( min Q'(s_{t+n}, a') - alpha*log pi(a'|s_{t+n}) )
* terminal  (crash): done = 1  -> no bootstrapping
* time limit        : done = 0  -> bootstraps from the last state with the shorter horizon (correct for time limits)
"""
import numpy as np
from collections import deque


class NStepReplay:
    def __init__(self, capacity, obs_dim, act_dim, n, gamma, seed=0):
        self.cap, self.n, self.gamma = capacity, n, gamma
        self.o = np.zeros((capacity, obs_dim), np.float32)
        self.a = np.zeros((capacity, act_dim), np.float32)
        self.R = np.zeros(capacity, np.float32)
        self.o2 = np.zeros((capacity, obs_dim), np.float32)
        self.done = np.zeros(capacity, np.float32)
        self.gpow = np.zeros(capacity, np.float32)
        self.size, self.ptr = 0, 0
        self.win = deque()
        self.rng = np.random.default_rng(seed)

    def _store(self, o, a, R, o2, done, gpow):
        i = self.ptr
        self.o[i], self.a[i], self.R[i], self.o2[i], self.done[i], self.gpow[i] = o, a, R, o2, done, gpow
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def add(self, o, a, r, o2, terminated, truncated, alt=None):
        """alt = (a2, r2): a second action for the same step (shielded training: the action that was executed),
        stored as an extra transition with the same following rewards."""
        self.win.append((o, a, r, alt))
        if terminated or truncated:                       # episode over: flush the whole window
            items = list(self.win)
            for i in range(len(items)):
                seg = items[i:]
                R = sum(self.gamma ** k * seg[k][2] for k in range(len(seg)))
                self._store(items[i][0], items[i][1], R, o2, float(terminated), self.gamma ** len(seg))
                if items[i][3] is not None:
                    self._store(items[i][0], items[i][3][0], R - items[i][2] + items[i][3][1], o2, float(terminated), self.gamma ** len(seg))
            self.win.clear()
        elif len(self.win) == self.n:                     # full window: emit the oldest transition
            items = list(self.win)
            R = sum(self.gamma ** k * items[k][2] for k in range(self.n))
            self._store(items[0][0], items[0][1], R, o2, 0.0, self.gamma ** self.n)
            if items[0][3] is not None:
                self._store(items[0][0], items[0][3][0], R - items[0][2] + items[0][3][1], o2, 0.0, self.gamma ** self.n)
            self.win.popleft()

    def sample(self, batch):
        idx = self.rng.integers(0, self.size, batch)
        return dict(o=self.o[idx], a=self.a[idx], R=self.R[idx], o2=self.o2[idx],
                    done=self.done[idx], gpow=self.gpow[idx])
