"""Rule-based track curriculum (replaces the learned 'environment policy' of Wang et al., ICRA 2025).

The paper trains a second RL policy that moves the gates of the training tracks; layouts that are
too easy or too hard get a low reward, layouts in the middle of the ranking a high one. With
about 16 training steps/s on a CPU laptop there is no budget for a second learned policy, so the
same idea is implemented as plain rules:

  * every track keeps a running score of how far the car gets (0 = crashes at once, 1 = full marks);
  * tracks are *ranked* against each other; those in the middle of the ranking are sampled most;
  * tracks that are always solved (too easy) or never solved (too hard) are retired;
  * new tracks are made by mutating well-ranked parents (trackgen.mutate);
  * anchor tracks (the original MAD track) are never retired and are replayed with a fixed
    probability, which guards against forgetting earlier tracks (sequential training collapses
    on earlier tracks in Green et al., 2026).

Held-out test maps must never be added to the pool; keep them in a separate list.
"""
import json
from dataclasses import dataclass, field

import numpy as np

import trackgen as tg


def normalized_progress(delta_s, episode_seconds, v_ref=0.5):
    """Score in [0, 1]: distance driven divided by the distance a car at v_ref would drive.
    Comparable across tracks of different length (a lap fraction is not: a 5 s episode is
    1.4 laps on the 1.84 m track but only 0.4 laps on a 6 m track)."""
    return float(np.clip(delta_s / (v_ref * episode_seconds), 0.0, 1.0))


@dataclass
class Entry:
    genome: tg.Genome
    name: str
    anchor: bool = False
    attempts: int = 0
    score: float = None           # exponential moving average of the episode score
    crash_rate: float = None
    age: int = 0
    track: object = field(default=None, repr=False)


class TrackPool:
    def __init__(self, capacity=24, seed=0, ema=0.2, min_attempts=5, easy=0.92, hard=0.08,
                 anchor_prob=0.2, band=0.5, w_min=0.05, diversity_min=0.12, length_range=(1.6, 6.0)):
        self.capacity, self.ema, self.min_attempts = capacity, ema, min_attempts
        self.easy, self.hard, self.anchor_prob = easy, hard, anchor_prob
        self.band, self.w_min, self.diversity_min = band, w_min, diversity_min
        self.length_range = length_range
        self.rng = np.random.default_rng(seed)
        self.entries = []
        self.round = 0

    # ---------------------------------------------------------------- building the pool
    def add(self, genome, name=None, anchor=False):
        tr = tg.build(genome)
        if tr is None:
            return None
        e = Entry(genome, name or f't{len(self.entries)}_{self.round}', anchor, track=tr)
        self.entries.append(e)
        return len(self.entries) - 1

    def add_track(self, track, name='anchor', anchor=True):
        """Add a ready-made Track (e.g. the original MAD track loaded from your data). Such tracks have no
        genome, so they are sampled and ranked like the others but never used as mutation parents."""
        self.entries.append(Entry(track.genome, name, anchor, track=track))
        return len(self.entries) - 1

    def fill_random(self, n):
        added = 0
        while added < n and len(self.entries) < self.capacity:
            tr = tg.generate(self.rng, length_range=self.length_range)
            if tr is not None and self._diverse(tr):
                self.entries.append(Entry(tr.genome, f'r{len(self.entries)}_{self.round}', track=tr))
                added += 1

    def _diverse(self, tr):
        d = tr.descriptor()
        return all(np.linalg.norm(d - e.track.descriptor()) >= self.diversity_min for e in self.entries)

    # ---------------------------------------------------------------- sampling
    def tested(self):
        return [i for i, e in enumerate(self.entries) if e.attempts >= self.min_attempts and e.score is not None]

    def weights(self):
        """Mid-ranking tracks get weight 1, the extremes of the ranking get w_min.
        Untested tracks get weight 1 (they have to be tried before they can be ranked)."""
        n = len(self.entries)
        w = np.ones(n)
        ti = self.tested()
        if len(ti) >= 3:
            sc = np.array([self.entries[i].score for i in ti])
            rank = (np.argsort(np.argsort(sc)) + 0.5) / len(ti)            # 0 hardest ... 1 easiest
            mid = 1.0 - np.clip(np.abs(2 * rank - 1) / self.band, 0, 1)    # 1 in the middle, 0 outside +-band
            for j, i in enumerate(ti):
                w[i] = max(self.w_min, mid[j])
        for i in ti:                                                       # absolute guard against extremes
            s = self.entries[i].score
            if s > self.easy or s < self.hard:
                w[i] = min(w[i], self.w_min)
        return w

    def sample(self):
        """Index of the track for the next training episode."""
        anchors = [i for i, e in enumerate(self.entries) if e.anchor]
        if anchors and self.rng.random() < self.anchor_prob:
            return int(self.rng.choice(anchors))
        w = self.weights()
        return int(self.rng.choice(len(w), p=w / w.sum()))

    def report(self, idx, score, crashed=False):
        """Call after every training episode with the normalised progress score (see normalized_progress)."""
        e = self.entries[idx]
        e.attempts += 1
        e.score = score if e.score is None else (1 - self.ema) * e.score + self.ema * score
        c = float(bool(crashed))
        e.crash_rate = c if e.crash_rate is None else (1 - self.ema) * e.crash_rate + self.ema * c

    # ---------------------------------------------------------------- evolution
    def evolve(self, n_new=4):
        """Retire too-easy / too-hard tracks, then refill with mutations of well-ranked parents.
        Returns a small dict of what happened (for logging)."""
        self.round += 1
        ev = {'retired_easy': 0, 'retired_hard': 0, 'added': 0, 'size': 0}
        keep = []
        for e in self.entries:
            if e.anchor or e.attempts < self.min_attempts or e.score is None:
                keep.append(e); continue
            if e.score > self.easy:
                ev['retired_easy'] += 1; continue
            if e.score < self.hard and e.attempts >= 2 * self.min_attempts:
                ev['retired_hard'] += 1; continue
            keep.append(e)
        self.entries = keep
        for e in self.entries:
            e.age += 1
        w = self.weights()
        budget = min(n_new + ev['retired_easy'] + ev['retired_hard'], max(0, self.capacity - len(self.entries)))
        guard = 0
        while ev['added'] < budget and guard < 20 * max(1, budget):
            guard += 1
            if len(self.entries) == 0 or w.sum() <= 0:
                child = tg.generate(self.rng, length_range=self.length_range)
            else:
                wp = np.array([wi if e.genome is not None else 0.0 for wi, e in zip(w, self.entries)])
                if wp.sum() <= 0:
                    child = tg.generate(self.rng, length_range=self.length_range)
                else:
                    parent = self.entries[int(self.rng.choice(len(wp), p=wp / wp.sum()))]
                    child = tg.mutate(parent.genome, self.rng, length_range=self.length_range)
            if child is not None and self._diverse(child):
                self.entries.append(Entry(child.genome, f'm{self.round}_{ev["added"]}', track=child))
                ev['added'] += 1
                w = np.append(w, 1.0)
        ev['size'] = len(self.entries)
        return ev

    # ---------------------------------------------------------------- bookkeeping
    def summary(self):
        ti = self.tested()
        sc = [self.entries[i].score for i in ti]
        return {'size': len(self.entries), 'tested': len(ti),
                'mean_score': float(np.mean(sc)) if sc else None,
                'mean_difficulty': float(np.mean([e.track.difficulty() for e in self.entries])) if self.entries else None,
                'anchors': sum(e.anchor for e in self.entries)}

    def state_json(self):
        return json.dumps({'round': self.round, 'entries': [
            {'genome': json.loads(e.genome.to_json()) if e.genome is not None else None,
             'track': None if e.genome is not None else {k: np.asarray(getattr(e.track, k)).tolist() for k in
                                                         ('center', 's', 'kappa', 'heading', 'left', 'right', 'width', 'length')},
             'name': e.name, 'anchor': e.anchor, 'attempts': e.attempts,
             'score': e.score, 'crash_rate': e.crash_rate, 'age': e.age} for e in self.entries]})

    def load_json(self, s):
        d = json.loads(s)
        self.round = d['round']; self.entries = []
        for x in d['entries']:
            if x['genome'] is not None:
                g = tg.Genome.from_json(json.dumps(x['genome'])); trk = tg.build(g)
            else:
                g = None; t = x['track']
                trk = tg.Track(np.array(t['center']), np.array(t['s']), np.array(t['kappa']), np.array(t['heading']),
                               np.array(t['left']), np.array(t['right']), t['width'], t['length'], None)
            e = Entry(g, x['name'], x['anchor'], x['attempts'], x['score'], x['crash_rate'], x['age'], track=trk)
            self.entries.append(e)
