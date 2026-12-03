"""Self-tests for trackgen.py, pool.py and stats.py (no simulator needed):  python test_mt.py"""
import numpy as np
import trackgen as tg
import pool as pl
import stats as st

ok_count = 0


def check(name, cond, info=''):
    global ok_count
    print(('[PASS] ' if cond else '[FAIL] ') + name + (f'   {info}' if info else ''))
    assert cond, name
    ok_count += 1


rng = np.random.default_rng(0)

# ------------------------------------------------------------------ trackgen
n = 6
ang = np.arange(8) * 2 * np.pi / 8
circ = tg.build(tg.Genome(np.stack([np.cos(ang), np.sin(ang)], 1), 2 * np.pi * 0.5), check=False)
check('circle of radius 0.5 m: length and curvature', abs(circ.length - np.pi) < 0.01 and abs(np.abs(circ.kappa).mean() - 2.0) < 0.1,
      f'L={circ.length:.3f} kappa={np.abs(circ.kappa).mean():.2f}')

tracks = [tg.generate(rng) for _ in range(200)]
check('200 random tracks generated', all(t is not None for t in tracks))
lens = np.array([t.length for t in tracks])
check('lengths within 1.6 - 6.0 m', lens.min() >= 1.599 and lens.max() <= 6.001, f'{lens.min():.2f} - {lens.max():.2f}')
rmin = np.array([1 / np.abs(t.kappa).max() for t in tracks])
check('every centre-line radius >= 0.11 m', rmin.min() >= tg.R_MIN_CENTER - 1e-9, f'smallest {rmin.min():.3f} m')


def brute_min_gap(t, step=5):
    p, s = t.center[::step], t.s[::step]
    d = np.linalg.norm(p[:, None] - p[None], axis=2)
    da = np.abs(s[:, None] - s[None])
    da = np.minimum(da, t.length - da)
    m = da > np.pi * tg.R_MIN_CENTER + 0.05
    return d[m].min() if m.any() else np.inf


gaps = np.array([brute_min_gap(t) for t in tracks[:60]])
check('independent brute-force check: lanes of different parts never overlap', gaps.min() >= tg.LANE_WIDTH + tg.CLEARANCE - 0.02,
      f'smallest centre gap {gaps.min():.3f} m (needs {tg.LANE_WIDTH + tg.CLEARANCE:.3f})')
bad = tg.build(tg.Genome(np.array([[1, 0], [0.9, 0.1], [0.8, 0.05], [-1, 0], [0, -1], [0.1, 0.9]]), 1.6))
check('a self-touching / too tight layout is rejected', bad is None)
w = np.linalg.norm(tracks[0].left - tracks[0].right, axis=1)
check('lane width is exactly 0.19 m', np.allclose(w, 0.19, atol=1e-9))
check('arc-length spacing is uniform', np.allclose(np.diff(tracks[0].s), np.diff(tracks[0].s).mean(), atol=1e-9))

# ------------------------------------------------------------------ mutation
parent = tracks[0]
kids = [tg.mutate(parent.genome, rng) for _ in range(200)]
check('mutations return valid tracks', sum(k is not None for k in kids) >= 190, f'{sum(k is not None for k in kids)}/200')
dist = np.array([np.linalg.norm(k.descriptor() - parent.descriptor()) for k in kids if k is not None])
check('children differ from the parent but stay related', dist.mean() > 0.01 and np.median(dist) < 1.5, f'mean descriptor distance {dist.mean():.3f}')
ops = {k.genome.meta.get('last_op') for k in kids if k is not None}
check('all mutation types occur', ops >= {'move', 'twist', 'add', 'remove', 'stretch', 'length'}, str(sorted(ops)))
g2 = tg.Genome.from_json(parent.genome.to_json())
t2 = tg.build(g2)
check('genome JSON round trip rebuilds the same track', np.allclose(t2.center, parent.center, atol=1e-9))
t3 = tg.build(parent.genome)
check('building is deterministic', np.array_equal(t3.center, parent.center))

# ------------------------------------------------------------------ pool: mechanics (scores set by hand)
def manual_pool(scores, attempts=10, seed=0):
    p = pl.TrackPool(capacity=14, seed=seed)
    anchor = tg.generate(np.random.default_rng(99), length=1.84)
    p.add_track(anchor, 'mad', anchor=True)
    p.fill_random(len(scores))
    for e, sc in zip(p.entries[1:], scores):
        e.attempts, e.score = attempts, sc
    p.entries[0].attempts, p.entries[0].score = attempts, 0.5
    return p


sc_list = [0.0, 0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95, 0.99]
p = manual_pool(sc_list)
w = p.weights()
scs = np.array([e.score for e in p.entries])
order = np.argsort(scs)
check('weights peak for mid-ranked tracks and are minimal at both extremes',
      w[order[0]] <= 0.06 and w[order[-1]] <= 0.06 and w[order[len(order) // 2]] >= 0.75 and w[order[len(order) // 2]] > w[order[2]],
      f'lowest {w[order[0]]:.2f}, middle {w[order[len(order) // 2]]:.2f}, highest {w[order[-1]]:.2f}')
ev = p.evolve(n_new=2)
check('evolve retires too-easy and too-hard tracks', ev['retired_easy'] == 2 and ev['retired_hard'] == 2, str(ev))
check('evolve keeps the anchor and respects the capacity', any(e.anchor for e in p.entries) and len(p.entries) <= p.capacity, f"size {len(p.entries)}")
check('new tracks are valid mutations (have a recorded mutation type)', all(tg.is_valid(e.track) for e in p.entries if not e.anchor)
      and sum('last_op' in (e.genome.meta or {}) for e in p.entries) >= 1)
counts = np.zeros(len(p.entries))
for _ in range(4000):
    counts[p.sample()] += 1
check('anchor is replayed about anchor_prob of the time', 0.18 <= counts[[i for i, e in enumerate(p.entries) if e.anchor][0]] / 4000 <= 0.42,
      f"{counts[[i for i, e in enumerate(p.entries) if e.anchor][0]] / 4000:.2f}")

# ------------------------------------------------------------------ pool: toy learner (mechanics only, NOT evidence)
def run(use_curriculum, rounds=60, eps_per_round=40, seed=1, gain=0.003):
    r = np.random.default_rng(seed)
    p = pl.TrackPool(capacity=20, seed=seed)
    anchor = tg.generate(np.random.default_rng(99), length=1.84)
    p.add_track(anchor, 'mad', anchor=True)
    p.fill_random(12)
    skill, retired, learn = 0.2, 0, []
    for rd in range(rounds):
        mid = 0
        for _ in range(eps_per_round):
            i = p.sample() if use_curriculum else int(r.integers(0, len(p.entries)))
            d = p.entries[i].track.difficulty()
            ps = 1 / (1 + np.exp(-6 * (skill - d * 0.25 - 0.1)))
            p.report(i, float(np.clip(ps + r.normal(0, 0.08), 0, 1)), r.random() > ps)
            skill += gain * ps * (1 - ps) * 4
            mid += 0.2 < ps < 0.8
        learn.append(mid / eps_per_round)
        if use_curriculum:
            ev = p.evolve(n_new=3); retired += ev['retired_easy'] + ev['retired_hard']
    return p, skill, retired, float(np.mean(learn))


pc, skill_c, retired, lf_c = run(True)
pu, skill_u, _, lf_u = run(False)
check('toy run: pool size stays within capacity and the anchor survives', len(pc.entries) <= 20 and any(e.anchor for e in pc.entries))
check('toy run: once the toy skill is high, easy tracks get retired and replaced', retired > 0, f'{retired} tracks retired')
js = pc.state_json()
p2 = pl.TrackPool(capacity=20, seed=5); p2.load_json(js)
check('pool state survives JSON save/load', len(p2.entries) == len(pc.entries)
      and np.allclose([e.score or 0 for e in p2.entries], [e.score or 0 for e in pc.entries]))
check('normalised progress is comparable across track length', pl.normalized_progress(1.0, 5.0) == 0.4 and pl.normalized_progress(9.0, 5.0) == 1.0)
print(f'   (information only, not a check) toy comparison: share of episodes on learnable tracks {lf_c:.2f} with curriculum vs {lf_u:.2f} uniform;'
      f' final toy skill {skill_c:.2f} vs {skill_u:.2f}. No clear advantage in the toy: the benefit has to be measured on the real car.')

# ------------------------------------------------------------------ statistics
x = np.arange(1, 9, dtype=float)
check('IQM of 1..8 is 4.5', abs(st.iqm(x) - 4.5) < 1e-9)
lo, hi = st.wilson_ci(0, 10)
check('Wilson interval for 0/10 starts at 0 and is not degenerate', lo == 0.0 and 0.2 < hi < 0.35, f'({lo:.3f}, {hi:.3f})')
rr = np.random.default_rng(3)
cov = np.mean([(lambda ci: ci[0] <= 0.7 <= ci[1])(st.wilson_ci(rr.binomial(30, 0.7), 30)) for _ in range(2000)])
check('Wilson 95% interval covers the true rate about 95% of the time', 0.92 <= cov <= 0.99, f'coverage {cov:.3f}')
cov = np.mean([(lambda ci: ci[1] <= 5.0 <= ci[2])(st.bootstrap_ci(rr.normal(5, 2, 40), n_boot=400, seed=i)) for i in range(400)])
check('bootstrap 95% interval of the mean covers the truth about 95% of the time', 0.90 <= cov <= 0.99, f'coverage {cov:.3f}')
scores = np.clip(rr.normal(0.6, 0.2, (5, 9)), 0, 1)
agg = st.aggregate(scores, n_boot=1000)
check('aggregate: estimates lie inside their intervals', all(l <= e <= h for e, l, h in agg.values()))
check('optimality gap + mean = 1 when no score exceeds 1', abs(agg['optimality_gap'][0] + agg['mean'][0] - 1) < 1e-9)
a = rr.normal(0.7, 0.1, 40)
p_same = st.prob_improvement(a, rr.normal(0.7, 0.1, 40), n_boot=500)
p_better = st.prob_improvement(a + 0.3, a, n_boot=500)
check('P(A>B) is about 0.5 for equal methods and about 1 for a clearly better one', 0.35 < p_same[0] < 0.65 and p_better[0] > 0.95,
      f'{p_same[0]:.2f}, {p_better[0]:.2f}')
pp = st.performance_profile(scores, [0.2, 0.5, 0.8])
check('performance profile is non-increasing', np.all(np.diff(pp) <= 0))

print(f'\n{ok_count} checks passed')
