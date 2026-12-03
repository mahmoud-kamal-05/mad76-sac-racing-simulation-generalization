"""Statistics for judging generalisation, following Agarwal et al. (NeurIPS 2021):
report interval estimates and robust aggregates over runs and tracks, not single point values.

Typical use with scores of shape (n_runs, n_tracks), each entry the mean score of one
training run (seed) on one held-out track:

    agg = aggregate(scores)                 # IQM, mean, median, optimality gap, each with a 95% CI
    p   = prob_improvement(a, b)            # chance that a random run of A beats a random run of B
    k, n -> wilson_ci(k, n)                 # success rate of n evaluation episodes
"""
import numpy as np
from scipy.stats import norm, trim_mean


def wilson_ci(k, n, alpha=0.05):
    """Wilson score interval for k successes in n trials (valid for small n and rates near 0 or 1)."""
    if n == 0:
        return (0.0, 1.0)
    z = norm.ppf(1 - alpha / 2)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def iqm(x):
    """Interquartile mean: mean of the middle 50% of the values."""
    x = np.asarray(x, float).ravel()
    return float(trim_mean(x, 0.25))


def bootstrap_ci(x, stat=np.mean, n_boot=5000, alpha=0.05, seed=0):
    """Percentile bootstrap interval of stat(x) -> (estimate, low, high)."""
    x = np.asarray(x, float).ravel()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    b = np.array([stat(x[i]) for i in idx])
    return float(stat(x)), float(np.quantile(b, alpha / 2)), float(np.quantile(b, 1 - alpha / 2))


def optimality_gap(x, gamma=1.0):
    """Mean shortfall below gamma (scores clipped at gamma); gamma = full marks."""
    x = np.asarray(x, float)
    return float(np.mean(np.maximum(gamma - x, 0.0)))


def aggregate(scores, gamma=1.0, n_boot=5000, alpha=0.05, seed=0):
    """scores: (n_runs, n_tracks). Stratified bootstrap: runs are resampled separately for each track.
    Returns {name: (estimate, low, high)} for iqm, mean, median and optimality gap."""
    s = np.asarray(scores, float)
    R, T = s.shape
    fns = {'iqm': iqm, 'mean': np.mean, 'median': np.median, 'optimality_gap': lambda v: optimality_gap(v, gamma)}
    rng = np.random.default_rng(seed)
    boots = {k: np.empty(n_boot) for k in fns}
    for b in range(n_boot):
        ridx = rng.integers(0, R, size=(R, T))
        samp = s[ridx, np.arange(T)[None, :]]
        for k, f in fns.items():
            boots[k][b] = f(samp)
    return {k: (float(f(s)), float(np.quantile(boots[k], alpha / 2)), float(np.quantile(boots[k], 1 - alpha / 2)))
            for k, f in fns.items()}


def performance_profile(scores, taus):
    """Fraction of (run, track) scores above each threshold tau."""
    s = np.asarray(scores, float).ravel()
    return np.array([float(np.mean(s > t)) for t in taus])


def prob_improvement(a, b, n_boot=5000, alpha=0.05, seed=0):
    """P(A > B) (ties count one half) with a bootstrap interval; 0.5 means no difference."""
    a = np.asarray(a, float).ravel(); b = np.asarray(b, float).ravel()

    def p(x, y):
        return float(((x[:, None] > y[None, :]).mean() + 0.5 * (x[:, None] == y[None, :]).mean()))
    rng = np.random.default_rng(seed)
    bs = np.array([p(a[rng.integers(0, len(a), len(a))], b[rng.integers(0, len(b), len(b))]) for _ in range(n_boot)])
    return p(a, b), float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))


def summarize_episodes(finished, progress):
    """Per-track evaluation summary: success rate (Wilson) and mean progress (bootstrap) over episodes."""
    finished = np.asarray(finished, bool)
    k, n = int(finished.sum()), len(finished)
    return {'success_rate': k / n, 'success_ci': wilson_ci(k, n), 'progress': bootstrap_ci(progress)}
