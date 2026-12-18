"""Allocation as a game: each agent picks a task selfishly; what it is paid decides what the team gets.

Several agents may join the same task. Agent i succeeds at task j with probability p_ij, and task j
pays r_j if at least one of its agents succeeds, so the team welfare

    W(a) = sum_j r_j * (1 - prod_{i: a_i = j} (1 - p_ij))

is submodular. Three ways to pay the agents:

* ``marginal``  (wonderful-life utility): u_i = W(a) - W(a without i). The game is an exact potential
  game with potential W, and a valid-utility game, so every Nash equilibrium has W >= OPT / 2 (Vetta 2002).
* ``share``     : task value split equally among the agents on it (a Shapley-value-like split).
* ``selfish``   : u_i = r_j p_ij, the agent's stand-alone value; it ignores team-mates entirely.

Small games are solved exactly by enumerating all M^N joint actions.
"""
from __future__ import annotations

import numpy as np

UTILITIES = ("marginal", "share", "selfish")


def random_game(N, M, rng):
    p = rng.uniform(0.1, 0.9, (N, M))
    r = rng.uniform(1.0, 3.0, M)
    return p, r


def all_profiles(N, M):
    """(M^N, N) array of every joint action."""
    return np.stack(np.unravel_index(np.arange(M ** N), (M,) * N), 1)


def welfare(p, r, A):
    """A: (K, N) joint actions -> (K,) welfare."""
    N, M = p.shape
    fail = np.ones((len(A), M))
    for i in range(N):
        fail[np.arange(len(A)), A[:, i]] *= 1 - p[i, A[:, i]]
    return ((1 - fail) * r).sum(1)


def utilities(p, r, A, kind):
    """(K, N) payoffs of every agent in every profile."""
    N, M = p.shape
    K = len(A)
    rows = np.arange(K)
    if kind == "selfish":
        return np.stack([r[A[:, i]] * p[i, A[:, i]] for i in range(N)], 1)
    fail = np.ones((K, M))
    count = np.zeros((K, M))
    for i in range(N):
        fail[rows, A[:, i]] *= 1 - p[i, A[:, i]]
        count[rows, A[:, i]] += 1
    U = np.empty((K, N))
    for i in range(N):
        j = A[:, i]
        if kind == "marginal":
            others = fail[rows, j] / (1 - p[i, j])
            U[:, i] = r[j] * p[i, j] * others
        elif kind == "share":
            U[:, i] = r[j] * (1 - fail[rows, j]) / count[rows, j]
        else:
            raise ValueError(kind)
    return U


def nash_mask(p, r, kind, A=None, U=None):
    """Boolean mask over all profiles: True where no agent gains by switching task."""
    N, M = p.shape
    if A is None:
        A = all_profiles(N, M)
    if U is None:
        U = utilities(p, r, A, kind)
    K = len(A)
    stride = M ** np.arange(N - 1, -1, -1)
    ne = np.ones(K, bool)
    for i in range(N):
        base = np.arange(K) - A[:, i] * stride[i]
        best_dev = np.max(np.stack([U[base + a * stride[i], i] for a in range(M)], 1), 1)
        ne &= U[:, i] >= best_dev - 1e-12
    return ne


def analyse(p, r, kind):
    """Price of anarchy (worst NE / OPT), price of stability (best NE / OPT), number of NE."""
    N, M = p.shape
    A = all_profiles(N, M)
    W = welfare(p, r, A)
    ne = nash_mask(p, r, kind, A)
    opt = W.max()
    if not ne.any():
        return dict(poa=np.nan, pos=np.nan, n_ne=0, opt=float(opt))
    return dict(poa=float(W[ne].min() / opt), pos=float(W[ne].max() / opt), n_ne=int(ne.sum()), opt=float(opt))


def best_response(p, r, kind, rng, max_sweeps=200):
    """Asynchronous best-response dynamics from a random start. Returns (welfare/OPT, converged)."""
    N, M = p.shape
    a = rng.integers(0, M, N)
    opt = welfare(p, r, all_profiles(N, M)).max()
    for _ in range(max_sweeps):
        moved = False
        for i in rng.permutation(N):
            cand = np.repeat(a[None], M, 0)
            cand[:, i] = np.arange(M)
            u = utilities(p, r, cand, kind)[:, i]
            b = int(np.argmax(u))
            if u[b] > u[a[i]] + 1e-12:
                a[i] = b
                moved = True
        if not moved:
            return float(welfare(p, r, a[None])[0] / opt), True
    return float(welfare(p, r, a[None])[0] / opt), False


def log_linear(p, r, kind, rng, steps=3000, tau0=1.0, tau1=0.005):
    """Log-linear learning: one random agent revises per step, picking task a with probability
    proportional to exp(u_i(a, a_-i) / tau). In a potential game its stationary distribution is the
    Gibbs distribution of the potential, so as tau -> 0 it concentrates on potential maximisers
    (Blume 1993); with marginal-contribution pay those are the welfare optima. tau anneals
    geometrically from tau0 to tau1. Returns final welfare / OPT."""
    N, M = p.shape
    a = rng.integers(0, M, N)
    opt = welfare(p, r, all_profiles(N, M)).max()
    taus = tau0 * (tau1 / tau0) ** (np.arange(steps) / max(steps - 1, 1))
    for tau in taus:
        i = rng.integers(N)
        cand = np.repeat(a[None], M, 0)
        cand[:, i] = np.arange(M)
        u = utilities(p, r, cand, kind)[:, i]
        z = (u - u.max()) / tau
        q = np.exp(z)
        a[i] = rng.choice(M, p=q / q.sum())
    return float(welfare(p, r, a[None])[0] / opt)


def adversarial_poa(kind, N, M, rng, iters=300, restarts=4):
    """Random-restart hill climbing over (p, r) to find a game with the lowest price of anarchy."""
    worst, arg = 1.0, None
    for _ in range(restarts):
        p, r = random_game(N, M, rng)
        cur = analyse(p, r, kind)["poa"]
        for _ in range(iters):
            p2 = np.clip(p + rng.normal(0, 0.08, p.shape), 0.01, 0.99)
            r2 = np.clip(r + rng.normal(0, 0.2, r.shape), 0.05, 5.0)
            v = analyse(p2, r2, kind)["poa"]
            if np.isfinite(v) and v <= cur:
                p, r, cur = p2, r2, v
        if cur < worst:
            worst, arg = cur, (p, r)
    return worst, arg
