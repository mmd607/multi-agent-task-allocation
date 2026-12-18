"""One task per agent: the linear assignment problem.

Every method returns ``assign`` with ``assign[i] = j`` (task) or ``-1`` (agent idle) and is scored by
``welfare(U, assign)``. An agent may stay idle, so the optimum is the maximum-weight *partial* matching;
clipping negative utilities to zero and solving the square problem gives it exactly.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def random_instance(n: int, m: int, rng: np.random.Generator, travel: float = 0.5, integer: bool = False):
    """Agents and tasks in the unit square. Each agent has a skill vector, each task a requirement mix.

    u_ij = reward_j * (skill_i . need_j) - travel * distance_ij. Distances make utilities correlated
    across agents (nearby agents want the same tasks), which is what makes allocation hard.
    """
    a, t = rng.random((n, 2)), rng.random((m, 2))
    skill = rng.random((n, 3))
    need = rng.dirichlet(np.ones(3), m)
    reward = 1.0 + rng.random(m)
    d = np.linalg.norm(a[:, None] - t[None], axis=-1)
    U = reward[None] * (skill @ need.T) - travel * d
    if integer:
        U = np.round(U * 100)
    return U


def welfare(U, assign) -> float:
    assign = np.asarray(assign)
    i = np.flatnonzero(assign >= 0)
    return float(U[i, assign[i]].sum())


def is_feasible(assign) -> bool:
    a = np.asarray(assign)
    used = a[a >= 0]
    return len(used) == len(set(used.tolist()))


def hungarian(U):
    """Exact optimum (scipy's Jonker-Volgenant solver), O(n^3)."""
    Up = np.maximum(U, 0.0)
    r, c = linear_sum_assignment(Up, maximize=True)
    assign = -np.ones(U.shape[0], int)
    keep = U[r, c] > 0
    assign[r[keep]] = c[keep]
    return assign


def greedy(U):
    """Take the best remaining (agent, task) pair, repeat. A 1/2-approximation for weighted matching."""
    n, m = U.shape
    order = np.argsort(-U, axis=None, kind="stable")
    assign = -np.ones(n, int)
    taken = np.zeros(m, bool)
    for k in order:
        i, j = divmod(int(k), m)
        if U[i, j] <= 0:
            break
        if assign[i] < 0 and not taken[j]:
            assign[i] = j
            taken[j] = True
    return assign


def auction(U, eps: float, prices=None):
    """Bertsekas' forward auction (Gauss-Seidel: one bidder at a time).

    Each unassigned agent bids for its best task at current prices and raises that price by
    (best value - second best value + eps). The result satisfies eps-complementary slackness, so its
    welfare is within K*eps of optimal (K = n + m, the size of the square problem below); with integer
    utilities and eps < 1/K it is exactly optimal.

    Idle agents and unused tasks are modelled by squaring the problem: n dummy "idle" tasks and m dummy
    agents, all worth zero. In a square problem every object ends up assigned, so prices from an earlier
    run stay valid as a warm start (needed for eps-scaling). Returns (assign, prices, number of bids).
    """
    n, m = U.shape
    K = n + m
    V = np.zeros((K, K))
    V[:n, :m] = np.maximum(U, 0.0)
    p = np.zeros(K) if prices is None else np.asarray(prices, float).copy()
    owner = -np.ones(K, int)
    assign = -np.ones(K, int)
    free = list(range(K))[::-1]
    bids = 0
    while free:
        i = free.pop()
        v = V[i] - p
        j = int(np.argmax(v))
        best = v[j]
        v[j] = -np.inf
        second = v.max()
        p[j] += best - second + eps
        if owner[j] >= 0:
            assign[owner[j]] = -1
            free.append(int(owner[j]))
        owner[j] = i
        assign[i] = j
        bids += 1
    assign = assign[:n]
    out = np.where((assign < m) & (assign >= 0), assign, -1)
    out[(out >= 0) & (U[np.arange(n), np.maximum(out, 0)] <= 0)] = -1
    return out, p, bids


def auction_scaled(U, eps_final: float, factor: float = 5.0):
    """Epsilon-scaling: start with a coarse eps, then reuse the prices with eps / factor, ...

    Each phase starts from near-equilibrium prices, so the total number of bids grows like
    log(C / eps) instead of C / eps.
    """
    C = max(float(np.abs(U).max()), 1e-9)
    eps = C / 4.0
    p, bids = None, 0
    while True:
        eps = max(eps / factor, eps_final)
        assign, p, b = auction(U, eps, p)
        bids += b
        if eps <= eps_final:
            return assign, p, bids


def contract_net(U, rng: np.random.Generator, reserve: float = 0.0):
    """Contract Net Protocol with tasks arriving online in random order.

    The manager announces each task to all idle agents, they reply with bids u_ij, the best bid above
    `reserve` wins. No re-allocation. Returns (assign, messages): announcements + bids + award.
    """
    n, m = U.shape
    assign = -np.ones(n, int)
    msgs = 0
    for j in rng.permutation(m):
        idle = np.flatnonzero(assign < 0)
        if len(idle) == 0:
            break
        msgs += 2 * len(idle)
        bids = U[idle, j]
        k = int(np.argmax(bids))
        if bids[k] > reserve:
            assign[idle[k]] = j
            msgs += 1
    return assign, msgs
