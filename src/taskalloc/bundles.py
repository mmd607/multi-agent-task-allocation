"""Several tasks per agent: routing-flavoured allocation, exact DP, sequential greedy and CBBA.

Agent i starts at position a_i with speed v_i and visits its tasks in order. Task j pays
r_j * lam ** (arrival time), so late tasks are worth less (time-discounted reward, as in the CBBA
paper). An agent's bundle value is the best visiting order; agents take at most L tasks.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np


@dataclass
class Instance:
    agents: np.ndarray   # (N, 2) start positions
    speed: np.ndarray    # (N,)
    tasks: np.ndarray    # (M, 2)
    reward: np.ndarray   # (M,)
    L: int = 3
    lam: float = 0.9

    @property
    def N(self):
        return len(self.agents)

    @property
    def M(self):
        return len(self.tasks)


def random_instance(N, M, rng, L=3, lam=0.9):
    return Instance(rng.random((N, 2)) * 10, 0.5 + rng.random(N), rng.random((M, 2)) * 10,
                    1.0 + rng.random(M), L, lam)


def path_value(inst: Instance, i: int, path) -> float:
    pos, t, v = inst.agents[i], 0.0, 0.0
    for j in path:
        t += np.linalg.norm(inst.tasks[j] - pos) / inst.speed[i]
        pos = inst.tasks[j]
        v += inst.reward[j] * inst.lam ** t
    return float(v)


def bundle_value(inst: Instance, i: int, tasks) -> tuple[float, tuple]:
    best, arg = 0.0, ()
    for perm in itertools.permutations(tasks):
        v = path_value(inst, i, perm)
        if v > best:
            best, arg = v, perm
    return best, arg


def total(inst: Instance, paths) -> float:
    return sum(path_value(inst, i, p) for i, p in enumerate(paths))


def is_conflict_free(inst: Instance, paths) -> bool:
    flat = [j for p in paths for j in p]
    return len(flat) == len(set(flat)) and all(len(p) <= inst.L for p in paths)


# --------------------------------------------------------------------------- exact
def exact(inst: Instance):
    """Set-partition DP over task subsets: f_{k+1}[mask | S] = max f_k[mask] + v_k(S).

    O(N * 2^M * sum_{l<=L} C(M, l)); exact for the small instances used as a reference.
    """
    N, M = inst.N, inst.M
    subsets = [s for l in range(inst.L + 1) for s in itertools.combinations(range(M), l)]
    smask = np.array([sum(1 << j for j in s) for s in subsets])
    idx = np.arange(1 << M)
    f = np.full(1 << M, -np.inf)
    f[0] = 0.0
    choice = []
    for i in range(N):
        vals = np.array([bundle_value(inst, i, s)[0] for s in subsets])
        g = np.full(1 << M, -np.inf)
        arg = np.full(1 << M, -1)
        for k, (sm, v) in enumerate(zip(smask, vals)):
            ok = ((idx & sm) == 0) & np.isfinite(f)
            src = idx[ok]
            cand = f[src] + v
            dst = src | sm
            better = cand > g[dst]
            g[dst[better]] = cand[better]
            arg[dst[better]] = k
        choice.append(arg)
        f = g
    mask = int(np.argmax(f))
    best = float(f[mask])
    paths = [None] * N
    for i in range(N - 1, -1, -1):
        s = subsets[choice[i][mask]]
        paths[i] = bundle_value(inst, i, s)[1]
        mask &= ~int(smask[choice[i][mask]])
    return best, paths


# --------------------------------------------------------------------------- marginal gains
def best_insertion(inst: Instance, i: int, path, j):
    """Marginal gain of inserting task j at its best position in agent i's path."""
    base = path_value(inst, i, path)
    best, arg = -np.inf, None
    for k in range(len(path) + 1):
        new = list(path[:k]) + [j] + list(path[k:])
        g = path_value(inst, i, new) - base
        if g > best:
            best, arg = g, new
    return best, arg


def sequential_greedy(inst: Instance):
    """Sequential greedy allocation (SGA): repeatedly award the single (agent, task) pair with the
    largest marginal gain. Centralised; this is what a sequential single-item auction computes."""
    paths = [[] for _ in range(inst.N)]
    free = set(range(inst.M))
    while free:
        best = (0.0, None, None, None)
        for i in range(inst.N):
            if len(paths[i]) >= inst.L:
                continue
            for j in sorted(free):
                g, new = best_insertion(inst, i, paths[i], j)
                if g > best[0] + 1e-12:
                    best = (g, i, j, new)
        if best[1] is None:
            break
        paths[best[1]] = best[3]
        free.discard(best[2])
    return paths


def contract_net(inst: Instance, rng):
    """Online Contract Net: tasks announced one at a time in random order; each agent with spare
    capacity bids its marginal gain; the best bid wins; no re-allocation. Returns (paths, messages)."""
    paths = [[] for _ in range(inst.N)]
    msgs = 0
    for j in rng.permutation(inst.M):
        cand = [i for i in range(inst.N) if len(paths[i]) < inst.L]
        msgs += 2 * len(cand)
        best = (0.0, None, None)
        for i in cand:
            g, new = best_insertion(inst, i, paths[i], j)
            if g > best[0]:
                best = (g, i, new)
        if best[1] is not None:
            paths[best[1]] = best[2]
            msgs += 1
    return paths, msgs


# --------------------------------------------------------------------------- CBBA
def graph(kind: str, N: int, rng=None, radius: float = 0.45):
    A = np.zeros((N, N), bool)
    if kind == "complete":
        A[:] = True
    elif kind == "line":
        for i in range(N - 1):
            A[i, i + 1] = True
    elif kind == "ring":
        for i in range(N):
            A[i, (i + 1) % N] = True
    elif kind == "star":
        A[0, 1:] = True
    elif kind == "random":
        while True:
            P = rng.random((N, 2))
            A = np.linalg.norm(P[:, None] - P[None], axis=-1) < radius
            np.fill_diagonal(A, False)
            if diameter(A | A.T) < np.inf:
                break
    else:
        raise ValueError(kind)
    A = A | A.T
    np.fill_diagonal(A, False)
    return A


def diameter(A) -> float:
    N = len(A)
    D = np.full((N, N), np.inf)
    for s in range(N):
        D[s, s] = 0
        frontier, d = [s], 0
        while frontier:
            d += 1
            nxt = []
            for u in frontier:
                for v in np.flatnonzero(A[u]):
                    if D[s, v] == np.inf:
                        D[s, v] = d
                        nxt.append(v)
            frontier = nxt
    return float(D.max())


NONE = -1


def _beats(y1, z1, y2, z2):
    """Bid (y1 by z1) outranks (y2 by z2): higher bid, ties to the lower agent id."""
    if z2 == NONE:
        return z1 != NONE
    return y1 > y2 + 1e-12 or (abs(y1 - y2) <= 1e-12 and z1 != NONE and z1 < z2)


def cbba(inst: Instance, A, max_rounds: int = 1000):
    """Consensus-Based Bundle Algorithm (Choi, Brunet & How 2009), synchronous rounds.

    Each round: (1) every agent greedily extends its bundle with the tasks where its marginal gain beats
    the winning bid it knows of; (2) agents exchange (winning bids y, winners z, timestamps s) with
    neighbours and resolve conflicts with CBBA's decision table; (3) an agent that was outbid on a task
    drops it and every task it added after it (later bids depended on it).

    Bids are "warped" to be non-increasing along a bundle (Johnson et al. 2011), which is what CBBA's
    convergence proof needs when marginal gains are not diminishing.
    Returns (paths, rounds, messages, converged).
    """
    N, M = inst.N, inst.M
    y = np.zeros((N, M))
    z = np.full((N, M), NONE)
    s = np.zeros((N, N))
    bundles = [[] for _ in range(N)]
    paths = [[] for _ in range(N)]
    nbrs = [np.flatnonzero(A[i]) for i in range(N)]
    msgs = 0
    stable = 0
    prev = None
    for rnd in range(1, max_rounds + 1):
        # ---- phase 1: bundle construction
        for i in range(N):
            while len(bundles[i]) < inst.L:
                best = (0.0, None, None)
                cap = y[i, bundles[i][-1]] if bundles[i] else np.inf
                for j in range(M):
                    if j in bundles[i]:
                        continue
                    g, new = best_insertion(inst, i, paths[i], j)
                    g = min(g, cap)
                    if g > 0 and _beats(g, i, y[i, j], z[i, j]) and g > best[0]:
                        best = (g, j, new)
                if best[1] is None:
                    break
                g, j, new = best
                bundles[i].append(j)
                paths[i] = new
                y[i, j], z[i, j] = g, i
        # ---- phase 2: consensus (everyone reads the neighbours' state from the start of the phase)
        np.fill_diagonal(s, rnd)
        y0, z0, s0 = y.copy(), z.copy(), s.copy()
        for i in range(N):
            for k in nbrs[i]:
                msgs += 1
                s[i, k] = rnd
                for j in range(M):
                    _resolve(i, k, j, y, z, s, y0, z0, s0)
            others = [m for m in range(N) if m != i and m not in nbrs[i]]
            for m in others:
                if len(nbrs[i]):
                    s[i, m] = max(s[i, m], s0[nbrs[i], m].max())
        # ---- phase 3: release outbid tasks and everything added after them
        for i in range(N):
            lost = [n for n, j in enumerate(bundles[i]) if z[i, j] != i]
            if lost:
                n0 = lost[0]
                for j in bundles[i][n0 + 1:]:
                    if z[i, j] == i:
                        y[i, j], z[i, j] = 0.0, NONE
                drop = set(bundles[i][n0:])
                bundles[i] = bundles[i][:n0]
                paths[i] = [j for j in paths[i] if j not in drop]
        state = (y.copy(), z.copy(), [list(b) for b in bundles])
        changed = prev is None or not (np.array_equal(state[0], prev[0]) and np.array_equal(state[1], prev[1])
                                       and state[2] == prev[2])
        prev = state
        agree = all(np.array_equal(z[i], z[0]) for i in range(N))
        consistent = agree and all(sorted(bundles[i]) == sorted(np.flatnonzero(z[0] == i).tolist())
                                   for i in range(N))
        stable = stable + 1 if (consistent and not changed) else 0
        if stable >= 1:
            return paths, rnd, msgs, True
    return paths, max_rounds, msgs, False


def _resolve(i, k, j, y, z, s, y0, z0, s0):
    """CBBA receiver rules (Choi et al. 2009, Table 1). Receiver i, sender k, task j."""
    zk, yk = z0[k, j], y0[k, j]
    zi, yi = z[i, j], y[i, j]

    def update():
        y[i, j], z[i, j] = yk, zk

    def reset():
        y[i, j], z[i, j] = 0.0, NONE

    def newer(m):  # sender has more recent information about agent m than the receiver
        return s0[k, m] > s[i, m]

    if zk == k:
        if zi == i:
            if _beats(yk, zk, yi, zi):
                update()
        elif zi == k:
            update()
        elif zi == NONE:
            update()
        else:
            if newer(zi) or _beats(yk, zk, yi, zi):
                update()
    elif zk == i:
        if zi == k:
            reset()
        elif zi not in (i, NONE) and newer(zi):
            reset()
    elif zk != NONE:  # sender thinks a third agent m wins
        m = zk
        if zi == i:
            if newer(m) and _beats(yk, zk, yi, zi):
                update()
        elif zi == k:
            if newer(m):
                update()
            else:
                reset()
        elif zi == m:
            if newer(m):
                update()
        elif zi == NONE:
            if newer(m):
                update()
        else:
            n = zi
            if newer(m) and newer(n):
                update()
            elif newer(m) and _beats(yk, zk, yi, zi):
                update()
            elif newer(n) and not newer(m):
                reset()
    else:  # sender knows no winner
        if zi == k:
            update()
        elif zi not in (i, NONE) and newer(zi):
            update()
