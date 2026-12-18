import itertools

import numpy as np
import pytest

from taskalloc import bundles as B
from taskalloc import games as G
from taskalloc import matching as Mt


def brute_force_matching(U):
    n, m = U.shape
    best = 0.0
    for choice in itertools.product(range(-1, m), repeat=n):
        used = [c for c in choice if c >= 0]
        if len(used) == len(set(used)):
            best = max(best, sum(U[i, c] for i, c in enumerate(choice) if c >= 0))
    return best


@pytest.mark.parametrize("seed", range(5))
def test_hungarian_is_exact_and_allows_idle_agents(seed):
    rng = np.random.default_rng(seed)
    U = Mt.random_instance(4, 3, rng, travel=2.0)       # big travel cost -> some utilities negative
    a = Mt.hungarian(U)
    assert Mt.is_feasible(a)
    assert Mt.welfare(U, a) == pytest.approx(brute_force_matching(U))


def test_greedy_half_approximation_is_tight():
    d = 1e-3
    U = np.array([[1 + d, 1.0], [1.0, 0.0]])
    assert Mt.welfare(U, Mt.greedy(U)) == pytest.approx(1 + d)
    assert Mt.welfare(U, Mt.hungarian(U)) == pytest.approx(2.0)
    for seed in range(20):
        U = Mt.random_instance(12, 12, np.random.default_rng(seed))
        assert Mt.welfare(U, Mt.greedy(U)) >= 0.5 * Mt.welfare(U, Mt.hungarian(U))


@pytest.mark.parametrize("eps", [1e-3, 1e-2, 1e-1])
def test_auction_within_K_eps(eps):
    for seed in range(5):
        U = Mt.random_instance(15, 12, np.random.default_rng(seed))
        a, _, _ = Mt.auction(U, eps)
        assert Mt.is_feasible(a)
        gap = Mt.welfare(U, Mt.hungarian(U)) - Mt.welfare(U, a)
        assert -1e-9 <= gap <= (15 + 12) * eps + 1e-9


def test_auction_exact_on_integer_data_and_scaling_agrees():
    for seed in range(5):
        U = Mt.random_instance(10, 10, np.random.default_rng(seed), integer=True)
        opt = Mt.welfare(U, Mt.hungarian(U))
        a, _, _ = Mt.auction(U, 0.99 / 20)
        assert Mt.welfare(U, a) == pytest.approx(opt)
        a, _, _ = Mt.auction_scaled(U, 0.99 / 20)
        assert Mt.welfare(U, a) == pytest.approx(opt)


def test_contract_net_feasible_and_counts_messages():
    U = Mt.random_instance(5, 5, np.random.default_rng(0))
    a, msgs = Mt.contract_net(U, np.random.default_rng(1))
    assert Mt.is_feasible(a) and msgs >= 5


def test_exact_bundle_dp_matches_brute_force():
    inst = B.random_instance(3, 5, np.random.default_rng(3), L=2)
    best = 0.0
    for owner in itertools.product(range(-1, 3), repeat=5):
        sets = [[j for j in range(5) if owner[j] == i] for i in range(3)]
        if all(len(s) <= 2 for s in sets):
            best = max(best, sum(B.bundle_value(inst, i, s)[0] for i, s in enumerate(sets)))
    opt, paths = B.exact(inst)
    assert opt == pytest.approx(best)
    assert B.total(inst, paths) == pytest.approx(best) and B.is_conflict_free(inst, paths)


@pytest.mark.parametrize("kind", ["complete", "line", "ring", "star"])
def test_cbba_converges_conflict_free_to_greedy(kind):
    for seed in range(4):
        inst = B.random_instance(5, 8, np.random.default_rng(seed), L=2)
        paths, rounds, msgs, ok = B.cbba(inst, B.graph(kind, 5))
        assert ok and B.is_conflict_free(inst, paths)
        assert B.total(inst, paths) == pytest.approx(B.total(inst, B.sequential_greedy(inst)))


def test_cbba_single_task_equals_greedy_matching():
    inst = B.random_instance(6, 6, np.random.default_rng(0), L=1)
    U = np.array([[B.path_value(inst, i, [j]) for j in range(6)] for i in range(6)])
    paths, *_ = B.cbba(inst, B.graph("line", 6))
    assign = np.array([p[0] if p else -1 for p in paths])
    assert Mt.welfare(U, assign) == pytest.approx(Mt.welfare(U, Mt.greedy(U)))


def test_marginal_utility_is_exact_potential():
    p, r = G.random_game(4, 3, np.random.default_rng(0))
    A = G.all_profiles(4, 3)
    W = G.welfare(p, r, A)
    U = G.utilities(p, r, A, "marginal")
    rng = np.random.default_rng(1)
    for _ in range(50):
        k, i, a = rng.integers(len(A)), rng.integers(4), rng.integers(3)
        b = A[k].copy()
        b[i] = a
        kb = int(np.ravel_multi_index(b, (3,) * 4))
        assert U[kb, i] - U[k, i] == pytest.approx(W[kb] - W[k])


def test_price_of_anarchy_bound_and_stability():
    for seed in range(20):
        p, r = G.random_game(5, 3, np.random.default_rng(seed))
        res = G.analyse(p, r, "marginal")
        assert res["poa"] >= 0.5 - 1e-9          # Vetta (2002): valid utility game
        assert res["pos"] == pytest.approx(1.0)  # potential maximiser = welfare optimum is an equilibrium


def test_selfish_pay_can_be_far_from_optimal():
    # three agents, three tasks; task 0 is slightly better for everyone, so all pile onto it
    p = np.full((3, 3), 0.99)
    r = np.array([1.05, 1.0, 1.0])
    res = G.analyse(p, r, "selfish")
    assert res["poa"] < 0.4


def test_log_linear_learning_finds_optimum():
    p, r = G.random_game(4, 3, np.random.default_rng(5))
    hits = [G.log_linear(p, r, "marginal", np.random.default_rng(s), steps=1500) for s in range(5)]
    assert np.mean(np.isclose(hits, 1.0)) >= 0.6
