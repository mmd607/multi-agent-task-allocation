"""Benchmark stages. Each returns a JSON-able dict; cli.py stores them in docs/results.json."""
from __future__ import annotations

import time

import numpy as np

from . import bundles as B
from . import games as G
from . import matching as Mt


def _t(f, *a, **k):
    t = time.perf_counter()
    out = f(*a, **k)
    return out, time.perf_counter() - t


def stage_matching(quick, log):
    sizes = [10, 25] if quick else [10, 25, 50, 100, 200]
    reps = 3 if quick else 30
    out = {}
    for n in sizes:
        rows = {k: dict(ratio=[], seconds=[], messages=[]) for k in
                ("Hungarian", "greedy", "auction (eps-scaling)", "Contract Net (online)")}
        for rep in range(reps):
            rng = np.random.default_rng(1000 * n + rep)
            U = Mt.random_instance(n, n, rng)
            a, s = _t(Mt.hungarian, U)
            opt = Mt.welfare(U, a)
            rows["Hungarian"]["ratio"].append(1.0)
            rows["Hungarian"]["seconds"].append(s)
            rows["Hungarian"]["messages"].append(0)
            a, s = _t(Mt.greedy, U)
            rows["greedy"]["ratio"].append(Mt.welfare(U, a) / opt)
            rows["greedy"]["seconds"].append(s)
            rows["greedy"]["messages"].append(0)
            (a, _, bids), s = _t(Mt.auction_scaled, U, 1e-3 / (2 * n))
            rows["auction (eps-scaling)"]["ratio"].append(Mt.welfare(U, a) / opt)
            rows["auction (eps-scaling)"]["seconds"].append(s)
            rows["auction (eps-scaling)"]["messages"].append(bids)
            (a, msgs), s = _t(Mt.contract_net, U, rng)
            rows["Contract Net (online)"]["ratio"].append(Mt.welfare(U, a) / opt)
            rows["Contract Net (online)"]["seconds"].append(s)
            rows["Contract Net (online)"]["messages"].append(msgs)
        out[str(n)] = rows
        log(f"  n={n:4d} " + "  ".join(f"{k}: {np.mean(v['ratio']):.4f}" for k, v in rows.items()))
    return dict(sizes=sizes, rows=out)


def stage_auction(quick, log):
    n = 20 if quick else 50
    reps = 3 if quick else 20
    epss = np.logspace(-4, 0, 5 if quick else 9).tolist()
    plain = {"gap": [], "bids": []}
    scaled = {"gap": [], "bids": []}
    for eps in epss:
        g1, b1, g2, b2 = [], [], [], []
        for rep in range(reps):
            U = Mt.random_instance(n, n, np.random.default_rng(rep))
            opt = Mt.welfare(U, Mt.hungarian(U))
            a, _, b = Mt.auction(U, eps)
            g1.append(opt - Mt.welfare(U, a))
            b1.append(b)
            a, _, b = Mt.auction_scaled(U, eps)
            g2.append(opt - Mt.welfare(U, a))
            b2.append(b)
        plain["gap"].append(g1)
        plain["bids"].append(b1)
        scaled["gap"].append(g2)
        scaled["bids"].append(b2)
        log(f"  eps={eps:.0e}  max gap {max(g1):.2e} / {max(g2):.2e} scaled (bound (n+m)*eps={2 * n * eps:.2e})  bids {np.mean(b1):9.0f} "
            f"plain / {np.mean(b2):7.0f} scaled")
    # integer utilities: eps < 1/n must give the exact optimum
    exact = 0
    for rep in range(reps):
        U = Mt.random_instance(n, n, np.random.default_rng(500 + rep), integer=True)
        a, _, _ = Mt.auction_scaled(U, 0.99 / (2 * n))
        exact += abs(Mt.welfare(U, a) - Mt.welfare(U, Mt.hungarian(U))) < 1e-9
    log(f"  integer utilities, eps = 0.99/(n+m): exact optimum in {exact}/{reps}")
    return dict(n=n, eps=epss, plain=plain, scaled=scaled, integer_exact=int(exact), integer_reps=reps)


def stage_bundles(quick, log):
    N, M, L = (3, 7, 2) if quick else (4, 10, 3)
    reps = 5 if quick else 100
    res = {k: [] for k in ("sequential greedy", "CBBA (ring network)", "Contract Net (online)", "random")}
    msgs = {"CBBA (ring network)": [], "Contract Net (online)": []}
    same, secs = 0, []
    for rep in range(reps):
        rng = np.random.default_rng(rep)
        inst = B.random_instance(N, M, rng, L=L)
        (opt, _), s = _t(B.exact, inst)
        secs.append(s)
        sga = B.sequential_greedy(inst)
        res["sequential greedy"].append(B.total(inst, sga) / opt)
        paths, rounds, m, ok = B.cbba(inst, B.graph("ring", N))
        res["CBBA (ring network)"].append(B.total(inst, paths) / opt)
        msgs["CBBA (ring network)"].append(m)
        same += sorted(map(tuple, paths)) == sorted(map(tuple, sga))
        cn, m = B.contract_net(inst, rng)
        res["Contract Net (online)"].append(B.total(inst, cn) / opt)
        msgs["Contract Net (online)"].append(m)
        owner = rng.integers(-1, N, M)          # random feasible allocation as a floor
        rp = [[] for _ in range(N)]
        for j in rng.permutation(M):
            if owner[j] >= 0 and len(rp[owner[j]]) < L:
                rp[owner[j]].append(int(j))
        res["random"].append(B.total(inst, rp) / opt)
    for k, v in res.items():
        log(f"  {k:24s} mean {np.mean(v):.4f}  worst {np.min(v):.4f}")
    log(f"  CBBA == sequential greedy in {same}/{reps};  exact DP {np.mean(secs):.2f}s per instance")
    return dict(N=N, M=M, L=L, ratio=res, messages=msgs, cbba_equals_sga=int(same), reps=reps,
                exact_seconds=float(np.mean(secs)))


def stage_cbba(quick, log):
    N, M = (5, 8) if quick else (10, 20)
    reps = 3 if quick else 30
    out = {}
    for kind in ("complete", "star", "random", "ring", "line"):
        rows = dict(rounds=[], messages=[], diameter=[], equals_sga=0, converged=0)
        for rep in range(reps):
            rng = np.random.default_rng(rep)
            inst = B.random_instance(N, M, rng, L=3)
            A = B.graph(kind, N, rng)
            paths, rounds, m, ok = B.cbba(inst, A)
            rows["rounds"].append(rounds)
            rows["messages"].append(m)
            rows["diameter"].append(B.diameter(A))
            rows["converged"] += ok
            rows["equals_sga"] += abs(B.total(inst, paths) - B.total(inst, B.sequential_greedy(inst))) < 1e-9
        out[kind] = rows
        log(f"  {kind:9s} diameter {np.mean(rows['diameter']):4.1f}  rounds {np.mean(rows['rounds']):5.1f} "
            f"(max {max(rows['rounds'])})  messages {np.mean(rows['messages']):6.0f}  "
            f"= greedy {rows['equals_sga']}/{reps}  converged {rows['converged']}/{reps}")
    return dict(N=N, M=M, reps=reps, topologies=out)


def stage_games(quick, log):
    N, M = (4, 3) if quick else (6, 4)
    reps = 10 if quick else 200
    out = {}
    for kind in G.UTILITIES:
        rs = [G.analyse(*G.random_game(N, M, np.random.default_rng(rep)), kind) for rep in range(reps)]
        worst, _ = G.adversarial_poa(kind, N, M, np.random.default_rng(7),
                                     iters=30 if quick else 400, restarts=2 if quick else 6)
        out[kind] = dict(poa=[x["poa"] for x in rs], pos=[x["pos"] for x in rs], n_ne=[x["n_ne"] for x in rs],
                         adversarial_poa=worst)
        log(f"  {kind:9s} PoA mean {np.nanmean(out[kind]['poa']):.3f} min {np.nanmin(out[kind]['poa']):.3f}  "
            f"PoS mean {np.nanmean(out[kind]['pos']):.3f}  adversarial PoA {worst:.3f}")
    dyn = {"best response": [], "log-linear learning": []}
    conv = 0
    for rep in range(10 if quick else 100):
        rng = np.random.default_rng(10_000 + rep)
        p, r = G.random_game(N, M, rng)
        w, ok = G.best_response(p, r, "marginal", rng)
        dyn["best response"].append(w)
        conv += ok
        dyn["log-linear learning"].append(G.log_linear(p, r, "marginal", rng, steps=500 if quick else 3000))
    for k, v in dyn.items():
        log(f"  dynamics {k:20s} mean W/OPT {np.mean(v):.4f}  reaches OPT {np.mean(np.array(v) > 1 - 1e-9):.2f}")
    return dict(N=N, M=M, utilities=out, dynamics=dyn, br_converged=conv)


STAGES = {"matching": stage_matching, "auction": stage_auction, "bundles": stage_bundles,
          "cbba": stage_cbba, "games": stage_games}


def run(only=None, quick=False, log=print):
    res, secs = {}, {}
    for name, f in STAGES.items():
        if only and name not in only:
            continue
        log(f"== {name}")
        t = time.time()
        res[name] = f(quick, log)
        secs[name] = time.time() - t
        log(f"   ({secs[name]:.0f}s)")
    res["seconds"] = secs
    return res
