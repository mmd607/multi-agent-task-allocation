# Multi-agent task allocation

How should a team of **distinct agents** (different positions, speeds and skills) split a set of tasks
between them? This repository implements the classic answers from scratch in NumPy and SciPy:
centralized optimization, market mechanisms, decentralized consensus and game theory. Each one is
measured against an **exact optimum** and checked against the **guarantee theory gives it**.

No LLMs, no APIs: the "agents" are decision-makers in the multi-agent-systems sense, and everything
runs on a CPU in about a minute.

![benchmark](docs/benchmark.png)

## The four ways to split the work

| Family | Method | Who decides | What theory promises | Exact reference |
|---|---|---|---|---|
| Centralized | Hungarian / Jonker-Volgenant | one planner sees all utilities | optimal, O(n³) | brute force (tests) |
| Centralized | greedy best pair | one planner | ≥ ½ · optimum for weighted matching | Hungarian |
| Market | Bertsekas auction (+ ε-scaling) | each agent bids for its best task; prices rise | within (n+m)·ε of optimum; exact on integer data when ε < 1/(n+m) | Hungarian |
| Market | Contract Net Protocol | a manager announces tasks online, agents bid, best bid wins | nothing in the worst case (online, no re-allocation) | Hungarian / DP |
| Consensus | CBBA (Choi, Brunet & How 2009) | every agent builds a bundle; neighbours resolve conflicts over a network | conflict-free agreement; with diminishing marginal gains it reproduces sequential greedy (≥ ½ · optimum) | exact set-partition DP |
| Game theory | selfish agents with designed pay | each agent picks its own task | marginal-contribution pay ⇒ potential game, every Nash equilibrium ≥ ½ · optimum (Vetta 2002) | enumeration of all Mᴺ joint actions |

## Problems

* **One task per agent** (`matching.py`): agents and tasks in the unit square;
  `u_ij = reward_j · (skill_i · need_j) − 0.5 · distance_ij`. An agent may stay idle.
* **Several tasks per agent** (`bundles.py`): each agent drives a route through up to L = 3 tasks.
  A task pays `r_j · 0.9^(arrival time)`, so an agent's bundle value depends on the visiting order and on what
  else it does. The exact optimum is a dynamic program over task subsets:
  `f_{k+1}[mask ∪ S] = max f_k[mask] + v_k(S)`.
* **Coverage game** (`games.py`): agents may share a task. Agent i succeeds at task j with probability p_ij,
  and the task pays r_j if anyone succeeds: `W = Σ_j r_j (1 − Π_{i on j}(1 − p_ij))`. This welfare is submodular.
  Agents are paid in one of three ways:
  * `marginal`: what the agent adds to the team (the wonderful-life utility);
  * `share`: an equal share of its task's value;
  * `selfish`: its stand-alone value r_j · p_ij.

## Results (measured on a laptop CPU; `docs/results.json`)

**(a) One task per agent:** welfare as a fraction of the Hungarian optimum, 30 random instances per size.

| agents = tasks | greedy (mean / worst) | auction, ε-scaling | Contract Net, online (mean / worst) |
|---|---|---|---|
| 10 | 0.956 / 0.894 | **1.000** | 0.835 / 0.697 |
| 50 | 0.957 / 0.938 | **1.000** | 0.881 / 0.850 |
| 200 | 0.966 / 0.959 | **1.000** | 0.887 / 0.865 |

The test suite also includes the textbook instance where greedy gets exactly ½ + δ of the optimum, so the
½ guarantee is tight.

**(b) Auction ε versus the bound** (n = m = 50, 20 instances):
* The welfare gap stays one to two orders of magnitude below the guarantee (n+m)·ε for every ε from 10⁻⁴ to 1.
* At ε ≤ 3·10⁻⁴ the auction is exactly optimal.
* With integer utilities and ε = 0.99/(n+m) it hit the exact optimum in **20/20** instances, as the theorem says.
* Smaller ε costs more bids (messages): 100 bids at ε = 1, 1,448 at ε = 10⁻⁴.

**(c) Routes with up to 3 tasks** (4 agents, 10 tasks, 100 instances, against the exact DP):

| method | mean | worst | messages |
|---|---|---|---|
| sequential greedy (centralized) | 0.974 | 0.898 | — |
| CBBA over a ring network | 0.973 | 0.898 | 51 |
| Contract Net, tasks arriving online | 0.954 | 0.837 | 79 |
| random feasible allocation | 0.467 | 0.259 | — |

CBBA ended in **exactly** the centralized greedy allocation in 94/100 instances, using only messages
between neighbours.

**(e) CBBA on different networks** (10 agents, 20 tasks, 30 instances each): all 150 runs converged to a
conflict-free allocation. Rounds to agreement grow with the network diameter:

| topology | diameter | rounds (mean / max) | messages |
|---|---|---|---|
| complete | 1 | 5.4 / 8 | 489 |
| star | 2 | 9.3 / 15 | 167 |
| random geometric | 3.8 | 11.4 / 20 | 446 |
| ring | 5 | 17.2 / 30 | 344 |
| line | 9 | 23.7 / 38 | 427 |

**(f) Selfish agents** (6 agents, 4 tasks, 200 random games; every pure equilibrium found by enumerating
all 4,096 joint actions):

| pay rule | price of anarchy (mean / min) | price of stability (mean) | worst game found by search |
|---|---|---|---|
| marginal contribution | 0.887 / 0.741 | **1.000** | 0.605 (theory: ≥ 0.5) |
| equal share | 0.802 / 0.699 | 0.969 | 0.610 |
| selfish stand-alone | 0.787 / 0.372 | 0.787 | **0.237** (≈ 1/M: all agents pile onto one task) |

Paying each agent its marginal contribution makes team welfare the game's potential:
* The best equilibrium is always the optimum (price of stability = 1).
* The worst one never fell below the ½ bound, even under adversarial search.

Because it is a potential game, learning dynamics converge:
* Best-response dynamics converged in 100/100 games, but they get stuck in a suboptimal equilibrium:
  they reached the optimum in only 36%.
* Annealed log-linear learning concentrates on potential maximizers (Blume 1993). It reached the exact
  optimum in 72% of games, with a mean of 0.998 · optimum.

## Honest caveats

* **ε-scaling did not save bids here.** On these dense random instances the plain auction already converges
  quickly: 1,448 bids versus 3,650 with scaling at ε = 10⁻⁴. Scaling pays off on problems with long
  "price wars" between near-identical agents, which these instances don't have. Both are reported.
* **The auction is pure Python** (one bid per loop iteration), so it is about 60× slower than SciPy's
  compiled Hungarian solver at n = 200. The comparison of interest is welfare and messages, not wall-clock.
* **CBBA = greedy in 94%, not 100%.** Route scores with time discounting do not always have diminishing
  marginal gains. Bids are therefore "warped" to be non-increasing along a bundle (Johnson et al. 2011) so that
  CBBA still converges, and that warping occasionally changes the outcome. The ½ guarantee assumes diminishing
  marginal gains, so for these route scores it is a reference line, not a proven bound.
* Small instances (4 agents × 10 tasks; 6 agents × 4 tasks) keep the exact references exact. Larger
  problems would need MILP solvers and bounds instead of enumeration.
* CBBA runs in synchronous rounds with reliable links. Asynchrony and message loss are not modelled.

## Run it

```bash
pip install -e ".[dev]"
pytest -q                                  # 21 tests, ~2 s
python -m taskalloc benchmark              # full run, ~1 min on a laptop CPU
python -m taskalloc benchmark --quick      # smoke test
python -m taskalloc benchmark --only games # re-run one stage and merge into docs/results.json
```

The tests check each guarantee directly:
* Hungarian matches brute force, including idle agents.
* Greedy is ≥ ½ · optimum, and the ½ is tight.
* The auction gap is ≤ (n+m)·ε, and the auction is exact on integer data, with and without ε-scaling.
* The exact bundle DP matches brute force.
* CBBA is conflict-free and equals sequential greedy on four topologies, and equals greedy matching when L = 1.
* Marginal pay is an exact potential.
* The price of anarchy is ≥ ½ and the price of stability = 1 under marginal pay.
* Selfish pay has a bad equilibrium.
* Log-linear learning finds the optimum.

## Layout

```
src/taskalloc/
  matching.py     Hungarian, greedy, Bertsekas auction (+ ε-scaling), Contract Net
  bundles.py      route-valued bundles, exact subset DP, sequential greedy, Contract Net, CBBA (full decision table)
  games.py        coverage game, 3 pay rules, Nash enumeration, PoA/PoS, best response, log-linear learning
  experiments.py  benchmark stages: matching, auction, bundles, cbba, games
  cli.py          `python -m taskalloc benchmark`, figure
```

## References

* H. W. Kuhn (1955), *The Hungarian method for the assignment problem*.
* D. P. Bertsekas (1988), *The auction algorithm: a distributed relaxation method for the assignment problem*.
* R. G. Smith (1980), *The Contract Net Protocol*.
* H.-L. Choi, L. Brunet, J. P. How (2009), *Consensus-based decentralized auctions for robust task allocation*.
* L. Johnson, H.-L. Choi, S. Ponda, J. P. How (2011), *Allowing non-submodular score functions in distributed task allocation*.
* A. Vetta (2002), *Nash equilibria in competitive societies*.
* D. Monderer, L. Shapley (1996), *Potential games*.
* L. Blume (1993), *The statistical mechanics of strategic interaction*.
* J. R. Marden, A. Wierman (2013), *Distributed welfare games*.

MIT license.
