# game theory: course project

> Taras Ryba, Nazarii Dizhak

Replication of R. Porter, E. Nudelman, Y. Shoham, *Simple Search Methods for Finding a Nash Equilibrium*, AAAI-04.
We implement both algorithms from the paper and a Lemke–Howson baseline, check that they return correct equilibria, and rerun scaled-down versions of the experiments in the paper's Figures 1 and 2. We add one study the paper does not have: an ablation of the two search heuristics.

## Layout

```
src/nesearch/
  games.py          Game (payoffs, expected payoffs, regret, is_nash) + 10 GAMUT-style generators
  pns.py            PNS: Algorithm 1 (2 players) and Algorithm 2 + IRSDS (n players)
  lemke_howson.py   LemkeHowson: 2-player baseline
tests/              41 tests (pytest)
experiments/        run_experiments.py -> results/*.csv,  make_plots.py -> figures/*.png
figures/            figures from the full run reported below
```

```bash
pip install -r requirements.txt
pytest                                           # ~20 s
python experiments/run_experiments.py            # full run, ~35 min on 2 cores
QUICK=1 python experiments/run_experiments.py    # smoke test, ~15 s
python experiments/make_plots.py                 # figures/ + results/summary.md
```

```python
from nesearch import Game, PNS, LemkeHowson
game = Game.random((50, 50), rng)
solver = PNS(game)                 # order="lex" / prune=False switch the heuristics off
profile = solver.solve()           # list of mixed strategies; solver.n_feas, solver.n_visited
```

## Implementation notes

| Paper | Code | Notes |
|---|---|---|
| Feasibility Program 1, n = 2 | `PNS._feasible2` | The LP splits into two independent halves: player 1's indifference conditions fix player 2's mixture and vice versa. When the supports have equal size and the indifference system is non-singular, it is solved directly as a square linear system, which is exactly equivalent to the LP. Otherwise we use HiGHS; the paper used CPLEX. |
| Feasibility Program 1, n > 2 | `PNS._feasible_n` | Non-linear. We use SLSQP with 3 restarts; the paper used AMPL+MINOS. Both are local solvers. |
| Conditional dominance (Def. 2) | `dominated`, `dominated_mask` | strict dominance against the opponents' remaining actions |
| Algorithm 1 | `PNS._solve2` | size profiles ordered by (\|x1−x2\|, x1+x2) |
| Algorithm 2, Procedures 1–2 | `PNS._solve_n`, `_backtrack`, `_irsds` | size profiles ordered by (Σxi, max−min) |
| Lemke–Howson | `LemkeHowson` | Tableau pivoting with a lexicographic ratio test, so degenerate games don't cycle |

A run counts as "solved" only if `Game.is_nash` accepts it: maximum regret at most 1e-6 × the payoff scale. `test_pruning_never_skips_an_equilibrium` brute-forces every support pair and checks that Algorithm 1 stops at the first size profile, in its own order, that contains an equilibrium.

### Differences from the paper's setup
* **Scale.** The paper used 300 actions, 100 games per distribution and an 1800 s limit, in C/CPLEX. We use 50 actions, 20 games and a 10 s limit, in Python. Compare relative behaviour only, not absolute times.
* **Games.** GAMUT was not used. The generators re-implement 10 of the paper's 24 distributions (D1, D5–D8, D13, D14, D18, D19, D23, D24) from their descriptions, plus a covariance game with ρ = −0.5.
* **Baselines.** Gambit was not used, so there is no Simplicial Subdivision or Govindan–Wilson. For n players we compare Algorithm 2 with and without IRSDS. Our Lemke–Howson has no preprocessing step that removes weakly dominated strategies.

## Results

### Exp 1: two-player distributions — `figures/fig1abc_two_player_distributions.png` (paper Fig. 1a–c)
* Algorithm 1 has the lower median runtime on Bertrand, D6, D7, Uniform and Location games, from 3× to over 1000× faster. On games with a pure NE that both solve in about 1 ms, Lemke–Howson is marginally faster; that gap is overhead.
* Every equilibrium Algorithm 1 found was 1×1 or 2×2, and 7 of the 11 distributions gave only pure equilibria (`fig_support_sizes.png`). This is the paper's central observation.
* **Our results differ from the paper here.** On games with ρ = −0.5, Algorithm 1 solved 5% of instances while Lemke–Howson solved 100% (about 0.4 s). On D6, Algorithm 1 solved 75% and Lemke–Howson 100%.

### Exp 2: covariance sweep — `figures/fig1d_covariance_sweep.png` (paper Fig. 1d)

| ρ | [0.3, 1) | [0, 0.3) | [−0.3, 0) | [−0.6, −0.3) | [−1, −0.6) |
|---|---|---|---|---|---|
| Alg 1 solved | 100% | 100% | 96% | 53% | 0% |
| LH solved | 100% | 100% | 100% | 100% | 100% |

The sharp transition for Algorithm 1 is reproduced. The paper's matching transition for Lemke–Howson, shifted by about +0.3, is **not** reproduced. At 30 actions Lemke–Howson stays under 0.1 s for every ρ. The likely reason is game size: low ρ produces larger supports, the number of supports grows combinatorially with the number of actions, and our games are 10× smaller than the paper's.

### Exp 3: scaling with the number of actions — `figures/fig1e_scaling_actions.png` (paper Fig. 1e)

| actions | 50 | 100 | 200 | 300 | 400 |
|---|---|---|---|---|---|
| Alg 1 mean s | 0.006 | 0.014 | 0.31 | 0.38 | 1.0 |
| LH mean s (30 s cap) | 0.018 | 0.43 | 6.0 | 17.8 | 27.7 |
| LH solved | 100% | 100% | 83% | 67% | 17% |

Replicated: Algorithm 1 solves every game and is 1–2 orders of magnitude faster.

### Exp 4 (our addition): ablation of the heuristics — `figures/fig_ablation_heuristics.png`
Mean number of feasibility programs solved, 40 games per distribution:

| distribution | Alg 1 | order, no pruning | pruning, lex order | plain enumeration |
|---|---|---|---|---|
| Uniform, 25 actions | **3.6** | 8393 | 3.6 | 3907 (solves 60%) |
| Cov ρ=0, 20 actions | **42.5** | 11889 | 67.6 | 2689 (solves 70%) |
| Cov ρ=−0.3, 12 actions | **1253** | 31391 | 1699 | 4003 (solves 38%) |

Conditional-dominance pruning does most of the work, cutting feasibility calls by 25–2300×. The small-and-balanced ordering adds a 2.5–12× wall-clock gain once equilibria are mixed, because it visits 2–3× fewer support pairs.

### Exp 5–6: n players — `figures/fig2ab_n_player_distributions.png`, `figures/fig2d_scaling_players.png` (paper Fig. 2)
* **4 players, 4 actions.** Algorithm 2 solves 100% of games on 7 of the 9 distributions; the hard ones are D7 (80%) and D6 (70%). IRSDS keeps the median number of feasibility programs at 1–11, compared with up to 428 without it. Without IRSDS fewer games are solved on Polymatrix, Uniform, D6 and D7.
* **3–7 players, 3 actions.** IRSDS clearly helps up to 5 players. For example, on Uniform games with 5 players it solves 100% (vs 33%) in 8.5 s (vs 20 s). With 6–7 players, mostly only games with a pure equilibrium are solved within 30 s, because each mixed support needs a non-linear solve. This matches the paper's remark that most of its runtime went to AMPL/MINOS. With 6 games per point these curves are noisy; all games sampled at 4 players happened to have a pure equilibrium.

### Conclusions
1. **Replicated:** support search finds equilibria in milliseconds on most structured and random games, because almost all of them have a 1×1 or 2×2 equilibrium. It scales much better than Lemke–Howson in the number of actions, and low or negative payoff correlation is its hard case.
2. **Not replicated at our scale:** Lemke–Howson also failing on negatively correlated games. In our experiments it is robust exactly where support search fails, so the two methods complement each other.
3. **New:** the ablation shows that pruning provides most of the speed-up and the small-and-balanced ordering adds a further gain on mixed equilibria.
