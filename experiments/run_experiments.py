"""
Scaled-down replication of the experiments in Porter, Nudelman & Shoham (2004).

    python experiments/run_experiments.py [exp1 exp2 exp3 exp4 exp5 exp6]

Each experiment writes a CSV into results/.  Figures: experiments/make_plots.py

exp1  Fig 1(a)-(c): Alg 1 vs Lemke-Howson on 2-player distributions
exp2  Fig 1(d):     runtime vs covariance rho (2 players)
exp3  Fig 1(e):     scaling with #actions on Uniformly Random games
exp4  (ours)        ablation of Alg 1's heuristics: ordering x pruning
exp5  Fig 2(a)-(c): Alg 2 on n-player distributions (+ no-pruning ablation)
exp6  Fig 2(d):     Alg 2 scaling with #players
"""
import csv
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from nesearch import PNS, LemkeHowson  # noqa: E402
from nesearch.games import (TWO_PLAYER as TWO_PLAYER_DISTRIBUTIONS,  # noqa: E402
                            N_PLAYER as N_PLAYER_DISTRIBUTIONS, covariance_game,
                            uniform_random)

OUT = os.path.join(ROOT, "results")
os.makedirs(OUT, exist_ok=True)
WORKERS = max(1, os.cpu_count() or 1)

# ---- sizes (the paper: 300 actions, 100 games, 1800 s cap, C/CPLEX) ----
E1_ACTIONS, E1_GAMES, E1_TIMEOUT = 50, 20, 10
E2_ACTIONS, E2_POINTS, E2_TIMEOUT = 30, 80, 10
E3_SIZES, E3_GAMES, E3_TIMEOUT = [50, 100, 200, 300, 400], 6, 30
E4_GAMES, E4_TIMEOUT = 40, 10
E5_PLAYERS, E5_ACTIONS, E5_GAMES, E5_TIMEOUT = 4, 4, 10, 20
E6_PLAYERS, E6_ACTIONS, E6_GAMES, E6_TIMEOUT = [3, 4, 5, 6, 7], 3, 6, 30

if os.environ.get("QUICK"):      # smoke test: QUICK=1 python experiments/run_experiments.py
    E1_ACTIONS, E1_GAMES, E1_TIMEOUT = 10, 2, 2
    E2_ACTIONS, E2_POINTS, E2_TIMEOUT = 10, 6, 2
    E3_SIZES, E3_GAMES, E3_TIMEOUT = [20, 40], 2, 2
    E4_GAMES, E4_TIMEOUT = 2, 2
    E5_PLAYERS, E5_ACTIONS, E5_GAMES, E5_TIMEOUT = 3, 3, 1, 2
    E6_PLAYERS, E6_ACTIONS, E6_GAMES, E6_TIMEOUT = [3, 4], 2, 1, 2


class Run:
    """Runs a solver and records the outcome (timeouts are not errors here)."""
    def __init__(self, solver):
        self.profile, self.timed_out = None, False
        try:
            self.profile = solver.solve()
        except TimeoutError:
            self.timed_out = True
        self.time = solver.time
        self.feas_calls = getattr(solver, "n_feas", 0)
        self.supports_visited = getattr(solver, "n_visited", 0)


def algorithm1(game, **kw):
    return Run(PNS(game, **kw))


algorithm2 = algorithm1          # PNS dispatches on the number of players


def lemke_howson(game, timeout=None):
    return Run(LemkeHowson(game, timeout=timeout))


def row(game, alg, r, **kw):
    ok = r.profile is not None and game.is_nash(r.profile)
    sizes = None if r.profile is None else [int((p > 1e-9).sum()) for p in r.profile]
    return dict(game=game.name, alg=alg, time=r.time, timed_out=int(r.timed_out),
                solved=int(ok), feas_calls=r.feas_calls,
                supports_visited=r.supports_visited,
                support_sizes="x".join(map(str, sizes)) if sizes else "",
                **kw)


def save(name, rows):
    path = os.path.join(OUT, name)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    print(f"  -> {path} ({len(rows)} rows)", flush=True)


# ----------------------------------------------------------------- jobs
def job_exp1(args):
    dist, seed = args
    rng = np.random.default_rng(seed)
    g = TWO_PLAYER_DISTRIBUTIONS[dist](rng, 2, E1_ACTIONS)
    return [row(g, "Alg1", algorithm1(g, timeout=E1_TIMEOUT), dist=dist, seed=seed),
            row(g, "LH", lemke_howson(g, timeout=E1_TIMEOUT), dist=dist, seed=seed)]


def job_exp2(args):
    rho, seed = args
    g = covariance_game(np.random.default_rng(seed), 2, E2_ACTIONS, rho)
    return [row(g, "Alg1", algorithm1(g, timeout=E2_TIMEOUT), rho=rho),
            row(g, "LH", lemke_howson(g, timeout=E2_TIMEOUT), rho=rho)]


def job_exp3(args):
    m, seed = args
    g = uniform_random(np.random.default_rng(seed), 2, m)
    return [row(g, "Alg1", algorithm1(g, timeout=E3_TIMEOUT), actions=m),
            row(g, "LH", lemke_howson(g, timeout=E3_TIMEOUT), actions=m)]


E4_VARIANTS = {
    "paper order + pruning (Alg 1)": dict(order="paper", prune=True),
    "paper order, no pruning":       dict(order="paper", prune=False),
    "lexicographic + pruning":       dict(order="lex", prune=True),
    "lexicographic, no pruning (plain enumeration)": dict(order="lex", prune=False),
}


E4_DISTS = {"D18 Uniform": (TWO_PLAYER_DISTRIBUTIONS["D18 Uniform"], 25),
            "D7 Cov rho=0": (TWO_PLAYER_DISTRIBUTIONS["D7 Cov rho=0"], 20),
            "Cov rho=-0.3": (lambda r, n, m: covariance_game(r, n, m, -0.3), 12)}


def job_exp4(args):
    dist, seed = args
    gen, m = E4_DISTS[dist]
    g = gen(np.random.default_rng(seed), 2, m)
    return [row(g, v, algorithm1(g, timeout=E4_TIMEOUT, **kw), dist=dist, actions=m)
            for v, kw in E4_VARIANTS.items()]


def job_exp5(args):
    dist, seed = args
    g = N_PLAYER_DISTRIBUTIONS[dist](np.random.default_rng(seed), E5_PLAYERS, E5_ACTIONS)
    return [row(g, "Alg2", algorithm2(g, timeout=E5_TIMEOUT), dist=dist),
            row(g, "Alg2 no IRSDS", algorithm2(g, prune=False, timeout=E5_TIMEOUT), dist=dist)]


def job_exp6(args):
    n, dist, seed = args
    g = N_PLAYER_DISTRIBUTIONS[dist](np.random.default_rng(seed), n, E6_ACTIONS)
    return [row(g, "Alg2", algorithm2(g, timeout=E6_TIMEOUT), players=n, dist=dist),
            row(g, "Alg2 no IRSDS", algorithm2(g, prune=False, timeout=E6_TIMEOUT),
                players=n, dist=dist)]


def run(name, job, tasks):
    t = time.time()
    print(f"[{name}] {len(tasks)} instances on {WORKERS} workers", flush=True)
    with Pool(WORKERS) as pool:
        rows = [r for rs in pool.imap_unordered(job, tasks) for r in rs]
    save(f"{name}.csv", rows)
    print(f"[{name}] done in {time.time() - t:.0f}s", flush=True)


def main(which):
    if "exp1" in which:
        run("exp1", job_exp1, [(d, 1000 * i + s) for i, d in enumerate(TWO_PLAYER_DISTRIBUTIONS)
                               for s in range(E1_GAMES)])
    if "exp2" in which:
        rng = np.random.default_rng(42)
        # heavier sampling in the transition region, like the paper
        rhos = np.concatenate([rng.uniform(-1, 1, E2_POINTS // 2),
                               rng.uniform(-0.6, 0.2, E2_POINTS // 2)])
        run("exp2", job_exp2, [(float(r), 5000 + i) for i, r in enumerate(rhos)])
    if "exp3" in which:
        run("exp3", job_exp3, [(m, 7000 + 10 * m + s) for m in E3_SIZES for s in range(E3_GAMES)])
    if "exp4" in which:
        run("exp4", job_exp4, [(d, 9000 + s) for d in E4_DISTS for s in range(E4_GAMES)])
    if "exp5" in which:
        run("exp5", job_exp5, [(d, 11000 + 100 * i + s) for i, d in enumerate(N_PLAYER_DISTRIBUTIONS)
                               for s in range(E5_GAMES)])
    if "exp6" in which:
        run("exp6", job_exp6, [(n, d, 13000 + 10 * n + s) for n in E6_PLAYERS
                               for d in ["D18 Uniform", "D7 Cov rho=0"] for s in range(E6_GAMES)])


if __name__ == "__main__":
    main(sys.argv[1:] or ["exp1", "exp2", "exp3", "exp4", "exp5", "exp6"])
