"""Porter, Nudelman & Shoham (2004), "Simple Search Methods for Finding a Nash
Equilibrium": Algorithm 1 (2 players) and Algorithm 2 (n players).

`order` and `prune` switch the paper's two heuristics off, which turns the
search into plain support enumeration (Dickhaut & Kaplan 1991) -- used for
the ablation experiment.
"""
import itertools
import time

import numpy as np
from scipy.optimize import linprog, minimize


def size_profiles(shape, order="paper"):
    """Support-size profiles in search order.

    paper: 2 players -> balanced first, then small  (Algorithm 1)
           n players -> small first, then balanced  (Algorithm 2)
    lex:   (1, 1, ...), (1, 1, ..., 2), ...  -- plain enumeration
    """
    sizes = list(itertools.product(*[range(1, n + 1) for n in shape]))
    if order == "lex":
        return sizes
    if order != "paper":
        raise ValueError(order)
    if len(shape) == 2:
        return sorted(sizes, key=lambda x: (max(x) - min(x), sum(x)))
    return sorted(sizes, key=lambda x: (sum(x), max(x) - min(x)))


def dominated(M, a, cols):
    """Is row a of M strictly dominated by another row on the columns `cols`?"""
    sub = M[:, cols]
    return bool(np.any(np.all(sub > sub[a], axis=1)))


def dominated_mask(M):
    """Rows of M (actions x opponent profiles) strictly dominated by another row."""
    if M.shape[1] == 0:
        return np.zeros(M.shape[0], bool)
    return (M[:, None, :] > M[None, :, :]).all(axis=2).any(axis=0)


def _indifferent_mixture(M_in, M_out):
    """Opponent mixture q >= 0, sum(q) = 1, with M_in q = v (all equal) and
    M_out q <= v.  This is one half of Feasibility Program 1 for 2 players:
    my indifference conditions involve only the opponent's mixture."""
    k, l = M_in.shape
    if k == l:
        # square case: the equalities have a unique solution if non-singular,
        # so checking it is exactly equivalent to the LP (and much faster)
        K = np.zeros((k + 1, k + 1))
        K[:k, :k] = M_in
        K[:k, k] = -1.0
        K[k, :k] = 1.0
        if np.linalg.cond(K) < 1e10:
            sol = np.linalg.solve(K, np.r_[np.zeros(k), 1.0])
            q, v = sol[:k], sol[k]
            scale = max(1.0, float(np.abs(M_in).max()))
            if (q >= -1e-9).all() and (M_out @ q <= v + 1e-9 * scale).all():
                q = np.clip(q, 0, None)
                return q / q.sum()
            return None
    A_eq = np.zeros((k + 1, l + 1))
    A_eq[:k, :l] = M_in
    A_eq[:k, l] = -1.0
    A_eq[k, :l] = 1.0
    A_ub = np.hstack([M_out, -np.ones((len(M_out), 1))]) if len(M_out) else None
    res = linprog(np.zeros(l + 1), A_ub=A_ub, b_ub=np.zeros(len(M_out)) if len(M_out) else None,
                  A_eq=A_eq, b_eq=np.r_[np.zeros(k), 1.0],
                  bounds=[(0, None)] * l + [(None, None)], method="highs")
    if res.status != 0:
        return None
    q = np.clip(res.x[:l], 0, None)
    return q / q.sum()


class PNS:
    def __init__(self, game, order="paper", prune=True, timeout=None, restarts=3, seed=0):
        self.game = game
        self.order = order
        self.prune = prune
        self.timeout = timeout
        self.restarts = restarts
        self.rng = np.random.default_rng(seed)
        self.n_feas = 0          # feasibility programs solved
        self.n_visited = 0       # complete support profiles reached
        self.time = 0.0

    def solve(self):
        """Return a Nash equilibrium as a list of mixed strategies.
        Raises TimeoutError if `timeout` seconds pass first."""
        t0 = time.perf_counter()
        self._deadline = None if self.timeout is None else t0 + self.timeout
        try:
            if self.game.n_players == 2:
                return self._solve2()
            return self._solve_n()
        finally:
            self.time = time.perf_counter() - t0

    def _check_time(self):
        if self._deadline is not None and time.perf_counter() > self._deadline:
            raise TimeoutError

    # ---------------------------------------------------------- Algorithm 1
    def _solve2(self):
        A, B = self.game.payoffs
        n1, n2 = A.shape
        for x1, x2 in size_profiles(A.shape, self.order):
            for s1 in itertools.combinations(range(n1), x1):
                self._check_time()
                s1 = list(s1)
                if self.prune:
                    a2 = list(np.flatnonzero(~dominated_mask(B[s1, :].T)))
                    if len(a2) < x2 or any(dominated(A, a, a2) for a in s1):
                        continue
                else:
                    a2 = list(range(n2))
                for s2 in itertools.combinations(a2, x2):
                    self.n_visited += 1
                    s2 = list(s2)
                    if self.prune and any(dominated(A, a, s2) for a in s1):
                        continue
                    p = self._feasible2(s1, s2)
                    if p is not None:
                        return p
                    if self.n_feas % 64 == 0:
                        self._check_time()
        raise RuntimeError("no equilibrium found")

    def _feasible2(self, s1, s2):
        """Feasibility Program 1 for 2 players.  It splits into two independent
        LPs: player 1's indifference fixes p2, player 2's fixes p1."""
        self.n_feas += 1
        A, B = self.game.payoffs
        n1, n2 = A.shape
        out1 = [a for a in range(n1) if a not in s1]
        out2 = [b for b in range(n2) if b not in s2]
        q = _indifferent_mixture(A[np.ix_(s1, s2)], A[np.ix_(out1, s2)])
        if q is None:
            return None
        p = _indifferent_mixture(B[np.ix_(s1, s2)].T, B[np.ix_(s1, out2)].T)
        if p is None:
            return None
        p1, p2 = np.zeros(n1), np.zeros(n2)
        p1[s1] = p
        p2[s2] = q
        return [p1, p2]

    # ---------------------------------------------------------- Algorithm 2
    def _solve_n(self):
        shape = self.game.shape
        for x in size_profiles(shape, self.order):
            domains = [list(itertools.combinations(range(m), k)) for m, k in zip(shape, x)]
            p = self._backtrack([None] * len(shape), domains, 0)
            if p is not None:
                return p
        raise RuntimeError("no equilibrium found")

    def _backtrack(self, S, D, i):
        """Procedure 1: Recursive-Backtracking."""
        self._check_time()
        n = self.game.n_players
        if i == n:
            self.n_visited += 1
            return self._feasible_n(S)
        for d in D[i]:
            S[i] = d
            Dn = [[S[j]] for j in range(i + 1)] + D[i + 1:]
            if self.prune:
                Dn = self._irsds(Dn)
                if Dn is None:
                    continue
            p = self._backtrack(S, Dn, i + 1)
            if p is not None:
                return p
        S[i] = None
        return None

    def _irsds(self, D):
        """Procedure 2: Iterated Removal of Strictly Dominated Strategies over
        support domains.  Returns reduced domains, or None if one empties."""
        game, n = self.game, self.game.n_players
        D = [list(d) for d in D]
        changed = True
        while changed:
            changed = False
            avail = [sorted(set().union(*D[j])) for j in range(n)]
            for i in range(n):
                idx = [avail[j] if j != i else range(game.shape[i]) for j in range(n)]
                M = np.moveaxis(game.payoffs[i][np.ix_(*idx)], i, 0).reshape(game.shape[i], -1)
                bad = set(np.flatnonzero(dominated_mask(M))) & set(avail[i])
                if not bad:
                    continue
                kept = [d for d in D[i] if not bad.intersection(d)]
                if len(kept) < len(D[i]):
                    D[i] = kept
                    changed = True
                    if not kept:
                        return None
                    avail[i] = sorted(set().union(*kept))
        return D

    def _feasible_n(self, S):
        """Feasibility Program 1 for n > 2 players (non-linear).  The paper used
        AMPL + MINOS; we use SLSQP with restarts (also a local solver)."""
        self.n_feas += 1
        game, n = self.game, self.game.n_players
        S = [list(s) for s in S]
        if all(len(s) == 1 for s in S):
            profile = [np.eye(m)[s[0]] for m, s in zip(game.shape, S)]
            return profile if game.is_nash(profile) else None

        sizes = [len(s) for s in S]
        offs = np.cumsum([0] + sizes)
        nv = offs[-1]
        inside = [np.isin(np.arange(m), s) for m, s in zip(game.shape, S)]
        scale = max(1.0, max(float(np.abs(u).max()) for u in game.payoffs))

        def full(z):
            out = []
            for i in range(n):
                p = np.zeros(game.shape[i])
                p[S[i]] = z[offs[i]:offs[i + 1]]
                out.append(p)
            return out

        def eq(z):
            ps, v = full(z), z[nv:]
            parts = []
            for i in range(n):
                u = game.expected(i, ps)
                parts += [(u[inside[i]] - v[i]) / scale, [ps[i].sum() - 1.0]]
            return np.concatenate(parts)

        def ineq(z):
            ps, v = full(z), z[nv:]
            return np.concatenate([(v[i] - game.expected(i, ps)[~inside[i]]) / scale
                                   for i in range(n)])

        cons = [{"type": "eq", "fun": eq}]
        if not all(m.all() for m in inside):
            cons.append({"type": "ineq", "fun": ineq})
        bounds = [(0, 1)] * nv + [(None, None)] * n
        for r in range(self.restarts):
            parts = [np.full(k, 1.0 / k) if r == 0 else self.rng.dirichlet(np.ones(k)) for k in sizes]
            z0 = np.concatenate(parts + [np.zeros(n)])
            ps0 = full(z0)
            z0[nv:] = [game.expected(i, ps0)[inside[i]].mean() for i in range(n)]
            res = minimize(lambda z: 0.0, z0, jac=np.zeros_like, method="SLSQP", bounds=bounds,
                           constraints=cons, options={"maxiter": 200, "ftol": 1e-12})
            ps = [np.clip(p, 0, None) for p in full(res.x)]
            if any(p.sum() <= 0 for p in ps):
                continue
            ps = [p / p.sum() for p in ps]
            if game.is_nash(ps):
                return ps
        return None
