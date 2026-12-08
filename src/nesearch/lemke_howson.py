"""Lemke-Howson (1964), the 2-player baseline used in the paper.

Tableau implementation following von Stengel (2002), with a lexicographic
minimum-ratio test so degenerate games (payoff ties) do not cycle.
Labels 0..n1-1 are player 1's actions, n1..n1+n2-1 player 2's.
T1 encodes  A y + r = 1   (r = slacks, labels 0..n1-1)
T2 encodes  B'x + s = 1   (s = slacks, labels n1..n1+n2-1)
"""
import time

import numpy as np


def _lex_min_ratio(T, col, slack_cols):
    best, best_key = None, None
    for r in np.flatnonzero(T[:, col] > 1e-12):
        key = np.r_[T[r, -1], T[r, slack_cols]] / T[r, col]
        if best is None:
            best, best_key = r, key
            continue
        diff = key - best_key
        nz = np.flatnonzero(np.abs(diff) > 1e-12)
        if nz.size and diff[nz[0]] < 0:
            best, best_key = r, key
    if best is None:
        raise RuntimeError("unbounded ray")
    return best


def _pivot(T, basis, row, col, label):
    T[row] /= T[row, col]
    for r in range(len(T)):
        if r != row and T[r, col] != 0:
            T[r] -= T[r, col] * T[row]
    leaving, basis[row] = basis[row], label
    return leaving


class LemkeHowson:
    def __init__(self, game, label=0, timeout=None):
        assert game.n_players == 2
        self.game = game
        self.label = label
        self.timeout = timeout
        self.n_pivots = 0
        self.time = 0.0

    def solve(self):
        t0 = time.perf_counter()
        try:
            return self._solve(t0)
        finally:
            self.time = time.perf_counter() - t0

    def _solve(self, t0):
        A, B = self.game.payoffs
        n1, n2 = A.shape
        A = A - A.min() + 1.0       # positive payoffs, same equilibria
        B = B - B.min() + 1.0
        T1 = np.hstack([A, np.eye(n1), np.ones((n1, 1))])      # cols: y | r | rhs
        T2 = np.hstack([B.T, np.eye(n2), np.ones((n2, 1))])    # cols: x | s | rhs
        basis1, basis2 = list(range(n1)), list(range(n1, n1 + n2))
        slack1, slack2 = list(range(n2, n2 + n1)), list(range(n1, n1 + n2))
        col1 = lambda L: L - n1 if L >= n1 else n2 + L
        k = self.label
        entering, in_T2 = k, k < n1     # x_k lives in T2, y_k in T1
        while True:
            self.n_pivots += 1
            if self.timeout and self.n_pivots % 20 == 0 and time.perf_counter() - t0 > self.timeout:
                raise TimeoutError
            if in_T2:
                leaving = _pivot(T2, basis2, _lex_min_ratio(T2, entering, slack2), entering, entering)
            else:
                c = col1(entering)
                leaving = _pivot(T1, basis1, _lex_min_ratio(T1, c, slack1), c, entering)
            if leaving == k:
                break
            entering, in_T2 = leaving, not in_T2
        x, y = np.zeros(n1), np.zeros(n2)
        for row, L in enumerate(basis2):
            if L < n1:
                x[L] = T2[row, -1]
        for row, L in enumerate(basis1):
            if L >= n1:
                y[L - n1] = T1[row, -1]
        return [x / x.sum(), y / y.sum()]
