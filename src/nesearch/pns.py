import itertools

import numpy as np
from scipy.optimize import linprog

def size_profiles(shape):
    sizes = list(itertools.product(*[range(1, n + 1) for n in shape]))
    return sorted(sizes, key=lambda x: (max(x) - min(x), sum(x)))

def dominated(M, a, cols):
    sub = M[:, cols]
    return bool(np.any(np.all(sub > sub[a], axis=1)))

class PNS:
    def __init__(self, game):
        self.game = game
        self.n_feas = 0

    def solve(self):
        if self.game.n_players == 2:
            return self._solve2()
        raise NotImplementedError("n-player search (algorithm 2) is not written yet")

    def _solve2(self):
        A, B = self.game.payoffs
        n1, n2 = A.shape
        for x1, x2 in size_profiles(A.shape):
            for s1 in itertools.combinations(range(n1), x1):
                s1 = list(s1)
                a2 = [b for b in range(n2) if not dominated(B.T, b, s1)]
                if any(dominated(A, a, a2) for a in s1):
                    continue
                for s2 in itertools.combinations(a2, x2):
                    s2 = list(s2)
                    if any(dominated(A, a, s2) for a in s1):
                        continue
                    p = self._feasible2(s1, s2)
                    if p is not None:
                        return p
        raise RuntimeError("no equilibrium found")
    def _feasible2(self, s1, s2):
        self.n_feas += 1
        A, B = self.game.payoffs
        n1, n2 = A.shape
        k1, k2 = len(s1), len(s2)
        nv = k1 + k2 + 2
        eq, ub = [], []
        for a in range(n1):
            row = np.zeros(nv)
            row[k1:k1 + k2] = A[a, s2]
            row[-2] = -1
            (eq if a in s1 else ub).append(row)
        for b in range(n2):
            row = np.zeros(nv)
            row[:k1] = B[s1, b]
            row[-1] = -1
            (eq if b in s2 else ub).append(row)
        b_eq = [0.0] * len(eq) + [1.0, 1.0]
        eq.append(np.r_[np.ones(k1), np.zeros(k2 + 2)])
        eq.append(np.r_[np.zeros(k1), np.ones(k2), 0, 0])
        bounds = [(0, None)] * (k1 + k2) + [(None, None)] * 2
        res = linprog(np.zeros(nv), A_ub=np.array(ub).reshape(-1, nv), b_ub=np.zeros(len(ub)), A_eq=np.array(eq), b_eq=b_eq, bounds=bounds, method="highs")
        if res.status != 0:
            return None
        p1, p2 = np.zeros(n1), np.zeros(n2)
        p1[s1] = res.x[:k1]
        p2[s2] = res.x[k1:k1 + k2]
        return [p1, p2]
