import itertools

import numpy as np


class Game:
    def __init__(self, payoffs, name="game"):
        self.payoffs = [np.asarray(u, dtype=float) for u in payoffs]
        self.name = name
        assert all(u.shape == self.shape for u in self.payoffs), "payoff shapes differ"
        assert len(self.shape) == self.n_players, "need one axis per player"

    @property
    def n_players(self):
        return len(self.payoffs)

    @property
    def shape(self):
        return self.payoffs[0].shape

    @classmethod
    def random(cls, shape, rng):
        return cls([rng.random(shape) for _ in shape], "UniformRandom")

    @classmethod
    def covariant(cls, shape, rho, rng):
        n = len(shape)
        rho = float(np.clip(rho, -1.0 / (n - 1), 1.0))
        cov = np.full((n, n), rho)
        np.fill_diagonal(cov, 1.0)
        # eigen-decomposition instead of multivariate_normal: cov is singular at
        # rho = 1 and rho = -1/(n-1), where multivariate_normal warns
        w, V = np.linalg.eigh(cov)
        L = V * np.sqrt(np.clip(w, 0, None))
        x = rng.standard_normal(tuple(shape) + (n,)) @ L.T
        game = cls([x[..., i] for i in range(n)], f"Covariance(rho={rho:.2f})")
        game.rho = rho
        return game

    def expected(self, i, profile):
        u = np.moveaxis(self.payoffs[i], i, 0)
        for j in reversed(range(self.n_players)):
            if j != i:
                u = u @ profile[j]
        return u

    def regret(self, profile):
        gains = []
        for i in range(self.n_players):
            u = self.expected(i, profile)
            gains.append(u.max() - u @ profile[i])
        return max(gains)

    def is_nash(self, profile, tol=1e-6):
        scale = max(1.0, max(float(np.abs(u).max()) for u in self.payoffs))
        simplex = all(abs(p.sum() - 1) < 1e-6 and (p >= -1e-9).all() for p in profile)
        return simplex and self.regret(profile) <= tol * scale


# GAMUT-style generators (Porter et al. 2004, Table 1), re-implemented from the
# published descriptions -- not the original GAMUT code.
# Every generator has the signature gen(rng, n_players, n_actions) -> Game.

def _build(n, m, f, name):
    """payoffs[i][a] = f(a)[i] for every action profile a."""
    payoffs = np.zeros((n,) + (m,) * n)
    for a in itertools.product(range(m), repeat=n):
        payoffs[(slice(None),) + a] = f(np.array(a))
    return Game(list(payoffs), name)


def uniform_random(rng, n=2, m=10):
    """D18: i.i.d. uniform payoffs."""
    return Game.random((m,) * n, rng)


def covariance_game(rng, n=2, m=10, rho=None):
    """D5-D7: payoffs of one profile ~ multivariate normal with covariance rho.
    rho=None draws rho ~ U[-1/(n-1), 1] (D6)."""
    if rho is None:
        rho = rng.uniform(-1.0 / (n - 1), 1.0)
    return Game.covariant((m,) * n, rho, rng)


def travelers_dilemma(rng, n=2, m=10, bonus=2.0):
    """D19: claims 2..m+1; everyone is paid the lowest claim, the lowest
    claimant gets +bonus, everyone above it -bonus."""
    claims = np.arange(2, m + 2)

    def f(a):
        c = claims[a]
        low = c.min()
        lowest = c == low
        return np.where(lowest, low + (bonus if (~lowest).any() else 0.0), low - bonus)
    return _build(n, m, f, "TravelersDilemma")


def minimum_effort(rng, n=2, m=10):
    """D13: u_i = a + b * min_j e_j - c * e_i with b > c > 0."""
    c = rng.uniform(0.1, 1.0)
    b = c + rng.uniform(0.1, 1.0)
    a0 = rng.uniform(0, 10)
    return _build(n, m, lambda e: a0 + b * e.min() - c * e, "MinimumEffort")


def dispersion_game(rng, n=2, m=10):
    """D8: an action's value is shared by everyone who picks it."""
    value = rng.uniform(1, 2, size=m)
    return _build(n, m, lambda a: value[a] / np.bincount(a, minlength=m)[a], "Dispersion")


def bertrand_oligopoly(rng, n=2, m=10):
    """D1: prices on a grid; the cheapest firms split demand max(0, alpha - p)."""
    alpha = rng.uniform(50, 100)
    cost = rng.uniform(0, alpha / 4)
    prices = np.linspace(0, alpha, m)

    def f(a):
        p = prices[a]
        win = p == p.min()
        return np.where(win, (p.min() - cost) * max(0.0, alpha - p.min()) / win.sum(), 0.0)
    return _build(n, m, f, "BertrandOligopoly")


def war_of_attrition(rng, n=2, m=10):
    """D24 (2 players): pick a quitting time; staying longer wins the prize,
    both pay for the time elapsed."""
    assert n == 2
    v = rng.uniform(m / 2, 2 * m, size=2)

    def f(t):
        s = t.min()
        if t[0] == t[1]:
            return v / 2 - s
        return np.where(t == t.max(), v - s, -s)
    return _build(2, m, f, "WarOfAttrition")


def location_game(rng, n=2, m=10):
    """D23 (Hotelling, 2 players): customers on a line buy from the nearest vendor."""
    assert n == 2
    w = rng.uniform(0.5, 1.5, size=m)
    pos = np.arange(m)

    def f(a):
        d0, d1 = np.abs(pos - a[0]), np.abs(pos - a[1])
        s0 = w[d0 < d1].sum() + w[d0 == d1].sum() / 2
        return np.array([s0, w.sum() - s0])
    return _build(2, m, f, "LocationGame")


def polymatrix_game(rng, n=3, m=4, p_edge=1.0):
    """D14: every pair of neighbours plays its own random bimatrix game."""
    payoffs = np.zeros((n,) + (m,) * n)
    for i, j in itertools.combinations(range(n), 2):
        if rng.random() > p_edge:
            continue
        shape = [1] * n
        shape[i] = shape[j] = m
        payoffs[i] += rng.uniform(-100, 100, (m, m)).reshape(shape)
        payoffs[j] += rng.uniform(-100, 100, (m, m)).reshape(shape)
    return Game(list(payoffs), "Polymatrix")


TWO_PLAYER = {
    "D1 Bertrand":        bertrand_oligopoly,
    "D5 Cov rho=0.9":     lambda r, n, m: covariance_game(r, n, m, 0.9),
    "D6 Cov rho~U":       covariance_game,
    "D7 Cov rho=0":       lambda r, n, m: covariance_game(r, n, m, 0.0),
    "D8 Dispersion":      dispersion_game,
    "D13 MinEffort":      minimum_effort,
    "D18 Uniform":        uniform_random,
    "D19 TravelersDil.":  travelers_dilemma,
    "D23 Location":       location_game,
    "D24 WarOfAttrition": war_of_attrition,
    "Cov rho=-0.5":       lambda r, n, m: covariance_game(r, n, m, -0.5),
}

N_PLAYER = {
    "D1 Bertrand":       bertrand_oligopoly,
    "D5 Cov rho=0.9":    lambda r, n, m: covariance_game(r, n, m, 0.9),
    "D6 Cov rho~U":      covariance_game,
    "D7 Cov rho=0":      lambda r, n, m: covariance_game(r, n, m, 0.0),
    "D8 Dispersion":     dispersion_game,
    "D13 MinEffort":     minimum_effort,
    "D14 Polymatrix":    polymatrix_game,
    "D18 Uniform":       uniform_random,
    "D19 TravelersDil.": travelers_dilemma,
}
