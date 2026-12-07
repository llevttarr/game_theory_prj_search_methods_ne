import numpy as np

class Game:
    def __init__(self, payoffs):
        self.payoffs = [np.asarray(u, dtype=float) for u in payoffs]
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
        return cls([rng.random(shape) for _ in shape])

    @classmethod
    def covariant(cls, shape, rho, rng):
        n = len(shape)
        cov = np.full((n, n), float(rho))
        np.fill_diagonal(cov, 1.0)
        x = rng.multivariate_normal(np.zeros(n), cov, size=shape)
        return cls([x[..., i] for i in range(n)])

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
