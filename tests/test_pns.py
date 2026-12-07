import numpy as np
import pytest

from nesearch.games import Game
from nesearch.pns import PNS, size_profiles

def test_size_order():
    assert size_profiles((2, 2)) == [(1, 1), (2, 2), (1, 2), (2, 1)]

def test_matching_pennies():
    A = np.array([[1, -1], [-1, 1]])
    p = PNS(Game([A, -A])).solve()
    assert np.allclose(p[0], [0.5, 0.5]) and np.allclose(p[1], [0.5, 0.5])

def test_prisoners_dilemma():
    A = np.array([[3, 0], [5, 1]])
    p = PNS(Game([A, A.T])).solve()
    assert np.allclose(p[0], [0, 1]) and np.allclose(p[1], [0, 1])

@pytest.mark.parametrize("seed", range(10))
def test_random_games(seed):
    rng = np.random.default_rng(seed)
    for game in [Game.random((8, 6), rng), Game.covariant((7, 7), -0.9, rng)]:
        p = PNS(game).solve()
        assert game.regret(p) < 1e-7
        assert np.allclose([s.sum() for s in p], 1)

def test_three_players():
    game = Game.random((2, 3, 4), np.random.default_rng(0))
    profile = [np.full(n, 1 / n) for n in game.shape]
    assert np.isclose(game.expected(1, profile)[2], game.payoffs[1][:, 2, :].mean())
    with pytest.raises(NotImplementedError):
        PNS(game).solve()
