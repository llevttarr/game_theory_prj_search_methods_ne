import itertools

import numpy as np
import pytest

from nesearch import Game, LemkeHowson, PNS, TWO_PLAYER, N_PLAYER, size_profiles


def test_rock_paper_scissors():
    A = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]])
    p = PNS(Game([A, -A])).solve()
    assert np.allclose(p[0], 1 / 3) and np.allclose(p[1], 1 / 3)


def test_prisoners_dilemma_one_feasibility_call():
    A = np.array([[3, 0], [5, 1]])
    s = PNS(Game([A, A.T]))
    s.solve()
    assert s.n_feas == 1          # pruning removes Cooperate for both players


def test_n_player_size_order():
    assert size_profiles((2, 2, 2))[:4] == [(1, 1, 1), (1, 1, 2), (1, 2, 1), (2, 1, 1)]


def test_jordan_game_unique_mixed_equilibrium():
    """Jordan (1993): P1 matches P2, P2 matches P3, P3 mismatches P1.
    The only NE is everyone mixing 50/50, so the non-linear program is needed."""
    U = np.zeros((3, 2, 2, 2))
    for a in itertools.product(range(2), repeat=3):
        U[(0,) + a] = a[0] == a[1]
        U[(1,) + a] = a[1] == a[2]
        U[(2,) + a] = a[2] != a[0]
    p = PNS(Game(list(U))).solve()
    for s in p:
        assert np.allclose(s, 0.5, atol=1e-5)


def test_lemke_howson_matching_pennies():
    A = np.array([[1, -1], [-1, 1]])
    p = LemkeHowson(Game([A, -A])).solve()
    assert np.allclose(p[0], 0.5) and np.allclose(p[1], 0.5)


@pytest.mark.parametrize("dist", list(TWO_PLAYER))
def test_two_player_distributions(dist):
    rng = np.random.default_rng(1)
    for _ in range(5):
        game = TWO_PLAYER[dist](rng, 2, 6)
        for kw in [{}, {"prune": False}, {"order": "lex"}, {"order": "lex", "prune": False}]:
            assert game.is_nash(PNS(game, **kw).solve()), kw
        assert game.is_nash(LemkeHowson(game).solve())


@pytest.mark.parametrize("dist", list(N_PLAYER))
def test_n_player_distributions(dist):
    rng = np.random.default_rng(3)
    for _ in range(3):
        game = N_PLAYER[dist](rng, 3, 3)
        assert game.is_nash(PNS(game, timeout=60).solve())


def _has_ne_with_sizes(game, x1, x2):
    n1, n2 = game.shape
    for s1 in itertools.combinations(range(n1), x1):
        for s2 in itertools.combinations(range(n2), x2):
            if PNS(game)._feasible2(list(s1), list(s2)) is not None:
                return True
    return False


def test_pruning_never_skips_an_equilibrium():
    """Algorithm 1 must stop at the first size profile (in its own order)
    for which brute force finds an equilibrium."""
    rng = np.random.default_rng(7)
    for _ in range(15):
        game = Game.covariant((6, 6), -0.5, rng)
        p = PNS(game).solve()
        found = tuple(int((s > 1e-9).sum()) for s in p)
        first = next(x for x in size_profiles((6, 6)) if _has_ne_with_sizes(game, *x))
        assert found == first


def test_timeout():
    game = Game.covariant((40, 40), -0.9, np.random.default_rng(0))
    with pytest.raises(TimeoutError):
        PNS(game, timeout=0.2).solve()
