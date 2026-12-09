"""The reward equations of the paper, checked as equations.

This file tests the mathematics of the rewards (substitution, IPW, CARE), not the training loop. The rewards
are written here exactly as in the paper, and one test at the end checks that both trainers contain the same
expressions.

Notation: s strong score, c cheap score, g estimate of the strong score that is fixed before the audit coin,
Z audit coin with P(Z = 1) = p.

    substitution   r = Z s + (1 - Z) c                 biased whenever c != s
    IPW            r = c + (Z / p) (s - c)             unbiased
    CARE           r = g + (Z / p) (s - g)             unbiased for any g, variance ((1 - p) / p) (s - g)^2
"""
import itertools
import os

import numpy as np
import pytest

P = 0.1


def care(s, g, z, p=P):
    return g + (z / p) * (s - g)


def ipw(s, c, z, p=P):
    return c + (z / p) * (s - c)


def substitution(s, c, z):
    return np.where(z == 1, s, c)


def over_coin(reward, p=P):
    """Exact mean and variance over the audit coin: reward(z) for z in {0, 1}."""
    r0, r1 = float(reward(0)), float(reward(1))
    mean = (1 - p) * r0 + p * r1
    var = (1 - p) * (r0 - mean) ** 2 + p * (r1 - mean) ** 2
    return mean, var


GRID = [0.0, 0.2, 0.5, 0.75, 1.0]


@pytest.mark.parametrize("p", [0.05, 0.1, 0.5, 1.0])
def test_care_is_unbiased_for_any_estimate_exact(p):
    for s, g in itertools.product(GRID, GRID):
        mean, var = over_coin(lambda z: care(s, g, z, p), p)
        assert mean == pytest.approx(s, abs=1e-12)
        assert var == pytest.approx((1 - p) / p * (s - g) ** 2, abs=1e-12)


def test_care_monte_carlo():
    """The same two facts by simulation of the coin, within Monte Carlo error."""
    rng = np.random.default_rng(0)
    n = 400_000
    for s, g in [(0.3, 0.9), (0.8, 0.1), (0.5, 0.5), (0.0, 1.0)]:
        z = (rng.random(n) < P).astype(float)
        r = care(s, g, z)
        sd = np.sqrt((1 - P) / P) * abs(s - g)                # exact standard deviation of one reward
        assert abs(r.mean() - s) <= 5 * sd / np.sqrt(n) + 1e-12
        assert r.var() == pytest.approx((1 - P) / P * (s - g) ** 2, rel=0.03, abs=1e-12)


def test_ipw_is_care_with_the_cheap_score_as_estimate():
    for s, c, z in itertools.product(GRID, GRID, [0, 1]):
        assert ipw(s, c, z) == care(s, c, z)


def test_a_perfect_estimate_has_no_variance():
    for s in GRID:
        mean, var = over_coin(lambda z: care(s, s, z))
        assert mean == pytest.approx(s) and var == pytest.approx(0.0, abs=1e-15)


def test_substitution_is_biased_when_the_cheap_score_is_wrong():
    s, c = 0.2, 1.0                                             # a hack: the cheap checker is fooled
    mean, _ = over_coin(lambda z: float(substitution(s, c, np.array(z))))
    assert mean == pytest.approx(P * s + (1 - P) * c)           # 0.92, close to the cheap score
    assert mean - s == pytest.approx((1 - P) * (c - s))         # bias (1 - p)(c - s) = 0.72
    rng = np.random.default_rng(1)
    z = (rng.random(200_000) < P).astype(int)
    assert abs(substitution(s, c, z).mean() - 0.92) < 0.005
    mean, _ = over_coin(lambda z: float(substitution(s, s, np.array(z))))
    assert mean == pytest.approx(s)                             # no bias only when c = s


def test_hacking_pays_under_substitution_but_not_under_ipw_or_care():
    """Two answers to one image: an honest one (c = s = 0.6) and a hack (c = 1.0, s = 0.2).
    The expected reward ranks them by strong score under IPW and CARE, and the wrong way under substitution."""
    honest, hack = (0.6, 0.6), (0.2, 1.0)                      # (s, c)
    sub = [over_coin(lambda z, a=a: float(substitution(a[0], a[1], np.array(z))))[0] for a in (honest, hack)]
    assert sub[1] > sub[0]
    for g in (0.0, 0.5, 1.0):                                   # any estimate, even a poor one
        ours = [over_coin(lambda z, a=a: care(a[0], g, z))[0] for a in (honest, hack)]
        assert ours[0] == pytest.approx(0.6) and ours[1] == pytest.approx(0.2)
    cheap = [over_coin(lambda z, a=a: ipw(a[0], a[1], z))[0] for a in (honest, hack)]
    assert cheap[0] == pytest.approx(0.6) and cheap[1] == pytest.approx(0.2)


def discrete_policy(seed=0, n_cheap=6, n_per=40):
    """A finite distribution over answers: cheap score C on a grid, strong score S correlated with it but
    systematically lower at high cheap scores (the blind spot). Returns arrays (C, S), equally likely."""
    rng = np.random.default_rng(seed)
    grid = np.linspace(0, 1, n_cheap)
    c = np.repeat(grid, n_per)
    s = np.clip(0.9 * c - 0.5 * c ** 2 + rng.normal(0, 0.1, c.size), 0, 1)
    return c, s


def total_variance(s, g, p=P):
    """Exact variance of R = G + (Z / p)(S - G) over the policy (uniform over the arrays) and the coin."""
    r0, r1 = g, g + (s - g) / p
    mean = np.mean((1 - p) * r0 + p * r1)
    second = np.mean((1 - p) * r0 ** 2 + p * r1 ** 2)
    return second - mean ** 2


def test_total_variance_formula():
    """Var[R] = Var[S] + ((1 - p) / p) E[(S - G)^2]  (Proposition 1)."""
    c, s = discrete_policy()
    rng = np.random.default_rng(3)
    for g in (c, np.full_like(c, 0.4), rng.random(c.size), s):
        want = np.var(s) + (1 - P) / P * np.mean((s - g) ** 2)
        assert total_variance(s, g) == pytest.approx(want, rel=1e-10)


def test_conditional_mean_is_the_best_estimate_from_the_cheap_score():
    """Among estimates h(C), the error E[(S - h(C))^2] splits into a part that does not depend on h plus
    E[(m(C) - h(C))^2], so h = m (the average strong score at each cheap score) is the best one."""
    c, s = discrete_policy(seed=1)
    values = np.unique(c)
    m = np.array([s[c == v].mean() for v in values])[np.searchsorted(values, c)]
    floor = np.mean((s - m) ** 2)
    rng = np.random.default_rng(5)
    for trial in range(5):
        table = rng.random(values.size)                          # any other function of the cheap score
        h = table[np.searchsorted(values, c)]
        assert np.mean((s - h) ** 2) == pytest.approx(floor + np.mean((m - h) ** 2), rel=1e-10)
        assert np.mean((s - h) ** 2) >= floor


def test_variance_gap_between_ipw_and_care():
    """Var[R_IPW] - Var[R_CARE] = ((1 - p) / p) (E[(m(C) - C)^2] - E[(m(C) - T(C))^2])  (Proposition 2),
    for any table T that is fixed before the step."""
    c, s = discrete_policy(seed=2)
    values = np.unique(c)
    idx = np.searchsorted(values, c)
    m = np.array([s[c == v].mean() for v in values])[idx]
    rng = np.random.default_rng(7)
    noisy_table = np.clip(np.array([s[c == v].mean() for v in values]) + rng.normal(0, 0.05, values.size), 0, 1)
    for table in (noisy_table, rng.random(values.size)):
        t = table[idx]
        gap = total_variance(s, c) - total_variance(s, t)
        want = (1 - P) / P * (np.mean((m - c) ** 2) - np.mean((m - t) ** 2))
        assert gap == pytest.approx(want, rel=1e-9, abs=1e-12)
    # a table close to the conditional mean beats the cheap score when the cheap score has a blind spot
    assert total_variance(s, noisy_table[idx]) < total_variance(s, c)


def test_rloo_advantage_ignores_a_shift_shared_by_the_group():
    """adv_j = r_j - mean of the other G - 1 rewards (Eq. 1). A constant added to every reward of an image
    cancels, which is why one audit coin per image is used."""
    rng = np.random.default_rng(0)
    r = rng.random(8)
    G = r.size
    adv = r - (r.sum() - r) / (G - 1)
    for j in range(G):
        assert adv[j] == pytest.approx(r[j] - np.delete(r, j).mean())
    shifted = r + 0.37
    np.testing.assert_allclose(shifted - (shifted.sum() - shifted) / (G - 1), adv, atol=1e-12)
    assert adv.sum() == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("trainer", ["rl/train.py", "rl_grefcoco/train.py"])
def test_trainers_contain_these_expressions(repo_root, trainer):
    """A text check, so that the equations above stay tied to the code that is trained with."""
    src = open(os.path.join(repo_root, trainer), encoding="utf-8").read()
    assert 'x["r"] = x["ghat"] + (a_ / q) * (s_ - x["ghat"])' in src        # CARE
    assert 'x["r"] = x["rc"] + (a_ / q) * (s_ - x["rc"])' in src            # IPW
    assert 'x["r"] = s_ if a_ else x["rc"]' in src                          # substitution
    assert "adv = r - (r.sum() - r) / (G - 1)" in src                       # RLOO advantage
