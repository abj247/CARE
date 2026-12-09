"""The calibration table of CARE (Eq. 8 of the paper) as implemented in rl/audit.py.

    T_t(v) = (sum_{a in H_t, c_a = v} w_a s_a + lambda mu_t) / (sum_{a in H_t, c_a = v} w_a + lambda)
    w_a    = 2 ** (-(t - 1 - t_a) / H)
    mu_t   = weighted average strong score of all past audits

H_t are the answers audited before step t, with cheap score c_a, strong score s_a and step t_a.
The paper's settings: half-life H = 10 steps, lambda = 5, at most the last 2000 audits, cheap scores compared
after rounding to 3 decimals, and the cheap score itself is returned until 20 audits exist.

The tests drive Selector the way the trainer does (probs, then predict_table, then update, once per step)
and compare predict_table with a direct evaluation of the equation.
"""
import numpy as np
import pytest

from rl.audit import Selector

P = 0.1          # audit probability of the paper
H = 10.0         # half-life in steps
LAMBDA = 5.0     # prior strength
CHEAP_VALUES = np.array([0.0, 0.2, 0.25, 1 / 3, 0.4, 0.5, 0.6, 2 / 3, 0.75, 0.8, 1.0])  # shares of up to 5 checks


def eq8(history, t, queries, halflife=H, lam=LAMBDA, memory=2000, warmup=20):
    """Direct evaluation of the equation. history: list of (c_a, s_a, t_a), oldest first."""
    queries = np.asarray(queries, float)
    if len(history) < warmup:
        return queries.copy()
    h = history[-memory:]
    c = np.round(np.array([a[0] for a in h]), 3)
    s = np.array([a[1] for a in h])
    ta = np.array([a[2] for a in h], float)
    w = 2.0 ** (-(t - 1 - ta) / halflife) if halflife > 0 else np.ones(len(h))
    mu = np.sum(w * s) / np.sum(w)
    out = []
    for v in np.round(queries, 3):
        m = c == v
        out.append((np.sum(w[m] * s[m]) + lam * mu) / (np.sum(w[m]) + lam))
    return np.clip(out, 0.0, 1.0)


def features(c):
    """An answer's feature row. The table reads only the first entry, the cheap score."""
    return [float(c), 3, 0.0, 1.0, 1.0, 0.2, 3, 0.0]


def simulate(steps, halflife=H, p=P, memory=2000, seed=0, answers=128, on_step=None):
    """Run the selector for `steps` training steps. Calls on_step(sel, t, history, cheap scores) after probs."""
    rng = np.random.default_rng(seed)
    sel = Selector(p, uniform=True, memory=memory)
    sel.halflife = halflife
    history = []
    for t in range(1, steps + 1):
        c = rng.choice(CHEAP_VALUES, size=answers)
        drift = 0.3 * t / steps                       # the policy changes, so old audits go stale
        s = np.clip(0.2 + 0.5 * c + drift + rng.normal(0, 0.15, answers), 0, 1)
        X = [features(v) for v in c]
        q = sel.probs(X)
        assert np.allclose(q, p)                     # uniform audits: every answer has probability p
        if on_step:
            on_step(sel, t, list(history), c)
        audited = rng.random(answers) < q
        sel.update(X, c, s, audited, q)
        history += [(float(ci), float(si), t) for ci, si, a in zip(c, s, audited) if a]
    return sel, history


def test_table_equals_eq8_at_every_step():
    seen = {"warm": 0, "table": 0}

    def check(sel, t, history, c):
        got = sel.predict_table(c)
        want = eq8(history, t, c)
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-9)
        assert got.min() >= 0.0 and got.max() <= 1.0
        seen["warm" if len(history) < 20 else "table"] += 1

    simulate(40, on_step=check)
    assert seen["warm"] >= 1 and seen["table"] >= 30


def test_before_20_audits_the_cheap_score_is_returned():
    sel = Selector(P, uniform=True)
    sel.halflife = H
    sel.probs([features(0.4)])
    c = [0.2, 0.4, 0.6, 0.8, 1.0] * 3 + [0.2, 0.4, 0.6, 0.8]          # 19 audits
    sel.update([features(v) for v in c], c, [0.0] * 19, [True] * 19, [P] * 19)
    sel.probs([features(0.4)])
    q = np.array([0.4, 0.8, 1.0])
    np.testing.assert_array_equal(sel.predict_table(q), q)
    sel.update([features(1.0)], [1.0], [0.0], [True], [P])              # the 20th audit
    sel.probs([features(0.4)])
    assert np.all(sel.predict_table(q) < 1e-12)                         # every audited strong score was 0


def test_unaudited_answers_do_not_enter_the_table():
    sel = Selector(P, uniform=True)
    sel.halflife = H
    sel.probs([features(0.5)])
    c = [0.5] * 40
    s = [1.0] * 20 + [0.0] * 20
    sel.update([features(v) for v in c], c, s, [True] * 20 + [False] * 20, [P] * 40)
    sel.probs([features(0.5)])
    assert len(sel.rs) == 20
    np.testing.assert_allclose(sel.predict_table([0.5]), [1.0], atol=1e-12)


def test_hand_computed_entry():
    """Two steps of audits, then the table at step 3. All numbers worked out by hand below."""
    sel = Selector(P, uniform=True)
    sel.halflife = H
    sel.probs([features(1.0)])                                           # step 1
    sel.update([features(1.0)] * 10, [1.0] * 10, [0.2] * 10, [True] * 10, [P] * 10)
    sel.probs([features(1.0)])                                           # step 2
    sel.update([features(1.0)] * 10 + [features(0.5)] * 4, [1.0] * 10 + [0.5] * 4, [0.4] * 10 + [0.9] * 4,
               [True] * 14, [P] * 14)
    sel.probs([features(1.0)])                                           # step 3
    w1, w2 = 2 ** (-1 / 10), 1.0                                         # step 1 audits are one step older
    mu = (10 * w1 * 0.2 + 10 * w2 * 0.4 + 4 * w2 * 0.9) / (10 * w1 + 14 * w2)
    t_one = (10 * w1 * 0.2 + 10 * w2 * 0.4 + 5 * mu) / (10 * w1 + 10 * w2 + 5)
    t_half = (4 * 0.9 + 5 * mu) / (4 + 5)
    got = sel.predict_table([1.0, 0.5, 0.75])
    np.testing.assert_allclose(got, [t_one, t_half, mu], atol=1e-12)     # 0.75 was never audited: the prior alone
    assert abs(mu - 0.4057) < 1e-4 and abs(t_one - 0.3245) < 1e-4       # far below the cheap score 1.0


def test_recent_audits_count_more():
    """The same audits, placed early or late: the late ones move the table more. Without a half-life they do not."""
    def table(first, second, halflife):
        sel = Selector(P, uniform=True)
        sel.halflife = halflife
        for step in range(1, 31):
            sel.probs([features(1.0)])
            if step == 1:
                sel.update([features(1.0)] * 20, [1.0] * 20, [first] * 20, [True] * 20, [P] * 20)
            if step == 30:
                sel.update([features(1.0)] * 20, [1.0] * 20, [second] * 20, [True] * 20, [P] * 20)
        sel.probs([features(1.0)])
        return float(sel.predict_table([1.0])[0])

    assert table(0.0, 1.0, H) > 0.8 > 0.2 > table(1.0, 0.0, H)
    assert table(0.0, 1.0, 0.0) == pytest.approx(0.5)
    assert table(1.0, 0.0, 0.0) == pytest.approx(0.5)
    w_old = 2 ** (-29 / 10)                                              # weight of the step 1 audits at step 31
    assert table(0.0, 1.0, H) == pytest.approx((20 + 5 * 20 / (20 * w_old + 20)) / (20 * w_old + 20 + 5), abs=1e-12)


def test_cheap_scores_are_matched_after_rounding_to_3_decimals():
    sel = Selector(P, uniform=True)
    sel.halflife = H
    sel.probs([features(0.5)])
    c = [1 / 3] * 20 + [0.5] * 20
    s = [0.9] * 20 + [0.1] * 20
    sel.update([features(v) for v in c], c, s, [True] * 40, [P] * 40)
    sel.probs([features(0.5)])
    a, b, other = sel.predict_table([0.3333, 0.33349, 0.334])
    assert a == b                                                        # both round to 0.333
    assert a > 0.7                                                       # the entry of 1/3
    assert other == pytest.approx(0.5)                                   # 0.334 has no audits: mu = (0.9 + 0.1) / 2


def test_only_the_last_memory_audits_are_used():
    assert Selector(P).memory == 2000                                    # the paper's value

    def check(sel, t, history, c):
        np.testing.assert_allclose(sel.predict_table(c), eq8(history, t, c, memory=50), rtol=0, atol=1e-9)

    sel, history = simulate(30, memory=50, on_step=check)
    assert len(history) > 150                                            # far more audits than the memory


def test_result_does_not_depend_on_the_audit_probability_when_it_is_constant():
    """The stored weights are 1/p. With one p for every answer they cancel, as in the equation."""
    tables = []
    for p in (0.1, 0.5):
        sel = Selector(p, uniform=True)
        sel.halflife = H
        for step in range(1, 4):
            sel.probs([features(1.0)])
            c = [1.0] * 8 + [0.5] * 8
            s = [0.1 * step] * 8 + [0.2 * step] * 8
            sel.update([features(v) for v in c], c, s, [True] * 16, [p] * 16)
        sel.probs([features(1.0)])
        tables.append(sel.predict_table([1.0, 0.5, 0.2]))
    np.testing.assert_allclose(tables[0], tables[1], atol=1e-12)


def test_half_life_zero_is_the_plain_average():
    def check(sel, t, history, c):
        np.testing.assert_allclose(sel.predict_table(c), eq8(history, t, c, halflife=0.0), rtol=0, atol=1e-9)

    simulate(12, halflife=0.0, on_step=check)
