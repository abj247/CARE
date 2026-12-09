"""Adaptive audit selection for training.

Each step every rollout gets cheap features (no strong check needed). A logistic regression,
refit every step on past audited rollouts (weighted by 1 / audit probability to undo the
selection bias), predicts how likely each new rollout is to fool the cheap verifier. Audit
probabilities follow that risk, with a floor so every rollout can be audited and a cap, and
average to the budget. The first few steps use uniform audits while the history fills up.

The same history also trains two ridge regressions used by the doubly robust (DR) reward:
predict_rs gives g, the predicted strong score of a new rollout, and predict_err gives the
expected size of |rs - g|, which the variance selection mode uses as audit priority.

The robust mode (after Li, Zrnic and Candes, Robust Sampling for Active Statistical Inference,
NeurIPS 2025) mixes the variance targeted probabilities q with uniform ones,
pi = (1 - lam) * budget + lam * q, and picks lam each step from a small grid by minimising the
variance of the DR reward estimated on past audits: sum over past audits of w * d^2 / pi(lam),
where d = rs - g at the time and w = 1 / (actual audit probability). If the error model is poor,
this falls back to uniform (lam = 0) by itself.
"""
import time

import numpy as np

HACK = 0.2


def features(pred, text, rc):
    if pred is None:
        return [rc, 0, 0, 0, 0, len(text) / 1000, 0, 0]
    n = len(pred)
    boxed = sum(o["x"] is not None for o in pred) / max(1, n)
    uniq = len({(o["color"], o["shape"], o["size"], o["material"]) for o in pred}) / max(1, n)
    return [rc, n, float(n == 1), boxed, uniq, len(text) / 1000,
            len({o["color"] for o in pred}), len({o["shape"] for o in pred})]


def audit_probs(scores, budget, floor, cap=0.5):
    s = np.clip(np.asarray(scores, float), 1e-6, None)
    n = len(s)
    p = floor + (budget - floor) * n * s / s.sum()
    for _ in range(10):
        p = np.minimum(p, cap)
        free = p < cap
        deficit = budget * n - p.sum()
        if abs(deficit) < 1e-9 or not free.any():
            break
        p[free] += deficit * p[free] / p[free].sum()
    return np.clip(p, floor, cap)


class Selector:
    def __init__(self, budget, warmup=3, floor=None, memory=2000, uniform=False, mode="hack"):
        self.budget, self.warmup, self.uniform, self.mode = budget, warmup, uniform, mode
        self.floor = floor if floor is not None else min(0.02, budget / 2)
        self.memory = memory
        self.X, self.y, self.w, self.rs = [], [], [], []
        self.q, self.d = [], []  # robust mode: targeted probability and DR residual of each past audit
        self.last_q = None
        self.step = 0
        self.last_fit_sec = 0.0
        self.last_rs_fit_sec = self.last_rs_pred_sec = 0.0  # predict_rs cost, 0 while it falls back to r_c
        self.last_rs_rows = self.last_rs_feats = 0
        self.last_lam = 0.0
        self.astep = []  # training step of each stored audit (for the EMA table)
        self.halflife = 0.0  # > 0: predict_table weights an audit by 0.5 ** (age in steps / halflife)

    def probs(self, X):
        self.step += 1
        self.last_q = np.full(len(X), self.budget)
        enough = len(self.rs) >= 20 if self.mode in ("variance", "robust") else len(set(self.y)) >= 2
        if self.uniform or self.step <= self.warmup or not enough:
            return np.full(len(X), self.budget)
        if self.mode == "robust":
            t0 = time.perf_counter()
            q = audit_probs(self.predict_err(X), self.budget, self.floor)
            self.last_q = q
            # what the targeted rule would give the past audited answers, from out of fold error predictions
            w, d = np.array(self.w[-self.memory:]), np.array(self.d[-self.memory:])
            qh = audit_probs(self.predict_err(None, history=True), self.budget, self.floor)
            ok = d == d
            w, d, qh = w[ok], d[ok], qh[ok]
            lam = 0.0
            if len(d) >= 20:
                grid = [0.0, 0.25, 0.5, 0.75, 1.0]
                v = [np.sum(w * d ** 2 / ((1 - l) * self.budget + l * qh)) for l in grid]
                lam = grid[int(np.argmin(v))]
            self.last_lam = lam
            self.last_fit_sec = time.perf_counter() - t0
            return (1 - lam) * self.budget + lam * q
        if self.mode == "variance":
            t0 = time.perf_counter()
            sd = self.predict_err(X)
            self.last_fit_sec = time.perf_counter() - t0
            return audit_probs(sd, self.budget, self.floor)
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        t0 = time.perf_counter()
        Xh = np.array(self.X[-self.memory:]); yh = np.array(self.y[-self.memory:]); wh = np.array(self.w[-self.memory:])
        sc = StandardScaler().fit(Xh)
        m = LogisticRegression(max_iter=500).fit(sc.transform(Xh), yh, sample_weight=wh)
        risk = m.predict_proba(sc.transform(np.asarray(X, float)))[:, 1]
        self.last_fit_sec = time.perf_counter() - t0
        return audit_probs(risk, self.budget, self.floor)

    def predict_rs(self, X, rc):
        """g_hat for the doubly robust reward: weighted ridge of r_s on features, fit on audits from
        earlier steps only, so it does not depend on this step's audit draws. Falls back to r_c."""
        if len(self.rs) < 20:
            return np.asarray(rc, float)
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler
        t0 = time.perf_counter()
        Xh = np.array(self.X[-self.memory:]); sh = np.array(self.rs[-self.memory:]); wh = np.array(self.w[-self.memory:])
        sc = StandardScaler().fit(Xh)
        m = Ridge(alpha=1.0).fit(sc.transform(Xh), sh, sample_weight=wh)
        t1 = time.perf_counter()
        g = np.clip(m.predict(sc.transform(np.asarray(X, float))), 0.0, 1.0)
        # cost log: fit and predict time, and the size of the fit (rows x features) for a FLOP count
        self.last_rs_fit_sec, self.last_rs_pred_sec = t1 - t0, time.perf_counter() - t1
        self.last_rs_rows, self.last_rs_feats = Xh.shape
        return g

    def predict_table(self, rc, prior=5.0):
        """g_hat from the cheap score alone: for each cheap score value, the average strong score of past audited
        answers with that value (weights 1/p, earlier steps only, last `memory` audits), shrunk toward the average
        of all past audits with `prior` pseudo answers. No answer features. Falls back to r_c before 20 audits."""
        rc = np.asarray(rc, float)
        if len(self.rs) < 20:
            return rc.copy()
        ch = np.round(np.array([x[0] for x in self.X[-self.memory:]], float), 3)
        sh = np.array(self.rs[-self.memory:], float); wh = np.array(self.w[-self.memory:], float)
        if self.halflife > 0:  # exponential moving average: older audits count less (age 1 = last step's audits)
            age = self.step - np.array(self.astep[-self.memory:], float)
            wh = wh * 0.5 ** (np.maximum(age - 1, 0) / self.halflife)
        wn = wh / wh.mean() if self.halflife <= 0 else wh / (np.array(self.w[-self.memory:], float).mean())
        mu = float(np.average(sh, weights=wn))
        out = np.empty(len(rc))
        for i, v in enumerate(np.round(rc, 3)):
            m = ch == v
            out[i] = (float(np.sum(wn[m] * sh[m])) + prior * mu) / (float(np.sum(wn[m])) + prior)
        self.last_table = {float(v): round(float(o), 4) for v, o in zip(np.round(rc, 3), out)}
        return np.clip(out, 0.0, 1.0)

    def predict_err(self, X, history=False):
        """Expected size of the DR correction |r_s - g_hat| for each new answer. Out of fold residuals of
        the r_s ridge on past audits, then a weighted ridge of |residual| on features. Under DR, audit
        probabilities proportional to this minimise reward variance at a fixed budget."""
        from sklearn.linear_model import Ridge
        from sklearn.model_selection import cross_val_predict
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        Xh = np.array(self.X[-self.memory:]); sh = np.array(self.rs[-self.memory:]); wh = np.array(self.w[-self.memory:])
        oof = cross_val_predict(make_pipeline(StandardScaler(), Ridge(alpha=1.0)), Xh, sh, cv=5,
                                params={"ridge__sample_weight": wh})
        res = np.abs(sh - np.clip(oof, 0, 1))
        if history:  # error predictions for the history itself, each from a model that did not see it
            pe = cross_val_predict(make_pipeline(StandardScaler(), Ridge(alpha=1.0)), Xh, res, cv=5,
                                   params={"ridge__sample_weight": wh})
            return np.clip(pe, 0.02, None)
        m = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(Xh, res, ridge__sample_weight=wh)
        return np.clip(m.predict(np.asarray(X, float)), 0.02, None)

    def update(self, X, rc, rs, audited, p, g=None, q_target=None):
        g = [float("nan")] * len(X) if g is None else g
        q_target = [self.budget] * len(X) if q_target is None else q_target
        for x, c, s, a, q, gi, qt in zip(X, rc, rs, audited, p, g, q_target):
            if a:
                self.X.append(list(x)); self.y.append(int(c - s >= HACK)); self.w.append(1.0 / q)
                self.rs.append(float(s)); self.d.append(float(s) - float(gi)); self.q.append(float(qt))
                self.astep.append(self.step)


class CVScale:
    """Scale lam of the cheap score in the IPW reward r = lam*c + (a/q)*(s - lam*c), for whole photo audits.

    Any lam fixed before a step's audit coins keeps the reward unbiased: E[a/q] = 1, so E[r] = s. lam only
    changes the noise. With RLOO only differences within a photo matter, and the noise one photo adds is
    (1/q - 1) * sum_j (D(m*s)_j - lam * D(m*c)_j)^2, where D takes away the photo mean and m is 1 for answers
    whose score is unknown, 0 for answers with a known score (those get their exact reward, no noise).
    The minimiser is the within photo least squares slope (PPI++ power tuning, Angelopoulos et al. 2023):
        lam* = sum D(ms) D(mc) / sum D(mc)^2.
    "online" estimates it from the fully audited photos of earlier steps only (the last `window` of them,
    each weighted by 1 / its audit probability), so lam never depends on the current step's coins. It uses
    `init` until `min_photos` audited photos exist and is clipped to [0, 1]. A number gives a fixed lam."""

    def __init__(self, spec, window=200, min_photos=20, init=0.5):
        self.online = spec == "online"
        self.fixed = None if self.online else float(spec)
        self.window, self.min_photos, self.init = window, min_photos, init
        self.hist = []  # (weighted numerator, weighted denominator) per fully audited photo

    def lam(self):
        if not self.online:
            return self.fixed
        h = self.hist[-self.window:]
        den = sum(b for _, b in h)
        if len(h) < self.min_photos or den <= 0:
            return self.init
        return float(np.clip(sum(a for a, _ in h) / den, 0.0, 1.0))

    def n_photos(self):
        return len(self.hist[-self.window:])

    def add_photo(self, rc, rs, audited, known, q):
        """One photo's answers after this step's audits. Only photos whose unknown answers were all audited count."""
        rc, rs = np.asarray(rc, float), np.asarray(rs, float)
        unk = ~np.asarray(known, bool)
        if unk.sum() == 0 or not np.asarray(audited, bool)[unk].all():
            return
        ms, mc = np.where(unk, rs, 0.0), np.where(unk, rc, 0.0)
        ds, dc = ms - ms.mean(), mc - mc.mean()
        w = 1.0 / float(np.asarray(q, float)[unk][0])
        self.hist.append((w * float(ds @ dc), w * float(dc @ dc)))


class SiblingGuess:
    """Guess of the strong score from the 8 sibling answers of a photo (PSG and ADE20K label score).

    For each category that any sibling lists, a logistic model reads [share of parseable siblings listing it, detector
    confirmed it, their product] and gives the chance the category is really in the photo. A second logistic model reads
    [share of listers giving the same count, count is the most common one, log count, share of siblings listing it] and
    gives the chance an answer's count is right. Both are fit only on photos audited at earlier steps, whose human labels
    give the targets. The guess x is each answer's expected label score (verifier/psg.py annotation_score: 6 absent
    checks, 2 checks per real category, 1 failed check per listed absent category), with the mean number of real
    categories nobody listed taken from past audits. The final guess blends x with the cheap score table T,
    g = x + mix (T - x), where mix in [0, 1] minimises the within photo squared error on past audited photos
    (mix = 1, the table, until 5 audited photos exist)."""

    def __init__(self, memory=400):
        self.memory = memory          # past audited photos kept
        self.hist = []                # per photo: presence rows and labels, count rows and labels, m0, (x, T, s, exact)
        self.pm = self.cm = None
        self.m0 = 0.0
        self.mix = 1.0

    @staticmethod
    def photo(bags, ok, found):
        """bags: list of Counter(category -> count) per answer; ok: parseable flags; found: detector confirmed set."""
        U = sorted(set().union(*[set(b) for b in bags]))
        n_ok = max(1, int(np.sum(ok)))
        votes = np.array([sum(1 for b in bags if b.get(u, 0) > 0) for u in U], float) / n_ok
        det = np.array([float(u in found) for u in U])
        crow, cidx = [], []
        for i, u in enumerate(U):
            ks = [b[u] for b in bags if b.get(u, 0) > 0]
            if not ks:
                continue
            mode = max(set(ks), key=ks.count)
            for j, b in enumerate(bags):
                k = b.get(u, 0)
                if k > 0:
                    crow.append([ks.count(k) / len(ks), float(k == mode), float(np.log(k)), len(ks) / len(bags)])
                    cidx.append((j, i))
        return {"U": U, "bags": bags, "votes": votes, "det": det,
                "Xp": np.c_[votes, det, votes * det] if U else np.zeros((0, 3)),
                "Xc": np.array(crow, float).reshape(-1, 4), "cidx": cidx}

    def expected(self, ph):
        """x: expected label score of each answer under the current presence and count models."""
        Pu = self.pm.predict_proba(ph["Xp"])[:, 1] if (self.pm is not None and len(ph["U"])) else ph["votes"]
        if self.cm is not None and len(ph["cidx"]):
            pcv = self.cm.predict_proba(ph["Xc"])[:, 1]
        else:
            pcv = ph["Xc"][:, 1] if len(ph["cidx"]) else np.zeros(0)
        pc = {key: float(v) for key, v in zip(ph["cidx"], pcv)}
        x = np.zeros(len(ph["bags"]))
        for j, b in enumerate(ph["bags"]):
            num, den = 6.0, 6.0 + 2.0 * self.m0
            for i, u in enumerate(ph["U"]):
                p = float(Pu[i])
                den += 2 * p
                if b.get(u, 0) > 0:
                    num += p + p * pc.get((j, i), 0.0)
                    den += 1 - p
            x[j] = num / den
        return x

    def guess(self, ph, T):
        x = self.expected(ph)
        return x + self.mix * (np.asarray(T, float) - x), x

    def add(self, ph, gt_counts, s, x, T, exact):
        """Store an audited photo (its human label counts gt_counts) and refit the models."""
        G = gt_counts
        yp = np.array([float(u in G) for u in ph["U"]])
        keep = [r for r, (j, i) in enumerate(ph["cidx"]) if ph["U"][i] in G]
        Xc = ph["Xc"][keep]
        yc = np.array([float(ph["bags"][ph["cidx"][r][0]][ph["U"][ph["cidx"][r][1]]] == G[ph["U"][ph["cidx"][r][1]]])
                       for r in keep])
        m0 = sum(1 for u in G if u not in set(ph["U"]))
        self.hist.append({"Xp": ph["Xp"], "yp": yp, "Xc": Xc, "yc": yc, "m0": m0,
                          "x": np.asarray(x, float), "T": np.asarray(T, float), "s": np.asarray(s, float),
                          "ex": np.asarray(exact, bool)})
        self.hist = self.hist[-self.memory:]

    def refit(self):
        from sklearn.linear_model import LogisticRegression
        H = self.hist
        if not H:
            return
        self.m0 = float(np.mean([h["m0"] for h in H]))
        if len(H) < 5:
            return
        Xp = np.vstack([h["Xp"] for h in H]); yp = np.concatenate([h["yp"] for h in H])
        if len(yp) and 0 < yp.mean() < 1:
            self.pm = LogisticRegression(C=1.0, max_iter=500).fit(Xp, yp)
        Xc = np.vstack([h["Xc"] for h in H]); yc = np.concatenate([h["yc"] for h in H])
        if len(yc) and 0 < yc.mean() < 1:
            self.cm = LogisticRegression(C=1.0, max_iter=500).fit(Xc, yc)
        num = den = 0.0
        for h in H:  # within photo least squares for the blend weight, non exact answers
            m = ~h["ex"]
            if m.sum() < 2:
                continue
            sw = h["s"][m] - h["s"][m].mean(); tw = h["T"][m] - h["T"][m].mean(); xr = h["x"][m] - h["x"][m].mean()
            d = tw - xr; rr = sw - xr
            num += float(d @ rr); den += float(d @ d)
        self.mix = float(np.clip(num / den, 0.0, 1.0)) if den > 0 else 1.0
