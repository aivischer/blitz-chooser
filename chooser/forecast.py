"""Causal position features and group-cross-fitted evaluation and outcome models."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold

KEYS = ["game", "ply", "q", "q10", "tw", "tb", "gap", "white", "black"]
EPS = .005


def features(panel):
    """Compute only from the current board and observations through that board."""
    a = panel.loc[:, KEYS].reset_index(drop=True)
    q = a.q.to_numpy()
    x = 2 * q - 1
    sign = 1 - 2 * (a.ply.to_numpy() % 2)
    stage = np.minimum(a.ply.to_numpy() / 100., 1.6)
    time = np.log((a.tw.to_numpy() + 2) / (a.tb.to_numpy() + 2))
    pressure = np.log(61 / (2 + np.minimum(a.tw, a.tb).to_numpy()))
    gap = a.gap.fillna(0).to_numpy() / 400
    trend = a.groupby('game', sort=False).q.diff().fillna(0.)
    # Trailing six half-moves. No full-game normalization or centered windows.
    vol = np.sqrt(trend.pow(2).groupby(a.game, sort=False).transform(
        lambda r: r.rolling(6, min_periods=1).mean()).to_numpy())
    disagreement = q - a.q10.to_numpy()
    players = [((a.white == p).astype(float) - (a.black == p)).to_numpy() for p in (1, 2, 3)]
    raw = np.column_stack([sign, x, x * x, x**3, stage, pressure, pressure * x, time, gap,
                           x * stage, vol * 10, disagreement * 5, np.abs(disagreement) * 5,
                           x * vol * 10, np.abs(x), sign * x, sign * x * x,
                           sign * pressure, np.abs(time), np.abs(gap), *players,
                           *[sign * u for u in players], *[x * u for u in players]])
    decisive = np.column_stack([x * 3, x**3, sign, x * stage, time, time * stage, pressure * x,
                                gap, gap * stage, x * vol * 10, disagreement * 5, *players])
    draw = np.column_stack([np.abs(x), x * x, np.abs(time), np.abs(gap), stage, pressure,
                            stage * np.abs(x), vol * 10, np.abs(disagreement) * 5, sign * x])
    return raw, decisive, draw


def moments(raw, a):
    """Two-ply signed change and second moment, conditional on a live successor."""
    delta = a.groupby('game', sort=False).q.shift(-2) - a.q
    ok = delta.notna().to_numpy()
    y = delta.to_numpy()[ok]
    model = Ridge(alpha=80.).fit(raw[ok], np.column_stack([y, y * y]))
    return np.column_stack([model.intercept_, model.coef_])


def predict_moments(coef, raw):
    m, second = (raw @ coef[:, 1:].T + coef[:, 0]).T
    return m, np.sqrt(np.maximum(second - m * m, .0001))


def regress(x, y):
    # Shrink repeated-position fits. Only training games are used.
    if np.unique(y).size < 2:
        # Small demos can contain a fold with no draws or no decisive games.
        # Use an intercept with a half-count on each outcome in this case.
        ones = np.sum(y)
        return np.r_[np.log((ones + .5) / (len(y) - ones + .5)), np.zeros(x.shape[1])]
    fit = LogisticRegression(C=.02, max_iter=600, tol=1e-9).fit(x, y)
    return np.r_[fit.intercept_, fit.coef_[0]]


@dataclass
class Forecast:
    drift: np.ndarray
    sd: np.ndarray
    prob: np.ndarray  # white win, draw, black win

    @property
    def score(self):
        return self.prob[:, 0] + .5 * self.prob[:, 1]


@dataclass
class Outcome:
    coef: np.ndarray
    win: np.ndarray
    draw: np.ndarray

    @classmethod
    def fit(cls, a, xx):
        raw, w, d = xx
        c = moments(raw, a)
        m, s = predict_moments(c, raw)
        y = a.result.to_numpy()
        dec = y != .5
        return cls(c, regress(np.column_stack([w, m * 20])[dec], y[dec]),
                   regress(np.column_stack([d, s * 10]), (y == .5).astype(int)))

    def predict(self, xx):
        raw, w, d = xx
        m, s = predict_moments(self.coef, raw)
        decisive = expit(self.win[0] + w @ self.win[1:-1] + m * 20 * self.win[-1])
        draw = expit(self.draw[0] + d @ self.draw[1:-1] + s * 10 * self.draw[-1])
        probs = np.column_stack([(1 - draw) * decisive, draw, (1 - draw) * (1 - decisive)])
        return Forecast(m, s, probs)


def fit_forecasts(train):
    """Train the live predictor, using out-of-fold states for transition fitting."""
    xx = features(train)
    m, s = np.zeros((2, len(train)))
    prob = np.zeros((len(train), 3))
    for tr, va in GroupKFold(5).split(xx[0], groups=train.date):
        # Split by whole playing dates, so neither side of a game leaks across folds.
        est = Outcome.fit(train.iloc[tr], [x[tr] for x in xx])
        f = est.predict([x[va] for x in xx])
        m[va], s[va], prob[va] = f.drift, f.sd, f.prob
    return Outcome.fit(train, xx), Forecast(m, s, prob)
