"""Chronological splits, date-block inference, schedules and payoff comparisons."""
import numpy as np
import pandas as pd
from .forecast import KEYS, features, fit_forecasts, regress
from .contract import FACE, Model, SCHEDULES, schedule, replay
from .pricing import Chain
from scipy.special import expit


def split(panel, cut='2025-07-01'):
    a = panel.sort_values(['date', 'game', 'ply']).reset_index(drop=True)
    pd.to_datetime(a.date, format='%Y-%m-%d', errors='raise')
    if a[['date', 'game']].isna().any().any() or a.duplicated(['game', 'ply']).any():
        raise ValueError("Each game needs unique positions")
    grouped = a.groupby('game', sort=False)
    if (grouped[['result', 'white', 'black', 'date', 'ending']].nunique() != 1).any().any():
        raise ValueError("Game metadata changed")
    if not (grouped.ply.diff().dropna() == 1).all() or not (grouped.ply.min() == 22).all():
        raise ValueError("Each live path must start at ply 22 with no gaps")
    if not a.result.isin([0, .5, 1]).all():
        raise ValueError("Expected scored results")
    if not (a[['q', 'q10']].ge(0) & a[['q', 'q10']].le(1)).all().all():
        raise ValueError("Invalid score")
    if not np.isfinite(a[KEYS].fillna({'gap': 0})).all().all() or (a[['tw', 'tb']] < 0).any().any():
        raise ValueError("Invalid state")
    train = a[a.date < cut].reset_index(drop=True)
    test = a[a.date >= cut].reset_index(drop=True)
    if train.date.nunique() < 5 or test.date.nunique() < 2:
        raise ValueError('Need >=5 training dates and >=2 test dates')
    return train, test


def intervals(frame, nboot=10000, seed=271828):
    """Paired percentile intervals: draw dates with replacement, retain their tickets."""
    day = frame.groupby('date')
    size = day.size().to_numpy()
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(size), np.full(len(size), 1 / len(size)), size=nboot)
    totals = day.sum()
    means = (weights @ totals.to_numpy()) / (weights @ size)[:, None]
    return dict(zip(totals.columns, np.quantile(means, [.025, .975], axis=0).T))


def summarize(t):
    h = int(t.moves.iloc[0]) * 2
    end = t.terminal_after <= h
    switched = t.early_at >= 0
    before = switched & (t.early_at < h)
    if not (np.all(t.early_quote + 1e-8 >= t.full_move_quote)
            and np.all(t.full_move_quote + 1e-8 >= t.deadline_quote)):
        raise AssertionError("Exercise flexibility cannot reduce model value")
    if (t.early_quote + t.base_price > FACE + 1e-7).any():
        raise AssertionError('Ticket cannot pay more than face')
    row = dict(issue=int(t.issue.iloc[0]), moves=h // 2, games=len(t), dates=t.date.nunique(),
             white_default=int(t.white_default.sum()), base_quote=t.base_price.mean(), base_cash=t.base_cash.mean(),
             ticket_quote=(t.base_price + t.early_quote).mean(), ticket_cash=t.early_cash.mean(),
             early_switch=int(before.sum()), deadline_switch=int((t.early_at == h).sum()),
             fallback=int((~switched).sum()), ended=int(end.sum()),
             ended_strictly_before=int((t.terminal_after < h).sum()),
             ended_on_deadline=int((t.terminal_after == h).sum()), ended_unswitched=int((end & ~switched).sum()),
             ended_after_switch=int((end & switched).sum()), predicted_end=t.end_probability.mean(),
             observed_end=end.mean(), beneficial_switch=int((t.early_cash > t.base_cash).sum()),
             costly_switch=int((t.early_cash < t.base_cash).sum()),
             neutral_switch=int(((t.early_cash == t.base_cash) & switched).sum()))
    diffs = pd.DataFrame(dict(date=t.date))
    for k in SCHEDULES:
        row[k + '_quote'] = t[k + '_quote'].mean()
        diffs[k + '_gain'] = t[k + '_cash'] - t.base_cash
    row['early_extra_quote'] = (t.early_quote - t.deadline_quote).mean()
    diffs['early_extra'] = t.early_cash - t.deadline_cash
    diffs['gain_minus_quote'] = diffs['early_gain'] - t.early_quote
    diffs['ticket_residual'] = t.early_cash - t.base_price - t.early_quote
    diffs['hazard_gap'] = end.astype(float) - t.end_probability
    cis = intervals(diffs)
    for name, ci in cis.items():
        row[name] = diffs[name].mean()
        row[name + '_lo'], row[name + '_hi'] = ci
    row['extra_from_ended'] = (diffs.early_extra * end).mean()
    row['extra_from_surviving'] = (diffs.early_extra * ~end).mean()
    return row


def outcome_audit(train, test, forecast, issue):
    # Benchmark: WDL from the depth-14 score alone, fitted to the identical history.
    loc = test.ply == issue * 2
    x = (2 * train.q.to_numpy() - 1)
    xx = 2 * test.q.to_numpy()[loc] - 1
    y = train.result.to_numpy()
    w = regress(x[y != .5, None], y[y != .5])
    d = regress(abs(x[:, None]), (y == .5).astype(int))
    decisive = expit(w[0] + w[1] * xx)
    draw = expit(d[0] + d[1] * abs(xx))
    baseline = np.column_stack([(1 - draw) * decisive, draw, (1 - draw) * (1 - decisive)])
    truth = np.eye(3)[(2 - 2 * test.result.to_numpy()[loc]).astype(int)]
    # Nested benchmark retains players, lagged ratings and clocks but removes
    # the two predicted moments. It helps isolate what those estimates add.
    _, w0, d0 = features(train)
    _, w1, d1 = features(test)
    win_coef = regress(w0[y != .5], y[y != .5])
    draw_coef = regress(d0, (y == .5).astype(int))
    dec = expit(win_coef[0] + w1[loc] @ win_coef[1:])
    dr = expit(draw_coef[0] + d1[loc] @ draw_coef[1:])
    nested = np.column_stack([(1 - dr) * dec, dr, (1 - dr) * (1 - dec)])
    out = {}
    for name, p in [('full', forecast.prob[loc]), ('evaluation_only', baseline), ('without_moments', nested)]:
        out[name] = dict(log_loss=-(truth * np.log(p.clip(1e-12))).sum(axis=1).mean(),
                       brier=((truth - p)**2).sum(axis=1).mean(), mean_wdl=p.mean(axis=0).tolist())
    out['actual_wdl'] = truth.mean(axis=0).tolist()
    return out


def run(panel, cut="2025-07-01", issues=(20, 30, 40, 50), terms=(1, 3, 5, 10), neighbors=384):
    if not issues or not terms or min(terms) < 0 or min(issues) < 11:
        raise ValueError("Invalid sale or maturity dates")
    train, test = split(panel, cut)
    base, folds = fit_forecasts(train)
    model = Model(base, Chain.fit(train, folds, neighbors))
    f = base.predict(features(test))
    tables = {k: schedule(model.chain, 2 * max(terms), k) for k in SCHEDULES}
    ledger = pd.concat([replay(test, f, model, issue, term, tables) for issue in issues for term in terms],
                      ignore_index=True)
    rows = [summarize(t) for _, t in ledger.groupby(['issue', 'moves'])]
    report = {'split': cut, 'neighbors': neighbors, 'outcome_at_first_issue': outcome_audit(train, test, f, issues[0])}
    for key, a in [('train', train), ('test', test)]:
        report[key] = dict(games=a.game.nunique(), dates=a.date.nunique(), positions=len(a),
            first=a.date.min(), last=a.date.max(), stale=int(a.stale.sum()))
    primary = ledger[(ledger.issue == 20) & (ledger.moves == 5)]
    if len(primary):
        report["by_default_value"] = []
        for lo in (50, 60, 70, 80, 90):
            group = primary[(primary.base_price >= lo) & (primary.base_price < lo + 10)]
            if len(group):
                report["by_default_value"].append(dict(
                    floor=lo, games=len(group), premium=group.early_quote.mean(),
                    gain=(group.early_cash - group.base_cash).mean(),
                    switches=int((group.early_at >= 0).sum())))
        report['same_side_as_deadline'] = int(((primary.early_at >= 0) == (primary.deadline_at >= 0)).sum())
        report['endings_by_deadline'] = primary.loc[primary.terminal_after <= 10, 'ending'].value_counts().to_dict()
        report['early_actions'] = {str(int(k)): int(n) for k, n in primary.early_at.value_counts().sort_index().items()}
        report['date_means'] = [
            dict(date=dt, n=len(t), quote=t.early_quote.mean(),
                 gain=(t.early_cash - t.base_cash).mean(),
                 extra=(t.early_cash - t.deadline_cash).mean())
            for dt, t in primary.groupby('date')
        ]
    return model, ledger, pd.DataFrame(rows), report
