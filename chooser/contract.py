"""Ticket purchase, one irrevocable switch and final settlement. Units are dollars."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from .forecast import KEYS, Outcome, features
from .pricing import Chain, Surface, coordinates

FACE = 100.
SCHEDULES = ('early', 'full_move', 'deadline')


@dataclass
class Model:
    outcome: Outcome
    chain: Chain

    def save(self, path):
        A = self.chain.live
        np.savez_compressed(path, version=1, win=self.outcome.win, draw=self.outcome.draw,
                            coef=self.outcome.coef, data=A.data, indices=A.indices, indptr=A.indptr,
                            shape=A.shape, end=self.chain.end)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            if int(z['version']) != 1:
                raise ValueError("Unsupported model version")
            A = csr_matrix((z['data'], z['indices'], z['indptr']), shape=tuple(z['shape']))
            chain = Chain(A, z['end'])
            chain.check()
            return cls(Outcome(z['coef'], z['win'], z['draw']), chain)


def schedule(chain, horizon, kind):
    if kind not in SCHEDULES or horizon < 0:
        raise ValueError("Invalid schedule or horizon")
    stride = {'early': 1, 'full_move': 2, 'deadline': horizon + 1}[kind]
    return Surface(chain, horizon, stride)


def price(history, model, full_moves=5, side="best", kind="early", *, remaining_plies=None):
    """Quote at the final LIVE position in one chronological prefix. No result required."""
    if side not in ("white", "black", "best") or not isinstance(full_moves, int) or full_moves < 0:
        raise ValueError("Invalid fallback or number of full moves")
    if history.game.nunique() != 1 or not np.all(np.diff(history.ply) == 1):
        raise ValueError("Supply a single contiguous history through the current live position")
    if (not np.isfinite(history[KEYS].fillna({"gap": 0})).all().all()
        or (history[["tw", "tb"]] < 0).any().any()
        or (history[["q", "q10"]].abs() > 1).any().any()
        or (history[["q", "q10"]] < 0).any().any()
        or not history[["white", "black"]].isin(range(4)).all().all()
        or history[["white", "black", "gap"]].nunique(dropna=False).max() > 1
        or (history.ply % 1 != 0).any()):
        raise ValueError("Invalid clocks, player identifiers, rating gap, ply or evaluations")
    f = model.outcome.predict(features(history))
    ctx, p = coordinates(history, f)
    wm = bool(history.ply.iloc[-1] % 2 == 0)
    z = float(p[-1] if wm else 1 - p[-1])
    white = (z >= .5) if side == 'best' else (side == 'white')
    h = 2 * full_moves if remaining_plies is None else remaining_plies
    if not isinstance(h, int) or h < 0:
        raise ValueError("Remaining plies must be a nonnegative integer")
    table = schedule(model.chain, h, kind)
    d, v, ex, end, wait = table.lookup(ctx[-1], p[-1], wm == white, h)
    return dict(default='white' if white else 'black', exercise_now=bool(ex), remaining_plies=h,
                white_win=float(f.prob[-1, 0]), draw=float(f.prob[-1, 1]), black_win=float(f.prob[-1, 2]),
                drift=float(f.drift[-1]), volatility=float(f.sd[-1]),
                default_value=FACE * float(d), switch_now_gain=FACE * float(1 - 2 * d),
                switch_premium=FACE * float(v), ticket_value=FACE * float(d + v),
                ended_by_deadline=float(end), continuation_premium=FACE * float(wait))


def first_switch(table, contexts, p, plies, default_white, horizon):
    """Online policy. Stop inspection upon switching or exhausting a live prefix."""
    for j, (c, z, n) in enumerate(zip(contexts, p, plies)):
        if j > horizon:
            break
        if (horizon - j) % table.stride:
            continue
        fallback_mover = (n % 2 == 0) == default_white
        if table.lookup(c, z, fallback_mover, horizon - j)[2]:
            return j
    return -1


def settle(result, default_white, switched):
    """Realized dollars. A draw always pays $50, even after an early switch."""
    white = np.logical_xor(default_white, switched)
    return FACE * np.where(white, result, 1 - result)


def replay(a, f, model, issue, moves, tables):
    """One ticket per game still live immediately after Black's issue move."""
    n = 2 * issue
    h = 2 * moves
    ctx, p = coordinates(a, f)
    starts = np.flatnonzero(a.ply.to_numpy() == n)
    if not len(starts):
        raise ValueError(f"No games live after move {issue}")
    games = a.game.to_numpy()
    pp = a.ply.to_numpy()
    initial = a.iloc[starts]
    default = p[starts] >= .5  # at each specified issue, White is to move
    alive = initial[['game', 'date']].reset_index(drop=True).copy()
    alive['issue'] = issue
    alive['moves'] = moves
    alive['white_default'] = default
    alive['base_price'] = FACE * np.maximum(p[starts], 1 - p[starts])
    alive[['p_win', 'p_draw', 'p_loss']] = f.prob[starts]
    # A replay cursor is advanced only if an observed live state exists at that ply.
    # No result, termination type or length is available to the exercise test.
    for kind, table in tables.items():
        _, v, _, ending, _ = table.lookup(ctx[starts], p[starts], default, h)
        alive[kind + '_quote'] = FACE * v
        switched = np.full(len(starts), -1, dtype=int)
        for j in range(h + 1):
            if (h - j) % table.stride:
                continue
            remain = np.flatnonzero((switched < 0) & (starts + j < len(p)))
            idx = starts[remain] + j
            ok = (games[idx] == games[starts[remain]]) & (pp[idx] == n + j)
            remain = remain[ok]
            idx = idx[ok]
            _, _, ex, _, _ = table.lookup(ctx[idx], p[idx], (pp[idx] % 2 == 0) == default[remain], h - j)
            switched[remain[ex]] = j
        alive[kind + '_at'] = switched
    alive['end_probability'] = ending
    # Only here does scoring access realized outcomes and time of death.
    alive['terminal_after'] = a.groupby('game', sort=False).ply.max().loc[games[starts]].to_numpy() + 1 - n
    alive['result'] = initial.result.to_numpy()
    alive['ending'] = initial.ending.to_numpy()
    alive['base_cash'] = settle(alive.result, default, False)
    for kind in tables:
        when = alive[kind + '_at']
        if not ((when < alive.terminal_after) & (when <= h)).all():
            raise AssertionError("Action after settlement")
        alive[kind + '_cash'] = settle(alive.result, default, when >= 0)
    return alive
