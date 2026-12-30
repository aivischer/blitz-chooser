"""Explain the premium for early access over an expiry-only chooser."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .contract import FACE
from .forecast import features
from .pricing import P, coordinates, interpolate, solve


@dataclass
class Attribution:
    """All terms are unsigned fractions of face value, by default role and grid node."""
    loss_bound: np.ndarray
    saved_loss: np.ndarray
    forfeited_win: np.ndarray
    missed_recovery: np.ndarray

    @property
    def net(self):
        return self.saved_loss - self.forfeited_win - self.missed_recovery


def decompose(chain, max_plies, scores=P):
    """Yield (remaining plies, components) for each horizon, including zero.

    State rows 0 and 1 mean the default is the opponent and mover, respectively.
    The mover flips at each live step. On terminal edges a draw is neutral.
    """
    kernel = chain.live
    gain = np.stack([2 * scores - 1, 1 - 2 * scores])
    flexible, wait, _ = solve(kernel, gain, max_plies)

    def advance(value):
        return (kernel @ value[::-1].T).T

    # If the default is the opponent, a win by the mover is a default loss.
    next_loss = np.stack([chain.end[:, 2], chain.end[:, 0]])
    loss = np.zeros_like(gain)
    recovery = np.maximum(-gain, 0.)
    deadline = np.maximum(gain, 0.)
    parts = Attribution(*(np.zeros_like(gain) for _ in range(4)))
    yield 0, parts

    for r in range(1, max_plies + 1):
        loss = next_loss + advance(loss)
        recovery = advance(recovery)
        deadline = advance(deadline)
        switch = gain > wait[r] + 1e-12

        # After a switch, terminal outcomes favoring the old side are costly.
        # On live paths, expiry-only can still choose the old side if it recovers.
        parts = Attribution(
            loss,
            np.where(switch, loss, advance(parts.saved_loss)),
            np.where(switch, loss[::-1], advance(parts.forfeited_win)),
            np.where(switch, recovery, advance(parts.missed_recovery)),
        )
        # Independent check against the two Bellman values at every grid node.
        tol = 2e-8 * r
        np.testing.assert_allclose(parts.net, flexible[r] - deadline, rtol=0, atol=tol)
        if (parts.net < -tol).any() or (parts.net > loss + tol).any():
            raise ArithmeticError("Early access is outside its theoretical bounds")
        yield r, parts


def explain(model, test, summary):
    """Aggregate over the same live tickets as the backtest, without reading results."""
    ctx, p = coordinates(test, model.outcome.predict(features(test)))
    samples = {}
    for issue in summary.issue.unique():
        mask = (test.ply == 2 * issue).to_numpy()
        idx, weight = interpolate(ctx[mask], p[mask])
        samples[issue] = ((p[mask] >= .5).astype(int), idx, weight)

    rows = []
    for r, parts in decompose(model.chain, 2 * int(summary.moves.max())):
        if r % 2:
            continue
        for ticket in summary[summary.moves == r // 2].itertuples():
            # At purchase we hold the favored side. It is never advantageous
            # to switch immediately, so the continuation is linear within a cell.
            b, idx, w = samples[ticket.issue]
            if len(b) != ticket.games:
                raise ValueError("The sample does not match the supplied summary")

            def average(value):
                return FACE * np.mean((1 - w) * value[b, idx] + w * value[b, idx + 1])

            row = dict(issue=ticket.issue, moves=ticket.moves, games=ticket.games)
            row.update({key: average(value) for key, value in vars(parts).items()})
            row["net"] = average(parts.net)
            np.testing.assert_allclose(row["net"], ticket.early_extra_quote, atol=1e-7, rtol=0)
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["issue", "moves"]).reset_index(drop=True)
