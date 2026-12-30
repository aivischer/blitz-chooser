"""End-to-end checks with deterministic synthetic observations."""
import tempfile
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from chooser.backtest import run, split, intervals
from chooser.contract import Model, first_switch, price, schedule
from chooser.forecast import KEYS, features, regress
from chooser.pricing import P, PAY, coordinates
from chooser.synthetic import demo


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = demo(games=112)
        cls.train, cls.test = split(cls.panel)
        cls.model, cls.ledger, cls.summary, _ = run(
            cls.panel, issues=(20,), terms=(0, 5), neighbors=40)

    def test_absent_outcome_in_small_fold(self):
        weights = regress(np.zeros((4, 2)), np.zeros(4))
        np.testing.assert_allclose(weights, [np.log(1/9), 0, 0])
        empty = regress(np.zeros((0, 2)), np.array([]))
        np.testing.assert_allclose(empty, 0)

    def test_no_overlap(self):
        self.assertLess(self.train.date.max(), self.test.date.min())
        self.assertTrue(set(self.train.game).isdisjoint(self.test.game))

    def test_bad_inputs(self):
        for frame in (self.panel.drop(index=1), pd.concat([self.panel, self.panel.iloc[:1]])):
            with self.assertRaises(ValueError):
                split(frame)
        live = self.test[self.test.game == self.ledger.game.iat[0]].iloc[:6].copy()
        live.loc[live.index[-1], "q"] = 1.1
        with self.assertRaises(ValueError):
            price(live, self.model)

    def test_no_future_in_live_features(self):
        path = self.test[self.test.game == self.ledger.game.iat[0]].copy()
        before = path.iloc[:19][KEYS]
        # Changing terminal results and all future evaluations must have no
        # effect up to and including the sale, even on the six-ply statistic.
        path.loc[path.ply > 40, "q"] = .1
        path["result"] = .5
        for x, y in zip(features(before), features(path)):
            np.testing.assert_array_equal(x, y[:len(x)])

    def test_prefix_replay_matches_vectorized_backtest(self):
        table = schedule(self.model.chain, 10, "early")
        for ticket in self.ledger[self.ledger.moves == 5].itertuples():
            history = self.test.loc[self.test.game == ticket.game, KEYS]
            prefix = history[history.ply <= 40]
            quote = price(prefix, self.model)
            self.assertAlmostEqual(quote["switch_premium"], ticket.early_quote)
            self.assertAlmostEqual(quote["ended_by_deadline"], ticket.end_probability)
            self.assertAlmostEqual(quote["white_win"] + quote["draw"] + quote["black_win"], 1.)
            self.assertFalse(quote["exercise_now"])
            f = self.model.outcome.predict(features(history))
            ctx, p = coordinates(history, f)
            start = 40 - history.ply.iat[0]
            j = first_switch(table, ctx[start:], p[start:], history.ply.iloc[start:],
                             ticket.white_default, 10)
            self.assertEqual(j, ticket.early_at)
            self.assertLess(j, ticket.terminal_after)

    def test_absorbing_chain_and_zero_horizon(self):
        k = self.model.chain
        np.testing.assert_allclose(k.live@(1-P) + k.end@PAY, P, atol=1e-8)
        np.testing.assert_allclose(k.live.sum(axis=1).A1 + k.end.sum(axis=1), 1.)
        zero = self.ledger[self.ledger.moves == 0]
        self.assertTrue((zero.early_at == -1).all())
        np.testing.assert_allclose(zero.early_quote, 0)
        np.testing.assert_allclose(zero.end_probability, 0)
        np.testing.assert_allclose(zero.early_cash, zero.base_cash)

    def test_half_move_left(self):
        h = self.test[self.test.game == self.ledger.game.iat[0]].iloc[:20]
        a = price(h, self.model, side="black", remaining_plies=1)
        b = price(h, self.model, side="black", kind="deadline", remaining_plies=1)
        self.assertAlmostEqual(a["switch_premium"], max(a["switch_now_gain"], b["switch_premium"]))
        self.assertEqual(a["remaining_plies"], 1)
        self.assertFalse(b["exercise_now"])

    def test_portable_fit(self):
        h = self.test[self.test.game == self.ledger.game.iat[0]].iloc[:19]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "fit.npz")
            self.model.save(path)
            loaded = Model.load(path)
            self.assertEqual(price(h, self.model), price(h, loaded))

    def test_date_bootstrap_weights_and_pairing(self):
        data = pd.DataFrame(dict(date=["a", "a", "b"], x=[1, 3, -3], minus=[-1, -3, 3]))
        ci = intervals(data, nboot=200)
        np.testing.assert_allclose(ci["x"], [-3, 2])
        np.testing.assert_allclose(ci["minus"], [-2, 3])


if __name__ == "__main__":
    unittest.main()
