"""Numerical identities and analytically soluble stopping problems."""
import unittest

import numpy as np
from scipy.sparse import csr_matrix, diags

from chooser.contract import first_switch, schedule, settle
from chooser.pricing import Chain, P, solve, tilt


class RecursionTests(unittest.TestCase):
    def test_hand_priced_stopping_problem(self):
        # Each mover wins on the next edge with probability .75. Otherwise
        # play continues with the opponent to move. Mover's fair score is
        # .75 + .25 * (1 - .8) = .8. If the first move is nonterminal the
        # other side is worth .8 and the switch is worth .6. At two plies
        # the original side is favored again, so waiting to expiry pays zero.
        live = csr_matrix([[.25]])
        gain = np.array([[.6], [-.6]])
        values, _, ended = solve(live, gain, 2)
        delayed, _, _ = solve(live, gain, 2, stride=3)
        self.assertAlmostEqual(values[2, 1, 0], .25 * .6)
        self.assertAlmostEqual(delayed[2, 1, 0], 0.)
        self.assertAlmostEqual(ended[2, 0], 1 - .25**2)
        # Independent enumeration of total ticket payoff on the tree.
        self.assertAlmostEqual(.8 + values[2, 1, 0], .75 + .25 * .8)

    def test_sure_end_precludes_waiting(self):
        v, w, e = solve(csr_matrix((1, 1)), np.array([[.2], [-.2]]), 3)
        np.testing.assert_allclose(w, 0)
        np.testing.assert_allclose(e[1:], 1)
        np.testing.assert_allclose(v[:, 0, 0], .2)
        np.testing.assert_allclose(v[:, 1, 0], 0)

    def test_tilt_preserves_means_in_tails(self):
        targets = np.array([.005, .4, .5, .995])
        y = np.tile([0., .4, 1.], (4, 1))
        w = tilt(y, np.tile([1e-9, 1., 1e-9], (4, 1)), targets)
        np.testing.assert_allclose(w.sum(axis=1), 1)
        np.testing.assert_allclose((w*y).sum(axis=1), targets, atol=1e-9)

    def test_more_flexibility_never_reduces_value(self):
        k = csr_matrix([[.25, .50], [.05, .70]])
        g = np.array([[.2, -.4], [-.2, .4]])
        early, _, end = solve(k, g, 10)
        pairs, _, _ = solve(k, g, 10, 2)
        deadline, _, _ = solve(k, g, 10, 11)
        self.assertTrue((early >= pairs).all() and (pairs >= deadline).all())
        self.assertTrue((np.diff(early, axis=0) >= -1e-12).all())
        np.testing.assert_allclose(end[:, 0], 1 - .75**np.arange(11))

    def test_edge_validation(self):
        with self.assertRaises(ValueError):
            solve(csr_matrix([[1.]]), np.zeros((2, 1)), 2, stride=0)


class SettlementTests(unittest.TestCase):
    def setUp(self):
        # A score-preserving chain with no live successor. This forces
        # exercise immediately when it is advantageous at a live observation.
        dead = np.column_stack([1-P, np.zeros_like(P), P])
        self.chain = Chain(diags(np.zeros_like(P), format="csr"), dead)
        self.any = schedule(self.chain, 4, "early")

    def action(self, path, white=True, kind="early"):
        plies = np.arange(40, 40+len(path))
        mover = np.where(plies%2 == 0, path, 1-np.array(path))
        return first_switch(schedule(self.chain, 4, kind), [0]*len(path),
                            mover, plies, white, 4)

    def test_exercise_is_irrevocable(self):
        self.assertEqual(self.action([.61, .29, .99, .99]), 1)
        self.assertEqual(self.action([.39, .71, .01, .01], white=False), 1)
        self.assertEqual(settle(1., True, True), 0.)
        self.assertEqual(settle(1., False, True), 100.)

    def test_terminal_move_is_never_a_decision(self):
        # Four live observations mean that the fourth subsequent move
        # ends the game. A fifth live observation would allow a choice.
        self.assertEqual(self.action([.6, .6, .6, .6]), -1)
        self.assertEqual(self.action([.6, .6, .6, .6, .1]), 4)
        self.assertEqual(self.action([.6, .6, .6, .6, .7, .1]), -1)
        self.assertEqual(self.action([.6]), -1)
        self.assertEqual(settle(0., True, False), 0.)
        self.assertEqual(settle(0., False, False), 100.)

    def test_alternative_exercise_dates(self):
        path = [.6, .4, .3, .6, .5]
        self.assertEqual(self.action(path), 1)
        self.assertEqual(self.action(path, kind="full_move"), 2)
        self.assertEqual(self.action(path, kind="deadline"), -1)

    def test_draw_and_tie(self):
        self.assertEqual(self.action([.5]*5), -1)
        for white in (False, True):
            for switched in (False, True):
                self.assertEqual(settle(.5, white, switched), 50.)

    def test_invalid_remaining_time(self):
        with self.assertRaises(ValueError):
            self.any.lookup(0, .9, 1, 5)


if __name__ == "__main__":
    unittest.main()
