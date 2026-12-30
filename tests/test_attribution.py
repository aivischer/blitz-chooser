"""Exact checks on the cost of switching before expiry."""
import unittest

import numpy as np
from scipy.sparse import csr_matrix

from chooser.attribution import decompose
from chooser.pricing import Chain


class AttributionTests(unittest.TestCase):
    def test_early_switch_can_save_a_loss_and_miss_a_recovery(self):
        # At each step the mover wins immediately with probability 3/4.
        # Otherwise the other player obtains the same .8 mover score.
        chain = Chain(csr_matrix([[.25]]), np.array([[0., 0., .75]]))
        by_horizon = dict(decompose(chain, 2, np.array([.8])))
        self.assertEqual(by_horizon[0].net.max(), 0.)
        two = by_horizon[2]
        # For an initial mover holding its own side, the first ply must
        # survive to switch. A second live step then restores its advantage.
        self.assertAlmostEqual(two.saved_loss[1, 0], .25 * .75)
        self.assertAlmostEqual(two.forfeited_win[1, 0], 0.)
        self.assertAlmostEqual(two.missed_recovery[1, 0], .25**2 * .6)
        self.assertAlmostEqual(two.net[1, 0], .15)

    def test_no_termination_means_no_early_premium(self):
        # A fair position splits into .8 and .2 then preserves fixed-color
        # values while the mover alternates. The deadline still has value.
        k = csr_matrix([[0, .5, .5], [0, 0, 1], [0, 1, 0]])
        chain = Chain(k, np.zeros((3, 3)))
        for _, value in decompose(chain, 20, np.array([.5, .8, .2])):
            np.testing.assert_allclose(value.net, 0., atol=1e-12)

    def test_draws_cancel_and_wrong_switch_costs_full_face(self):
        # Mover's score is .7 + .5 * .2 = .8. If the old side is the
        # opponent, switching gains on .7, loses on .1, and draws on .2.
        chain = Chain(csr_matrix((1, 1)), np.array([[.1, .2, .7]]))
        value = dict(decompose(chain, 1, np.array([.8])))[1]
        self.assertAlmostEqual(value.loss_bound[0, 0], .7)
        self.assertAlmostEqual(value.saved_loss[0, 0], .7)
        self.assertAlmostEqual(value.forfeited_win[0, 0], .1)
        self.assertAlmostEqual(value.net[0, 0], .6)
        self.assertAlmostEqual(value.net[1, 0], 0.)


if __name__ == "__main__":
    unittest.main()
