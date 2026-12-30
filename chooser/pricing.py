"""A killed Markov chain and finite-horizon optimal switching, in units of face value."""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from .forecast import EPS

# p = expected score of the player to move, flipped at each transition.
GRID = np.linspace(EPS, 1 - EPS, 199)
M = len(GRID)
CONTEXTS = np.array(np.unravel_index(np.arange(12), (3, 2, 2))).T
P = np.tile(GRID, len(CONTEXTS))
PAY = np.array([0., .5, 1.])


def coordinates(a, f):
    """Binned phase, clock pressure, fitted volatility, and continuous mover score."""
    n = a.ply.to_numpy()
    phase = (n >= 60).astype(int) + (n >= 100)
    low = np.minimum(a.tw, a.tb).to_numpy() < 30
    high = f.sd >= .10
    ctx = (phase * 2 + low) * 2 + high
    p = np.where(n % 2 == 0, f.score, 1 - f.score)
    return ctx, np.clip(p, GRID[0], GRID[-1])


def interpolate(ctx, p):
    x = np.clip((p - GRID[0]) / (GRID[1] - GRID[0]), 0, M - 1)
    k = np.minimum(x.astype(int), M - 2)
    return ctx * M + k, x - k


def tilt(outcomes, weights, target):
    """Exponential tilt of each row to its given mean (probability coherence)."""
    # The caller provides strictly positive support on 0 and 1.
    logw = np.log(weights)
    left = np.full(len(target), -8192.)
    right = -left
    for _ in range(46):
        beta = (left + right) / 2
        v = logw + beta[:, None] * outcomes
        w = np.exp(v - v.max(axis=1, keepdims=True))
        w /= w.sum(axis=1, keepdims=True)
        small = (w * outcomes).sum(axis=1) < target
        left = np.where(small, beta, left)
        right = np.where(small, right, beta)
    return w


@dataclass
class Chain:
    live: csr_matrix   # subprobability kernel conditional on today's live state
    end: np.ndarray    # next ply absorption: loss / draw / win in current mover terms

    def check(self):
        np.testing.assert_allclose(self.live.sum(axis=1).A1 + self.end.sum(axis=1), 1., atol=1e-10)
        np.testing.assert_allclose(self.live @ (1 - P) + self.end @ PAY, P, atol=1e-8, rtol=0.)
        if np.min(self.live.data) < 0 or self.end.min() < 0:
            raise ValueError("Negative mass")

    @classmethod
    def fit(cls, a, f, neighbors=384):
        # Each historical edge is used once, including the edge into game over.
        if neighbors < 2 or len(a) < 2:
            raise ValueError("At least two transitions and two neighbors required")
        ctx, p = coordinates(a, f)
        gid = a.game.to_numpy()
        dead = np.r_[gid[1:] != gid[:-1], True]
        y = a.result.to_numpy()
        terminal = np.where(a.ply.to_numpy() % 2 == 0, y, 1 - y)
        dp = (1 - np.roll(p, -1)) - p  # signed change from the CURRENT mover's perspective
        nxt = np.roll(ctx, -1)
        rows, cols, probs = [], [], []
        exit_probs = np.zeros((len(P), 3))
        # K-nearest score shocks with soft context matching. Distance penalties
        # equal 6, 9, 6 percentage points of score for phase, time and volatility.
        penalty = np.array([.06, .09, .06])
        tree = cKDTree(np.column_stack([p, CONTEXTS[ctx] * penalty]))
        for group, tag in enumerate(CONTEXTS):
            q = np.column_stack([GRID, np.tile(tag * penalty, (M, 1))])
            dist, ix = tree.query(q, k=min(neighbors, len(p)))
            bw = np.maximum(dist[:, -1:] * .55, .018)
            w = np.exp(-.5 * (dist / bw)**2)
            w /= w.sum(axis=1, keepdims=True)
            done = dead[ix]
            # Use changes, not raw neighbor levels. Do not invent volatility
            # just because neighboring games have slightly different starting p.
            x = np.where(done, terminal[ix], np.clip(GRID[:, None] + dp[ix], EPS, 1 - EPS))
            # Tiny symmetric-support prior guarantees feasibility in sparse tails.
            support = np.tile([0., 1.], (M, 1))
            prior = 1e-6 * np.column_stack([1 - GRID, GRID])
            ww = tilt(np.hstack([x, support]), np.hstack([w, prior]), GRID)
            edge = ww[:, :-2]
            rid = group * M + np.arange(M)
            for j, ret in enumerate(PAY):
                exit_probs[rid, j] = (edge * done * (x == ret)).sum(axis=1)
            exit_probs[rid, 0] += ww[:, -2]
            exit_probs[rid, 2] += ww[:, -1]
            # A live edge flips the mover. Preserve the conditional mean when
            # distributing its endpoint between two adjacent grid nodes.
            ok = ~done
            dest, alpha = interpolate(nxt[ix][ok], 1 - x[ok])
            rr = np.broadcast_to(rid[:, None], ix.shape)[ok]
            rows.extend([rr, rr])
            cols.extend([dest, dest + 1])
            probs.extend([edge[ok] * (1 - alpha), edge[ok] * alpha])
        A = csr_matrix((np.concatenate(probs), (np.concatenate(rows), np.concatenate(cols))),
                     shape=(len(P), len(P)))
        A.eliminate_zeros()
        chain = cls(A, exit_probs)
        chain.check()
        return chain


def solve(live, intrinsic, max_plies, stride=1):
    """Values over a fixed default. Rows 0/1 mean default is opponent/mover.

    Exercise is permitted at expiry, then every stride plies counting back.
    An edge into game over contributes zero *increment*, not zero ticket cash.
    """
    if max_plies < 0 or stride < 1:
        raise ValueError("Invalid exercise schedule")
    values = np.empty((max_plies + 1, *intrinsic.shape))
    wait = np.zeros_like(values)
    survival = np.ones((max_plies + 1, live.shape[0]))
    values[0] = np.maximum(intrinsic, 0.)
    for r in range(1, max_plies + 1):
        wait[r] = (live @ values[r - 1, ::-1].T).T
        values[r] = np.maximum(intrinsic, wait[r]) if r % stride == 0 else wait[r]
        survival[r] = live @ survival[r - 1]
    return values, wait, 1 - survival


class Surface:
    def __init__(self, chain, plies, stride=1):
        self.stride = stride
        self.values, self.wait, self.killed = solve(chain.live, np.stack([2 * P - 1, 1 - 2 * P]), plies, stride)

    def lookup(self, context, p, fallback_mover, r):
        if np.any(np.asarray(r) < 0) or np.any(np.asarray(r) >= len(self.wait)):
            raise ValueError("Outside pricing horizon")
        m = np.asarray(fallback_mover, dtype=int)
        ix, alpha = interpolate(context, p)
        def interp(a):
            return a[r, m, ix] * (1 - alpha) + a[r, m, ix + 1] * alpha
        wait = interp(self.wait)
        default = np.where(m, p, 1 - p)
        now = 1 - 2 * default
        exercise = (np.asarray(r) % self.stride == 0) & (now > wait + 1e-12)
        premium = np.where(exercise, now, wait)
        killed = self.killed[r, ix] * (1 - alpha) + self.killed[r, ix + 1] * alpha
        return default, premium, exercise, killed, wait
