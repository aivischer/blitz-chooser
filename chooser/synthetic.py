"""Deterministic, generated paths for exercising the complete pipeline offline."""
import numpy as np
import pandas as pd
from scipy.special import expit


def demo(seed=17, games=280):
    """Fictitious paths with clock pressure and absorbing outcomes. No actual games."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2025-05-06", periods=16, freq="7D").strftime("%Y-%m-%d")
    rows = []
    for game in range(games):
        day = days[game % len(days)]
        white, black = rng.permutation([0, rng.integers(1, 4)])
        strength = np.array([0., .42, .35, .23])
        gap = float(rng.normal(0, 110))
        edge = strength[white] - strength[black] + gap / 400
        q = rng.normal(.05, .6)
        clocks = rng.uniform(90, 170, 2)
        path = []
        for ply in range(22, 160):
            path.append((game, day, ply, white, black, *clocks, gap,
                         expit(q + rng.normal(0, .13)), expit(q), 0))
            side = ply % 2
            pressure = 1 / (1 + clocks[side] / 20)
            clocks[side] = max(0, clocks[side] + 1 - rng.exponential(3.3))
            q += .017 * edge + rng.standard_t(4) * (.12 + .15 * pressure)
            if clocks[side] == 0 or rng.random() < .003 + .09 * expit(abs(q) * 2 - 6):
                break
        if clocks[side] == 0:
            score = float(side)
            reason = "timeout"
        elif rng.random() < .32 * np.exp(-abs(q)):
            score, reason = .5, "draw"
        else:
            score, reason = float(rng.random() < expit(q + edge)), "resigned"
        rows.extend((*r, score, reason) for r in path)
    cols = "game date ply white black tw tb gap q10 q stale result ending".split()
    return pd.DataFrame(rows, columns=cols)
