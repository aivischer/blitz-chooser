# Model and data notes

## Contract and clock

One ply is a move by one player. Sell immediately after Black's move $m$ while the game is live. A term of $H$ full moves gives $2H$ additional plies. A ticket has one default color, chosen at purchase by comparing its two fixed-color values. White wins a tie in that comparison. The experiment fixes this rule across schedules. It does not optimize the initial side jointly with the right to switch.

After each permitted live observation up to and including the deadline, the holder can switch once to the other color. If the game ends first, the open choice disappears. If the deadline passes without a switch, the original color stays fixed. A switch made before termination remains binding. In all cases the selected side pays 1 for a win, ½ for a draw and 0 for a loss, scaled by $100.

The last recorded move is treated as the terminal event. There is no decision on that board, even if that move coincides with expiry. PGN clock stamps cannot reliably tell us whether a bettor had a usable interval between a last move and a resignation or flag. This conservative convention can shorten the choice window. A game ending on the sale move is excluded before issue.

## Information and fitting

The position variable $q$ is the depth-14 Stockfish 18 evaluation on a bounded scale, logistic in centipawns divided by 150, with mate mapped to a boundary. The input studies used direct searches from move history, one thread, resetting the engine between searches. Depth 10 supplies a second measurement. The preparation code converts both to White's perspective. The scale is an evaluation convention. A value of 0.7 need not imply a 70% chance of winning.

The predictors use current evaluation, depth disagreement, two clocks, phase, side to move, trailing six-ply RMS changes, three player indicators and a prior rating gap. Interactions allow player-specific responses to evaluation and side to move. Everyone outside the three tracked players shares the reference category. Ratings are updated after each UTC date using the latest seen record. New accounts receive a neutral gap until both accounts have earlier observations. Test dates may use ratings known from earlier test dates. Model coefficients stay fixed. No elapsed time on the upcoming move enters the forecast.

1. Ridge regression estimates two conditional moments of $\Delta q=q_{n+2}-q_n$ on training positions with a live two-ply successor. The fitted drift is the mean. Volatility is the square root of the second moment minus the squared mean, floored at 0.01 in standard-deviation units. These are local player-conditioned estimates per move and reply. Large evaluation changes remain in the sample. No Gaussian path assumption is required.
2. Two regularized logistic regressions estimate $d=P(\text{draw})$ and $c=P(\text{White wins}\mid\text{decisive})$. The draw classifier uses the fitted volatility, and the decisive classifier uses the drift. All live training boards, including those immediately before termination, enter the outcome stage as applicable. This is a fresh fit using the earlier study's evaluations. It does not reuse coefficients estimated with later results.
3. White's three probabilities are $((1-d)c,d,(1-d)(1-c))$. White's expected payout fraction is $s=(1-d)c+d/2$. Pricing uses the mover's fraction $p=s$ or $1-s$, clipped to [0.005, 0.995] for the interpolation grid. Returned outcome probabilities are the unrounded classifier outputs.
4. Five folds grouped by UTC date generate out-of-fold training scores for transition estimation. The moment and outcome fits inside each fold use only the fold's training dates. This internal cross-fitting is not a rolling time evaluation. The outer time split keeps the later games out of every fitted coefficient and transition. Position-level training puts more weight on longer games. Evaluation at issue gives one vote to each eligible game.

## One-step law and pricing

There are 199 score levels and 12 contexts from phase (below ply 60, 60–99, 100+), minimum clock (below 30 seconds) and predicted volatility (at least 0.10). Each state takes 384 nearest training edges in score and context. An ordinal phase step, the clock flag and the volatility flag have distance penalties of 0.06, 0.09 and 0.06. Gaussian weights use bandwidth equal to the larger of 0.018 and 55% of the farthest distance.

A live observation contributes its **change** in expected score expressed from the current mover's perspective. Apply that change to the grid point, clip and flip the mover for the successor. Split mass linearly across adjacent grid points. An ending contributes the recorded outcome for the current mover. The terminal states are loss, draw and win. A tiny prior of total mass $10^{-6}$ split between 0 and 1 ensures support.

The predictive score and the smoothed transitions are estimated separately. To make the fixed-color value internally consistent, tilt each row's weights by $\exp(\beta x)$, where $x$ is its next score in the current mover's perspective. Solve for the row mean to equal today's score. With live matrix $K$, terminal matrix $B$ and mover score vector $p$, the code checks

$$
K\mathbf 1+B\mathbf 1=\mathbf 1,\qquad
K(\mathbf 1-p)+B(0,1/2,1)^\top=p.
$$

This is a consistency constraint within the estimated chain. It may change estimated termination frequencies. It does not establish that the estimated score process is a martingale in the historical data.

Write $b=1$ if the default side is the mover and $b=0$ otherwise. Its fixed payout fraction is $u_b=bp+(1-b)(1-p)$. Switching gains $g_b=1-2u_b$. With $r$ plies remaining the value **above the fixed ticket** satisfies

$$
A_0^b=\max(0,g_b),\qquad
C_r^b=K A_{r-1}^{1-b},\qquad
A_r^b=\max(g_b,C_r^b).
$$

At a restricted date use $C_r^b$ alone. Ties within $10^{-12}$ wait. Live and terminal branches are both present in the fixed-side price. Only live branches carry additional switching rights, which explains why the recursion uses the substochastic $K$ without renormalization. The probability of termination within $r$ plies is $\mathbf 1-K^r\mathbf 1$. At off-grid positions the algorithm interpolates continuation values before comparing actions.

The total quote in dollars is $100 \times (u_b+A_r^b)$. The value attributable solely to early access is the difference between the flexible and deadline-only premiums. The policy is optimal on the fitted discrete state grid. It is an approximation for a board whose full position and clock history contain more information.

## Why early exercise adds little

Compare two contracts with the same initial side. One can switch after any live ply. The other can switch only on the live deadline board. Let $\tau$ be the game's terminal ply and $h$ the deadline measured from purchase. Write $A_h$ and $D_h$ for the corresponding switch premiums in units of face value. In the fitted model,

$$
0 \le A_h-D_h \le \Pr(\tau\le h,\ \text{original side loses}).
$$

The first inequality follows because the flexible policy can wait. For the second, consider the first early switch. If the game is still live at expiry, the deadline policy can choose the very same side, with the benefit of additional information. It is at least as valuable in conditional expectation on those paths. If the game has ended, an early switch can earn at most one face value and can gain only when the original side lost. The argument assumes the ticket does not change how the players play and both policies use the same information and probability law. The bound applies to expectations. A finite historical sample can go either way.

There is also an exact decomposition. Write $E$ for the event of a strictly early switch. Let $u_h$ be the original side's expected payout at a live deadline and $x^+=\max(x,0)$. In face-value units,

$$
\begin{aligned}
A_h-D_h
&= \Pr(E,\tau\le h,\text{original side loses})\\
&\quad-\Pr(E,\tau\le h,\text{original side wins})\\
&\quad-\mathbb E[\mathbf 1_{E,\,\tau>h}(2u_h-1)^+].
\end{aligned}
$$

To see the last term, on surviving paths where a switch has already occurred, the holder owns $1-u_h$. The deadline policy gets $\max(u_h,1-u_h)$. The difference is the cost of having committed early. A terminal draw pays both sides equally. On paths without an early switch the policies agree.

The implementation propagates terminal losses, terminal wins and the live recovery cost through the transition matrix. When the policy switches, those three values are fixed for that state. At a wait node, the algorithm averages the successor contributions over live edges. It verifies their net against the difference between the two independently priced schedules at every grid point, for both default roles and all horizons. The standard run covers 95,520 positive-horizon combinations.

The move 20 to 25 experiment gives the following averages over all 342 tickets, including games with no switch.

| Model contribution | Cents per $100 ticket |
|:--|--:|
| Original side lost by expiry after an early switch | +4.047 |
| Original side won by expiry after an early switch | −0.206 |
| Game survived and the original side recovered | −0.624 |
| **Net early-access premium** | **3.216** |

The model's upper bound averages 20.535 cents. The estimated chance of any game ending by expiry is 4.47%, but the probability of the original favorite **losing** by expiry is only 0.205%. This distinction accounts for much of the small premium. The table uses model expectations with independently rounded entries. The observed difference on these 342 games was zero.

[Components for all contracts](results/attribution.csv) · [Calculation](chooser/attribution.py) · [Exact test cases](tests/test_attribution.py)

## Historical replay

The main contract uses $m=20$ and $H=5$. The sensitivity grid also covers moves 30, 40 and 50 and terms of 1, 3 and 10. Each cell uses only games live at its purchase time. The same eligible games are used for every policy within a cell. The episode ends at the first switch, the first terminal event or expiry. The final recorded result settles both the chosen side and the comparator.

The date bootstrap draws nine UTC dates with replacement for the main test and retains every ticket on each sampled date. Each of 10,000 draws recomputes a paired, ticket-weighted average. Intervals use the 2.5th and 97.5th percentiles with seed 271828. Intervals condition on the trained model, omit parameter uncertainty, and give no multiplicity correction across overlapping experiments. With few dates and rare switches, zero observed differences may produce a degenerate bootstrap interval.

**Reading the outputs**

- `summary.csv` contains dollars per ticket except counts, dates and probabilities. `early_quote` is the switch premium, `ticket_quote` includes the underlying side. `early_gain` is payout against choosing immediately. `early_extra` compares against deadline-only. `gain_minus_quote` is the incremental pricing error. `ticket_residual` includes underlying forecast error. Suffixes `_lo` and `_hi` denote bootstrap limits.
- `early_switch` and `deadline_switch` count actions before and at expiry under the flexible policy. `fallback` counts all tickets that never switched. `ended_unswitched` is a subset of those. `ended_after_switch` counts a different event. `extra_from_ended` and `extra_from_surviving` are contributions using the full cell denominator.
- `diagnostics.json` includes outcome log loss in nats and the three-class Brier score (sum across classes). The evaluation-only comparator uses logistic models based on signed and absolute evaluation. The nested comparator removes fitted drift and volatility. Both are trained on the same period.
- `ledger.csv.gz` contains one row per game and contract. A policy's `_at` field gives elapsed plies to switch or −1 if it never switched. `terminal_after` is elapsed plies to the terminal event. Terminal metadata is used only for scoring. `model.npz` stores coefficients, a sparse transition matrix and terminal probabilities, loadable with pickle disabled.

## Replication

The historical study used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and scikit-learn 1.8.0. For consistent runtime on many-core hosts set `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` and `OMP_NUM_THREADS=1`.

The archive join uses the previous study's `chess_jump_study.zip` and local Chess.com monthly JSON archives named `*_games_2025_MM.json`. It matches URLs, checks recorded dates, time controls, winner flags and clocks, and rejects conflicting duplicate records. Prior sampling screened for usable PGNs and excluded very long games. Of 1,419 matched January–August 3+1 games, three lacked a live board after ply 22. There are 99,847 live observations from 1,416 games. The last available evaluation is carried forward on 226 boards with missing searches. No result is imputed from an engine score.

```sh
python -m chooser.prepare --jump chess_jump_study.zip --months monthly/ more_monthly/ --out data/panel.csv.gz
```

If the prepared panel is already available, start here.

```sh
python -m chooser.run --panel data/panel.csv.gz --out runs/replay
python -m chooser.sensitivity --panel data/panel.csv.gz --out runs/replay/sensitivity.csv
```

For an independent dataset, use the same schema, one observation per live ply from 22 through the penultimate ply. The default split is July 1, 2025. Call `chooser.backtest.run(panel, cut="YYYY-MM-DD")` for a different boundary. Supply at least five training dates, two evaluation dates, games long enough for the requested issues and at least two live successors for some training paths.

| Field | Meaning |
|:--|:--|
| `game`, `ply` | Unique numeric game ID and number of completed half-moves |
| `white`, `black` | Player code, 1 Carlsen, 2 Nakamura, 3 Niemann, 0 pooled opponent |
| `q`, `q10` | White-perspective depth-14 and depth-10 evaluations in [0, 1] |
| `tw`, `tb` | Last observed White and Black clocks in seconds |
| `gap` | Earlier White minus Black rating, blank if unavailable |
| `date`, `stale` | ISO UTC date and carried-evaluation flag |
| `result`, `ending` | White's final 1, 0.5 or 0 and recorded termination type |

Only the first five rows of this table are required for live quotes. Supply one chronological prefix ending at the current observation. Seven boards provide all six trailing changes. Shorter histories use available changes. `examples/live.csv` is invented.
