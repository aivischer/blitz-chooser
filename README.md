# Blitz Chooser

**What is the right to change sides worth in a blitz chess game?**

Imagine backing White or Black after move 20. Your ticket pays $100 for a win, $50 for a draw and $0 for a loss. You can change sides once, up to move 25. If the game ends first, you keep the side you already hold. A player can resign on the very next move. When is waiting for more information worth that risk?

I priced this hypothetical contract and replayed the decisions on recorded games. For 342 historical tickets, the model priced the right to switch at **$2.77** on average. Switching added **$2.34** to the average payout. Almost all the modeled value came from being allowed to choose at the deadline. Access to earlier decisions accounted for **3.2 cents**.

![Model premium by value of the favored side, from $13.05 in close games to $0.06 in the most one-sided games](results/premium.svg)

[Interactive report](results/blitz-chooser-report.html) · [All 16 experiments](results/summary.csv) · [Forecast checks](results/diagnostics.json) · [Sensitivity](results/sensitivity.csv) · [Model and data notes](METHODS.md)

Download the HTML file and open it locally to compare purchase dates and deadlines. It runs offline.

## Main experiment

The input covers **1,416 rated 3+1 games** involving Magnus Carlsen, Hikaru Nakamura or Hans Niemann. Each player starts with three minutes and receives one second per move. I fit on 1,066 games from January through June 2025 and replayed 350 in July and August. Eight had already ended by the purchase point. Every other ticket stays in the sample, even if the game ends immediately afterward.

The ticket starts on the side with higher predicted expected score. The decision rule can switch after either player's move. A switch is final. The table compares policies on the same games, in dollars per $100 face value.

| Policy | Model value | Mean payout | Modeled increment | Realized increment |
|:--|--:|--:|--:|--:|
| Choose immediately | 77.66 | 79.68 | — | — |
| Switch only after Black's 25th move | 80.40 | 82.02 | 2.74 | 2.34 |
| Switch after any Black move through 25 | 80.43 | 82.02 | 2.77 | 2.34 |
| Switch after either player through 25 | 80.43 | 82.02 | 2.77 | 2.34 |

- **19 switches** occurred, 4 before expiry and 15 at expiry. Thirteen improved the payoff, five hurt it and one was a draw. All four early switches selected the same side the deadline rule later chose.
- **11 games ended** before a live deadline decision, including two on the deadline move. All 11 resolved on the original side. The model assigned 4.47% probability to ending by the deadline on average, compared with 3.22% observed.
- **Pricing error** averaged −$0.44 for the right alone, measured as realized increment minus model premium. A paired 95% date-bootstrap interval was −$2.05 to +$0.96. Nine test dates give limited precision. The observed gain is a change in gross payout. No traded price, fee or betting return was observed.

The early and deadline rules can disagree. In the exploratory move 40 to 45 replay, one game ended after the holder switched and before a deadline choice was possible. The early rule's total average payout advantage over deadline-only was $0.95 across those 210 tickets. The 16 experiments reuse games and should not be pooled as independent trials.

## Why is early access worth just three cents?

If the game reaches the deadline, a holder who waited can still choose either color. Acting early can help when a game ends before that decision **and the original side loses**. In the main experiment, the model put the chance of a game ending by expiry at 4.47%, but the chance of the initial favorite losing by then at only 0.205%.

That second probability gives an upper bound of 20.5 cents per $100 ticket. The fitted strategy saved 4.05 cents in expected losses. Giving up wins and missing recoveries cost 0.83 cents, leaving 3.22 cents. The same model valued early access at 19.76 cents for a five-move contract starting at move 50. The later group contains only games still in progress.

[Derivation and checks](METHODS.md#why-early-exercise-adds-little) · [Breakdown for all 16 contracts](results/attribution.csv)

## How the price works

1. **Forecast actual results.** Fit player-specific estimates of the signed change in Stockfish evaluation and its volatility over a move and reply. Feed those estimates, evaluation, player identities, clocks, game stage and other live inputs into separate models of draws and the winner given a decisive result.
2. **Model the next half-move.** Estimate the probabilities of continuing at a new score or ending in a win, draw or loss. Use forecasts from held-out training dates when constructing transitions. Adjust the transition weights to preserve the current expected payout of a fixed side.
3. **Work backward.** At each live decision compare the gain from switching now with the expected remaining switch value after the next half-move. A terminal branch contributes zero remaining switch value. The underlying ticket still settles on the actual game result.
4. **Replay forward.** Apply the rule to each observed prefix. Read the final result only to score the ticket. The replay tracks the value of acting early separately from the value of waiting to choose.

The estimates are expected payouts under a fitted probability model. They assume no discounting, execution friction, market spread or risk adjustment. The probability of a win, draw or loss cannot be recovered from drift and volatility alone.

## Run it

Tested with Python 3.12. From the project root, install the dependencies, run the tests and fit the deterministic synthetic example.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m chooser.run --demo --out runs/demo
python -m chooser.quote --model runs/demo/model.npz --example --moves 5
```

The demo uses invented data. The published tables use historical games. The repository includes the archive join, model, tests and aggregate results. The underlying game records and individual ticket ledger are excluded. [Input schema and historical replication](METHODS.md#replication) describe the required data.

With a fitted model, supply a CSV ending at a live position. For an existing ticket, pass its **original** side and the exact number of half-moves left.

```sh
python -m chooser.quote --model runs/demo/model.npz --history examples/live.csv --moves 5
python -m chooser.quote --model runs/demo/model.npz --history examples/live.csv --default black --plies 3
```

The quote contains win/draw/loss probabilities, drift, volatility, default value, switch premium, continuation value, exercise decision and probability of game end by expiry. Stop querying after a switch or game end.

## What held up

The main premium ranged from **$2.71 to $2.77** when the local transition fit used 192 to 768 neighbors. An earlier January–April fit, replayed on 329 eligible May–June games, priced the right at $2.89 against a $2.74 realized increment.

At move 20 the outcome model beat a simple evaluation-only benchmark on three-way log loss (0.686 versus 0.973). Removing the two fitted moments from an otherwise similar predictor gave 0.684. The sample provides no evidence that adding the moments improved outcome forecasts. Their contribution to option valuation is a separate question, since volatility also affects the transition model.

These games were used in earlier chess studies. The time split tests a frozen fit on later observations, and the results remain exploratory.
