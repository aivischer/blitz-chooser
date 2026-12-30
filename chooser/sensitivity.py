"""Check sensitivity to local smoothing and to an earlier calendar split."""
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

from .backtest import run


def sensitivity(panel):
    cases = [
        ("2025-07-01", "2025-09-01", k) for k in (192, 384, 768)
    ] + [("2025-05-01", "2025-07-01", 384)]
    rows = []
    for cut, stop, k in cases:
        _, _, table, report = run(panel[panel.date < stop], cut, (20,), (5,), k)
        row = dict(train_games=report["train"]["games"], test_start=cut,
                   test_stop_exclusive=stop, neighbors=k)
        fields = ["games", "dates", "early_quote", "early_gain", "early_extra_quote",
                  "early_extra", "predicted_end", "observed_end", "early_switch",
                  "deadline_switch", "gain_minus_quote_lo", "gain_minus_quote_hi"]
        row.update({key: table[key].iat[0] for key in fields})
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    table = sensitivity(pd.read_csv(args.panel))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False, float_format="%.8f")
    print(table.to_string(index=False))
