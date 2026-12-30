"""Quote one live position from a CSV history or an explicitly hypothetical example."""
from argparse import ArgumentParser
import json
from pathlib import Path

import pandas as pd

from .contract import Model, SCHEDULES, price
from .forecast import KEYS


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--history", type=Path, help="One game through the current live position")
    source.add_argument("--example", action="store_true", help="Use an invented six-ply history")
    term = parser.add_mutually_exclusive_group()
    term.add_argument("--moves", type=int, default=5, help="Remaining full moves at purchase")
    term.add_argument("--plies", type=int, help="Half-moves left on an outstanding right")
    parser.add_argument("--default", choices=("white", "black", "best"), default="best")
    parser.add_argument("--schedule", choices=SCHEDULES, default="early")
    args = parser.parse_args()
    if args.example:
        history = pd.DataFrame({
            "game": 0, "ply": range(34, 41), "white": 1, "black": 2, "gap": 0,
            "q": [.52, .49, .53, .49, .57, .48, .54],
            "q10": [.50, .53, .54, .50, .55, .50, .56],
            "tw": [75, 71, 71, 67, 67, 65, 65],
            "tb": [50, 50, 47, 47, 43, 43, 39],
        })
    else:
        history = pd.read_csv(args.history, usecols=KEYS)
    if args.plies is not None and args.default == "best":
        parser.error("For a live ticket, specify --default white or --default black")
    quote = price(history, Model.load(args.model), args.moves, args.default, args.schedule,
                  remaining_plies=args.plies)
    print(json.dumps(quote, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
