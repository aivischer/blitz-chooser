"""Run the full historical protocol or a clearly labelled synthetic smoke test."""
from argparse import ArgumentParser
from pathlib import Path
import json
import pandas as pd
from .attribution import explain
from .backtest import run


def main():
    p = ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--panel', type=Path)
    g.add_argument('--demo', action='store_true')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--neighbors', type=int, default=384)
    args = p.parse_args()
    if args.demo:
        from .synthetic import demo
        data = demo()
        print('SYNTHETIC sample. Do not interpret the numbers as historical.')
    else:
        data = pd.read_csv(args.panel)
    model, ledger, summary, report = run(data, neighbors=args.neighbors)
    report['source'] = 'synthetic' if args.demo else 'input panel'
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    test = data[data.date >= report['split']].sort_values(['date', 'game', 'ply']).reset_index(drop=True)
    attribution = explain(model, test, summary)
    attribution.to_csv(out / 'attribution.csv', index=False, float_format='%.8f')
    summary.to_csv(out / 'summary.csv', index=False, float_format='%.8f')
    (out / 'diagnostics.json').write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n')
    ledger.to_csv(out / 'ledger.csv.gz', index=False, float_format='%.10g', compression={'method': 'gzip', 'mtime': 0})
    model.save(out / 'model.npz')
    print(summary[['issue', 'moves', 'games', 'early_quote', 'early_gain', 'early_extra', 'early_switch',
                   'ended_unswitched']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
