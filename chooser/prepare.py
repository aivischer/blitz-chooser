"""Join archived Stockfish scores to recorded results. No network or engine required."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd

# The same label is used if a player changed handle between archive snapshots.
PLAYERS = {"magnuscarlsen": 1, "hikaru": 2, "hansontwitch": 3}
OUTCOMES = {"1-0": 1., "1/2-1/2": .5, "0-1": 0.}
FIRST = 22  # position after Black's eleventh move


def games_and_scores(source):
    games, scores = {}, {}
    with ZipFile(source) as z:
        for sub in ("", "additional/"):
            base = "chess_jump_study/" + sub
            with z.open(base + "games.jsonl") as file:
                for g in map(json.loads, file):
                    if g["tc"] == "180+1" and "2025-01-01" <= g["date"] < "2025-09-01":
                        if g["g"] in games:
                            raise ValueError("Duplicate physical game ID")
                        games[g["g"]] = g
            for fname in ("previous", "additional", "endpoints"):
                path = base + fname + ".jsonl"
                if path not in z.namelist():
                    continue
                with z.open(path) as file:
                    for gid, n, shallow, deep in map(json.loads, file):
                        if gid not in games:
                            continue
                        pair = (float(shallow), float(deep))
                        if scores.setdefault((gid, n), pair) != pair:
                            raise ValueError("Conflicting evaluations")
    return games, scores


def date_utc(raw):
    return datetime.fromtimestamp(raw["end_time"], timezone.utc).date().isoformat()


def seconds(s):
    h, m, sec = map(float, s.split(":"))
    return h * 3600 + m * 60 + sec


def read_months(roots, urls):
    """Restrict to matching URLs. Use account UUID for lagged ratings after name changes."""
    games = {}
    for root in roots:
        for f in sorted(Path(root).glob("*_games_2025_0[1-8].json")):
            for game in json.loads(f.read_bytes())["games"]:
                url = game["url"]
                if url in urls:
                    if url in games and (games[url]["end_time"] != game["end_time"] or
                                         result(games[url]) != result(game)):
                        raise ValueError("Inconsistent archive copies")
                    games[url] = game
    missing = urls - set(games)
    if missing:
        raise ValueError(f"Missing {len(missing)} original results. No engine-label substitution.")
    return games


def result(raw):
    token = re.search(r'\[Result "([^"]+)"\]', raw["pgn"])[1]
    score = OUTCOMES[token]
    if (raw["white"]["result"] == "win") != (score == 1) or (raw["black"]["result"] == "win") != (score == 0):
        raise ValueError("Result and winner mismatch")
    return score


def ending(raw):
    if result(raw) == .5:
        return "draw"
    loser = "black" if result(raw) == 1 else "white"
    return raw[loser]["result"]


def prepare(source, roots):
    games, scores = games_and_scores(source)
    urls = {g["url"] for g in games.values()}
    if len(urls) != len(games):
        raise ValueError("Repeated game URL")
    raw = read_months(roots, urls)
    days = defaultdict(list)
    seen = set()
    for g in games.values():
        r = raw[g["url"]]
        if date_utc(r) != g["date"] or r["time_control"] != "180+1" or r["rules"] != "chess" or not r["rated"]:
            raise ValueError("Incompatible archive record")
        if len(g["moves"]) <= FIRST:
            continue
        signature = (tuple(g["moves"]), tuple(g["post"]))
        if signature in seen:
            raise ValueError("Duplicated moves and times")
        seen.add(signature)
        archived = [seconds(s) for s in re.findall(r'\[%clk ([\d:.]+)\]', r["pgn"])]
        if len(g["moves"]) != len(g["post"]) or not np.array_equal(archived, g["post"]):
            raise ValueError("Clock path does not match PGN")
        days[g["date"]].append(g)
    records, prior = [], {}
    for day in sorted(days):
        updates = {}
        for g in sorted(days[day], key=lambda a: (raw[a["url"]]["end_time"], a["g"])):
            r = raw[g["url"]]
            ids = [r[c]["uuid"] for c in ("white", "black")]
            # Neither rating from this game is used until the next UTC date.
            gap = prior[ids[0]] - prior[ids[1]] if all(i in prior for i in ids) else None
            updates.update(zip(ids, [r["white"]["rating"], r["black"]["rating"]]))
            w, b = (PLAYERS.get(g[c].lower(), 0) for c in ("white", "black"))
            gid, post, y, finish = g["g"], g["post"], result(r), ending(r)
            q = q10 = None
            # n = completed plies. There is never an opportunity at the last board.
            for n in range(20, len(post)):
                pair = scores.get((gid, n))
                if pair is not None:
                    q10, q = pair if n % 2 == 0 else tuple(1 - v for v in pair)
                if n < FIRST:
                    continue
                if q is None:
                    raise ValueError(f"No earlier evaluation for game {gid}")
                tw, tb = post[n - 2:n] if n % 2 == 0 else post[n - 2:n][::-1]
                records.append((gid, day, n, w, b, tw, tb, gap, q10, q, int(pair is None), y, finish))
        prior.update(updates)
    cols = "game date ply white black tw tb gap q10 q stale result ending".split()
    return pd.DataFrame.from_records(records, columns=cols)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jump", type=Path, required=True)
    parser.add_argument("--months", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    panel = prepare(args.jump, args.months)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    panel.to_csv(args.out, index=False, float_format="%.12g", compression={"method": "gzip", "mtime": 0})
    print(f"{panel.game.nunique()} games, {len(panel)} live positions, {panel.stale.sum()} carried scores")
