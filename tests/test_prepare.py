"""Exercise a tiny archive join, including clock order and a missing evaluation."""
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from chooser.prepare import prepare


class JoinTests(unittest.TestCase):
    def test_score_orientation_and_carry(self):
        g = dict(g=1, url="test", tc="180+1", white="Hikaru", black="MagnusCarlsen",
                 date="2025-01-01", moves=["x"] * 26, post=list(range(180, 154, -1)))
        clocks = " ".join(f"[%clk 0:{s//60:02}:{s%60:02}]" for s in g["post"])
        raw = dict(url="test", end_time=1735689600, rules="chess", time_control="180+1",
                   rated=True, pgn='[Result "0-1"]\n' + clocks,
                   white=dict(uuid="a", result="resigned", rating=2200),
                   black=dict(uuid="b", result="win", rating=2100))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "fixture.zip")
            with ZipFile(path, "w") as z:
                z.writestr("chess_jump_study/games.jsonl", json.dumps(g))
                z.writestr("chess_jump_study/additional/games.jsonl", "")
                z.writestr("chess_jump_study/previous.jsonl", "[1,22,0.4,0.3]\n[1,23,0.1,0.2]")
            with self.assertRaises(ValueError):
                prepare(path, [tmp])
            Path(tmp, "sample_games_2025_01.json").write_text(json.dumps(dict(games=[raw])))
            panel = prepare(path, [tmp])
        self.assertEqual(panel.ply.tolist(), [22, 23, 24, 25])
        self.assertEqual(panel.q.tolist(), [.3, .8, .8, .8])
        self.assertEqual(panel.stale.tolist(), [0, 0, 1, 1])
        self.assertEqual(panel.tw.tolist(), [160, 158, 158, 156])
        self.assertEqual(panel.tb.tolist(), [159, 159, 157, 157])
        self.assertTrue((panel.result == 0).all())
        self.assertTrue(panel.gap.isna().all())
        self.assertEqual((panel.white.iat[0], panel.black.iat[0]), (2, 1))
