import json
import tempfile
import unittest
from pathlib import Path

from mk64_ai.evaluation import summarize


class EvaluationTests(unittest.TestCase):
    def evaluate(self, rows, state="DONE"):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "summary.json").write_text(json.dumps({"run_id":"test", "state":state,
                "acknowledged_frames":6*(len(rows)-1)}))
            (path / "decisions.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
            return summarize(path)

    def row(self, frame, index, lap, mode="path", distance=0):
        return {"telemetry":{"frame":frame,"nearest":index,"lap":lap,"path_count":631},
                "steering":{"mode":mode,"path_distance":distance}}

    def test_finish_wrap_is_forward_and_terminal_observation_has_no_duration(self):
        rows = [self.row(100,630,2,distance=120), self.row(106,0,3,distance=150)]
        report = self.evaluate(rows,"FINISHED")
        self.assertTrue(report["finished"])
        self.assertEqual(report["backwards_path_steps"],0)
        self.assertEqual(report["far_from_path_frames"],6)
        self.assertEqual(report["lap_crossings"],[{"lap":3,"elapsed_frames":6}])

    def test_recovery_episode_and_reverse_wrap(self):
        rows = [self.row(0,0,0,"brake_to_align"), self.row(6,630,0,"align"),
                self.row(12,629,0), self.row(18,630,0,"align")]
        report = self.evaluate(rows)
        self.assertFalse(report["finished"])
        self.assertEqual(report["recovery_episodes"],2)
        self.assertEqual(report["backwards_path_steps"],2)

    def test_missing_observation_rejected(self):
        with self.assertRaises(ValueError):
            self.evaluate([self.row(0,1,0), self.row(12,2,0)])
