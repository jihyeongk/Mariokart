import unittest
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from mk64_ai.dataset import HORIZON, chronological_split, future_actions, player_view
from mk64_ai.model import ensure_separate_recordings, features, fit, metrics, predict


class TemporalDataTests(unittest.TestCase):
    def test_future_only_and_short_item_tap(self):
        rows = [dict(stick_x=i, stick_y=0, a=1, b=0, z=int(i in (0, 2)), r=0) for i in range(8)]
        labels = future_actions(rows, 0)
        self.assertAlmostEqual(labels[0, 0], 1/127)
        self.assertEqual(labels[:, 4].tolist(), [0, 1, 0, 0, 0, 0])
        self.assertIsNone(future_actions(rows, 7))

    def test_validation_gap_covers_entire_target_sequence(self):
        frames = np.arange(0, 1200, 6)
        train, validation, _ = chronological_split(frames, frames + HORIZON)
        self.assertGreater(frames[validation].min() - (frames[train]+HORIZON).max(), 60)
        self.assertFalse(set(train) & set(validation))

    def test_top_and_bottom_views_do_not_mix(self):
        raw = np.zeros((240, 320, 3), dtype=np.uint8)
        raw[:120, :, 0] = 255
        raw[120:, :, 2] = 255
        image = Image.fromarray(raw)
        self.assertEqual(player_view(image, 1).getpixel((30, 30)), (255, 0, 0))
        self.assertEqual(player_view(image, 2).getpixel((30, 30)), (0, 0, 255))


class ModelTests(unittest.TestCase):
    def test_copied_recording_cannot_be_independent_evaluation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ('train', 'evaluation'):
                (root/name).mkdir()
                (root/name/'summary.json').write_text(json.dumps({'source_sha256': 'same-source'}))
            with self.assertRaises(ValueError):
                ensure_separate_recordings(root/'train', root/'evaluation')
            (root/'evaluation'/'summary.json').write_text(json.dumps({'source_sha256': 'different-source'}))
            ensure_separate_recordings(root/'train', root/'evaluation')

    def test_fit_and_inference_preserve_action_shape(self):
        rng = np.random.default_rng(8)
        x = features(rng.integers(0, 256, (8, 4, 4, 3), dtype=np.uint8))
        y = rng.uniform(0, 1, (8, 6, 6))
        weights, bias = fit(x, y.reshape(8, -1), alpha=1e-6)
        actual = predict(x, x, weights, bias, gamma=10)
        self.assertEqual(actual.shape, y.shape)
        self.assertLess(np.abs(actual-y).max(), 1e-4)

    def test_absent_item_positives_are_not_perfect_recall(self):
        values = np.zeros((3, 6, 6))
        result = metrics(values, values, np.ones((3, 6)))
        self.assertIsNone(result['buttons']['z']['recall'])
        self.assertIsNone(result['buttons']['z']['f1'])


if __name__ == "__main__":
    unittest.main()
