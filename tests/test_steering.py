import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from mk64_ai.steering import RoadGuard, TunnelGuard, road_target
from mk64_ai.live import apply_item_policy, run_trial


class TunnelGuardTests(unittest.TestCase):
    def test_white_lane_marking_does_not_split_the_road(self):
        image = Image.new("RGB", (320,240), (0,120,0))
        image.paste((80,80,80), (60,155,260,190))
        without_line = road_target(image)
        image.paste((255,255,255), (150,155,160,190))
        self.assertAlmostEqual(road_target(image), without_line, delta=2)

    def test_prolonged_lost_road_can_trigger_recovery_despite_animation(self):
        guard = RoadGuard()
        actions = np.zeros((6,6), dtype=int)
        actions[:,2] = 1
        for seq in range(20):
            image = Image.new("RGB", (320,240), (0,80+80*(seq%2),0))
            actual, info = guard.apply(image, actions)
        self.assertEqual(info["mode"], "reverse")
        self.assertTrue(np.all(actual[:,2] == 0))

    def test_corner_turns_toward_asphalt_without_mutating_model(self):
        with Image.open(Path(__file__).parent / "fixtures/corner.png") as image:
            model = np.zeros((6,6), dtype=int)
            model[:,0] = 100
            actual, info = RoadGuard().apply(image, model)
            self.assertEqual(info["mode"], "road")
            self.assertLess(actual[0,0], 0)
            self.assertTrue(np.all(model[:,0] == 100))

    def test_stalled_recovery_is_bounded_and_overrides_item_pulse(self):
        with Image.open(Path(__file__).parent / "fixtures/wall.png") as image:
            guard = RoadGuard()
            actions = np.zeros((6,6), dtype=int)
            actions[:,2] = 1
            modes = []
            for seq in range(200):
                actual, info = guard.apply(image, apply_item_policy(actions, seq, "pulse"))
                modes.append(info.get("mode"))
                if info.get("mode") == "reverse":
                    self.assertTrue(np.all(actual[:,1] == -127))
                    self.assertTrue(np.all(actual[:,3] == 1))
                    self.assertTrue(np.all(actual[:,2] == 0))
                    self.assertTrue(np.all(actual[:,4:] == 0))
            self.assertEqual(guard.attempts, 2)
            self.assertEqual(modes.count("reverse"), 20)
            self.assertEqual(modes.count("rejoin"), 16)
            self.assertNotIn(modes[-1], ("reverse", "rejoin"))

    def test_centered_stationary_road_does_not_reverse(self):
        # A stationary start-line-like image must not trigger the stall heuristic.
        image = Image.new("RGB", (320,240), (70,70,70))
        guard = RoadGuard()
        for _ in range(60):
            _, info = guard.apply(image, np.zeros((6,6), dtype=int))
        self.assertEqual(guard.attempts, 0)

    def test_tunnel_scene_uses_p2_only_and_preserves_item_action(self):
        with Image.open(Path(__file__).parent / "fixtures/tunnel.png") as image:
            actions = np.zeros((6, 6), dtype=int)
            actions[:, 0] = -100
            actions[:, 4] = 1
            original = actions.copy()
            actual, info = TunnelGuard().apply(image, actions)
            self.assertTrue(info["active"])
            self.assertTrue(np.all(actual[:, 0] > 0))
            self.assertTrue(np.all(actual[:, 4] == 1))
            np.testing.assert_array_equal(actions, original)
            changed = image.copy()
            changed.paste((255, 0, 255), (0, 0, 320, 120))
            other, _ = TunnelGuard().apply(changed, actions)
            np.testing.assert_array_equal(other, actual)

    def test_outdoor_scene_falls_back_to_model(self):
        with Image.open(Path(__file__).parent / "fixtures/outdoor.png") as image:
            actions = np.arange(36).reshape(6, 6)
            actual, info = TunnelGuard().apply(image, actions)
            self.assertFalse(info["active"])
            np.testing.assert_array_equal(actual, actions)

    def test_state_path_cannot_escape_live_directory(self):
        for name in ("../save.State", "C:/save.State", "../../" + "a"*32 + "_start.State"):
            with self.assertRaises(ValueError):
                run_trial("unused-model", "unused-directory", start_state=name)


if __name__ == "__main__":
    unittest.main()
