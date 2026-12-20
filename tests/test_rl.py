"""RL environment checks. Skipped when the RL extras (requirements-rl.txt) are not installed."""
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import gymnasium  # noqa: F401
    HAVE_GYM = True
except ImportError:
    HAVE_GYM = False

from mk64_ai.rl_env import (OBS_SIZE, RewardConfig, action_to_pad, build_observation, cross_track,
                            path_delta, step_reward)
from mk64_ai.rl_sim import SimBackend, oval_track


def telemetry(x=0.0, z=0.0, yaw=0, speed=4.0, nearest=0, lap=0):
    return {"x": x, "z": z, "yaw": yaw, "speed": speed, "vx": 0.0, "vz": speed, "nearest": nearest, "lap": lap}


class RewardAndObservationTests(unittest.TestCase):
    def setUp(self):
        z = np.arange(200) * 20.0          # straight road along +z, then wraps (geometry only)
        self.points = np.stack([np.zeros(200), z], axis=1)

    def test_path_delta_wraps_around_lap(self):
        self.assertEqual(path_delta(2, 629, 631), 4)
        self.assertEqual(path_delta(629, 2, 631), -4)

    def test_forward_progress_is_rewarded_and_backward_punished(self):
        cfg = RewardConfig()
        forward, *_ = step_reward(telemetry(z=0, nearest=0), telemetry(z=40, nearest=2), self.points, 0, cfg)
        backward, *_ = step_reward(telemetry(z=40, nearest=2), telemetry(z=0, nearest=0), self.points, 0, cfg)
        self.assertGreater(forward, 0)
        self.assertLess(backward, 0)

    def test_leaving_the_path_costs_reward(self):
        cfg = RewardConfig()
        on, *_ = step_reward(telemetry(nearest=0), telemetry(z=20, nearest=1), self.points, 0, cfg)
        off, terms, _, distance = step_reward(telemetry(nearest=0), telemetry(x=150, z=20, nearest=1),
                                              self.points, 0, cfg)
        self.assertGreater(distance, 100)
        self.assertLess(terms["off_path"], 0)
        self.assertLess(off, on)

    def test_lap_bonus_only_for_real_laps(self):
        cfg = RewardConfig()
        _, start_line, *_ = step_reward(telemetry(lap=-1), telemetry(lap=0), self.points, 0, cfg)
        _, new_lap, *_ = step_reward(telemetry(lap=1), telemetry(lap=2), self.points, 0, cfg)
        self.assertEqual(start_line["lap"], 0)
        self.assertEqual(new_lap["lap"], cfg.lap_bonus)

    def test_observation_is_finite_and_sees_curve_direction(self):
        obs = build_observation(telemetry(), self.points, np.zeros(2))
        self.assertEqual(obs.shape, (OBS_SIZE,))
        self.assertTrue(np.isfinite(obs).all())
        self.assertAlmostEqual(float(obs[0]), 0.0, places=5)     # straight ahead
        turned = build_observation(telemetry(yaw=16384), self.points, np.zeros(2))   # facing 90 degrees off
        self.assertAlmostEqual(abs(float(turned[5])), 0.5, places=3)

    def test_cross_track_sign(self):
        left = cross_track(self.points, 0, np.array([-10.0, 5.0]))
        right = cross_track(self.points, 0, np.array([10.0, 5.0]))
        self.assertGreater(left * -right, 0)

    def test_action_mapping_stays_in_pad_range(self):
        for action in ([-5, 5], [1, -1], [0, 0], [-1, 0.1]):
            pad = action_to_pad(action)
            self.assertLessEqual(abs(pad[0]), 127)
            self.assertTrue(all(v in (0, 1) for v in pad[2:]))
        self.assertEqual(action_to_pad([0, 1])[2:4], [1, 0])   # accelerate
        self.assertEqual(action_to_pad([0, -1])[2:4], [0, 1])  # brake


@unittest.skipUnless(HAVE_GYM, "pip install -r requirements-rl.txt")
class SimEnvironmentTests(unittest.TestCase):
    def make(self):
        from mk64_ai.rl_env import MarioKartEnv
        return MarioKartEnv(SimBackend(track=oval_track(), seed=0), states=["sim"], max_steps=200)

    def test_gymnasium_api(self):
        from gymnasium.utils.env_checker import check_env
        check_env(self.make(), skip_render_check=True)

    def test_teacher_drives_forward_on_the_road(self):
        from mk64_ai.rl_env import teacher_action
        env = self.make()
        env.reset(seed=1)
        progress = 0
        for _ in range(200):
            _, _, term, trunc, info = env.step(teacher_action(env.telemetry, env.points))
            progress += info["progress"]
            self.assertLess(info["path_distance"], 100)
            if term or trunc:
                break
        self.assertGreater(progress, 150)

    def test_track_points_are_loaded_from_recorded_trials(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root, "runtime/live/trials/abc")
            folder.mkdir(parents=True)
            track = {"points": [[math.sin(t) * 1000, 0, math.cos(t) * 1000]
                                for t in np.linspace(0, 6.28, 300, endpoint=False)]}
            (folder / "track.json").write_text(json.dumps(track))
            self.assertEqual(SimBackend(root).count, 300)


if __name__ == "__main__":
    unittest.main()
