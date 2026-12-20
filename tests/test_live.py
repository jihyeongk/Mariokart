import unittest
import tempfile
import contextlib
import io
import json
import threading
from pathlib import Path

import numpy as np

from mk64_ai.live import apply_item_policy, atomic_write, parse_status, response_text, run_trial
from mk64_ai.dataset import ACTION_NAMES


class LiveProtocolTests(unittest.TestCase):
    def test_cancel_before_first_observation_releases_lock_and_sends_stop(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root/'model.npz'
            np.savez(model, reference=np.zeros((1,7200)), weights=np.zeros((1,36)),
                     bias=np.zeros(36),gamma=np.array(10),horizon=np.array(6),
                     action_names=np.array(ACTION_NAMES))
            (root/'ready.txt').write_text('READY stale\n')
            stop = threading.Event()
            stop.set()
            with contextlib.redirect_stdout(io.StringIO()):
                result = run_trial(model,root,10,stop_event=stop)
            self.assertEqual(result['state'],'USER_STOPPED')
            self.assertEqual(result['acknowledged_frames'],0)
            self.assertTrue((root/'stop.txt').exists())
            self.assertFalse((root/'runner.lock').exists())

    def test_item_pulse_releases_and_preserves_driving(self):
        model_actions=np.zeros((6,6),dtype=int)
        model_actions[:,0]=24
        model_actions[:,1]=-30
        model_actions[:,2]=1
        output=apply_item_policy(model_actions,0,'pulse')
        self.assertEqual(output[:,4].tolist(),[1,1,0,0,0,0])
        self.assertTrue(np.all(output[:,0]==24))
        self.assertTrue(np.all(output[:,2]==1))
        self.assertEqual(output[:,1].tolist(),[0,0,-30,-30,-30,-30])
        self.assertTrue(np.all(model_actions[:,4]==0))
        self.assertTrue(np.all(apply_item_policy(model_actions,1,'pulse')[:,4]==0))
        self.assertEqual(apply_item_policy(model_actions,20,'pulse')[:,4].tolist(),[1,1,0,0,0,0])
        np.testing.assert_array_equal(apply_item_policy(model_actions,0,'model'),model_actions)

    def test_item_pulses_cross_block_boundaries(self):
        model_actions=np.zeros((6,6),dtype=int)
        result=np.concatenate([apply_item_policy(model_actions,i,'pulse',7) for i in range(4)])
        self.assertEqual(result[:,4].tolist(),[int(i%7<2) for i in range(24)])

    def test_truncated_status_is_not_an_observation(self):
        self.assertIsNone(parse_status('abc 3 OBS 999\n'))
        self.assertIsNone(parse_status('abc x OBS 999\nEND\n'))
        self.assertEqual(parse_status('abc 3 OBS 999\nEND\n'),('abc',3,'OBS',999))

    def test_item_press_and_release_survive_action_serialization(self):
        actions = np.zeros((6,6),dtype=int)
        actions[:,2] = 1
        actions[1,4] = 1
        lines = response_text('abc',7,actions).splitlines()
        self.assertEqual(lines[0], 'abc 7')
        self.assertEqual(lines[2], '0 0 1 0 1 0')
        self.assertEqual(lines[3], '0 0 1 0 0 0')
        self.assertEqual(lines[-1], 'END')

    def test_invalid_model_output_is_rejected(self):
        for value in (np.nan, 128, .5):
            actions = np.zeros((6,6))
            actions[0,0] = value
            with self.assertRaises(ValueError):
                response_text('abc',0,actions)

    def test_atomic_write_replaces_existing_command(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'command.txt'
            atomic_write(path,'old\n')
            atomic_write(path,'new\n')
            self.assertEqual(path.read_text(),'new\n')
            self.assertEqual(len(list(Path(temporary).iterdir())),1)

    def test_lost_emulator_times_out_and_releases_runner_lock(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root/'model.npz'
            np.savez(model, reference=np.zeros((1,7200)),weights=np.zeros((1,36)),
                     bias=np.zeros(36),gamma=np.array(10),horizon=np.array(6),
                     action_names=np.array(ACTION_NAMES))
            (root/'ready.txt').write_text('READY old-instance\n')
            # A valid but unrelated stale response must not count as progress.
            (root/'status.txt').write_text('old-run 0 DONE 123\nEND\n')
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(TimeoutError):
                    run_trial(model,root,0,timeout=.05)
            self.assertTrue((root/'stop.txt').exists())
            self.assertFalse((root/'runner.lock').exists())
            summary=json.loads(next((root/'trials').glob('*/summary.json')).read_text())
            self.assertEqual(summary['acknowledged_frames'],0)
            self.assertEqual(summary['state'],'ERROR')


if __name__ == '__main__':
    unittest.main()
