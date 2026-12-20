"""Reinforcement-learning environment for the P2 kart (Gymnasium API).

    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step(action)

One step = 6 emulated frames (0.1 s at 60 fps), the same block size as live.py.
The observation is built from read-only RAM telemetry (bizhawk/telemetry.lua);
the reward is built from the same quantities as mk64_ai/evaluation.py.

Two interchangeable backends produce the same telemetry dictionaries:
  * BizHawkBackend - the real game through bizhawk/rl.lua (file request/response)
  * SimBackend     - a small kinematic kart on the recorded path (mk64_ai/rl_sim.py),
                     only for checking the training pipeline quickly. It is not the game.
"""
import json
import math
import time
import uuid
from pathlib import Path

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # keep the rest of the project usable without the RL extras
    gym = None
    spaces = None

from .navigation import validate_observation, wrap_angle

HORIZON = 6
STEER_MAX = 100          # stick units sent for |steer| = 1 (navigator used up to 85)
LOOKAHEAD = (3, 6, 10, 15, 22)   # path points ahead used in the observation (~20 units apart)
OBS_SIZE = len(LOOKAHEAD) + 6
WAITING_FLAGS = 0x2000 | 0x200   # countdown / not yet started (same flags as navigation.py)
FINISHED_FLAG = 0x800

# Saved states from earlier path-following trials (runtime/live). All are on-road, P2 human-controlled.
DEFAULT_STATES = (
    "5f928426d2014ed18b3cd6a08daf7fa7_start.State",   # starting grid, countdown
    "f9f240411661445c910ff355a1be5653_start.State",   # tunnel entrance, lap 0
    "47dd4e3039914132a28ea3d0b7f9fe79_start.State",   # lap 1
    "3af84963a5014f3e8090d11b1d14794a_start.State",   # lap 2
    "02a8f0bc23d1429cbb0c2c7ba184f904_start.State",   # lap 2, later on the course
)


# --------------------------------------------------------------------------- helpers

def yaw_radians(yaw):
    return yaw * 2 * math.pi / 65536


def heading_to(position, target):
    delta = target - position
    return math.atan2(-delta[0], delta[1])   # same convention as navigation.py


def path_delta(new, old, count):
    """Signed change of the nearest path index, wrapped around the lap."""
    return (new - old + count // 2) % count - count // 2


def cross_track(points, nearest, position):
    """Signed lateral distance from the path segment at `nearest` (positive = left of travel)."""
    a = points[nearest]
    b = points[(nearest + 1) % len(points)]
    tangent = b - a
    norm = float(np.linalg.norm(tangent)) or 1.0
    rel = position - a
    return float((tangent[0] * rel[1] - tangent[1] * rel[0]) / norm)


def load_track_points(track):
    points = np.asarray(track["points"], dtype=float)[:, [0, 2]]   # x, z plane
    if points.ndim != 2 or len(points) < 100 or not np.isfinite(points).all():
        raise ValueError("Invalid track geometry")
    return points


def build_observation(t, points, previous_action):
    """Fixed-size, roughly unit-scaled state vector. Uses only RAM telemetry."""
    position = np.array([t["x"], t["z"]], dtype=float)
    nearest = int(t["nearest"])
    yaw = yaw_radians(t["yaw"])
    count = len(points)
    obs = []
    for k in LOOKAHEAD:   # heading error toward points ahead: encodes upcoming curvature
        obs.append(wrap_angle(heading_to(position, points[(nearest + k) % count]) - yaw) / math.pi)
    tangent = heading_to(points[nearest], points[(nearest + 1) % count])
    obs.append(wrap_angle(tangent - yaw) / math.pi)                    # alignment with the road
    obs.append(np.clip(cross_track(points, nearest, position) / 100.0, -3, 3))
    obs.append(np.clip(t["speed"] / 5.0, -1, 2))
    speed_xz = math.hypot(t["vx"], t["vz"])
    slip = 0.0 if speed_xz < 0.5 else wrap_angle(math.atan2(-t["vx"], t["vz"]) - yaw) / math.pi
    obs.append(slip)                                                    # sliding sideways
    obs.extend(np.clip(previous_action, -1, 1))
    return np.asarray(obs, dtype=np.float32)


def action_to_pad(action, item=0):
    """[steer, throttle] in [-1, 1] -> one N64 pad row (stick_x, stick_y, A, B, Z, R)."""
    steer, throttle = np.clip(np.asarray(action, dtype=float), -1, 1)
    stick_x = int(round(steer * STEER_MAX))
    accelerate = int(throttle > 0)
    brake = int(throttle < -0.6)
    return [stick_x, 0, accelerate, brake, int(item), 0]


class RewardConfig:
    """Weights of the reward. Each term corresponds to an evaluation.py metric."""
    def __init__(self, progress=1.0, off_path_start=50.0, off_path=0.02, steer_change=0.05,
                 stall=0.2, lap_bonus=10.0, finish_bonus=20.0, stuck_penalty=5.0, lost_penalty=10.0):
        self.progress, self.off_path_start, self.off_path = progress, off_path_start, off_path
        self.steer_change, self.stall = steer_change, stall
        self.lap_bonus, self.finish_bonus = lap_bonus, finish_bonus
        self.stuck_penalty, self.lost_penalty = stuck_penalty, lost_penalty


def step_reward(prev, now, points, steer_change, cfg):
    """Return (reward, terms). prev/now are telemetry dicts of consecutive steps."""
    count = len(points)
    progress = float(np.clip(path_delta(now["nearest"], prev["nearest"], count), -15, 15))
    distance = float(np.linalg.norm(points[now["nearest"]] - np.array([now["x"], now["z"]])))
    terms = {
        "progress": cfg.progress * progress,
        "off_path": -cfg.off_path * max(0.0, distance - cfg.off_path_start),
        "steer_change": -cfg.steer_change * abs(steer_change),
        "stall": -cfg.stall if abs(now["speed"]) < 0.5 else 0.0,
        "lap": cfg.lap_bonus if now["lap"] > prev["lap"] and now["lap"] >= 1 else 0.0,
    }
    return float(sum(terms.values())), terms, progress, distance


# --------------------------------------------------------------------------- backends

class BizHawkBackend:
    """Talks to bizhawk/rl.lua through small files in runtime/rl (atomic replace)."""

    def __init__(self, project, timeout=20.0):
        self.project = Path(project)
        self.directory = self.project / "runtime" / "rl"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.sequence = 0
        ready = self._read("rl_ready.txt")
        if not ready.startswith("RL READY"):
            raise RuntimeError("Load bizhawk/rl.lua in BizHawk's Lua Console first (and stop live.lua)")

    def _read(self, name):
        try:
            return (self.directory / name).read_text(encoding="ascii")
        except (FileNotFoundError, PermissionError, UnicodeError):
            return ""

    def _command(self, episode, text):
        from .live import atomic_write
        self.sequence += 1
        atomic_write(self.directory / "rl_cmd.txt", f"{text.split()[0]} {episode} {self.sequence} "
                     + " ".join(text.split()[1:]) + "\nEND\n")
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            lines = self._read("rl_obs.txt").splitlines()
            if len(lines) == 3 and lines[2] == "END":
                head = lines[0].split()
                if len(head) == 4 and head[0] == episode and head[1] == str(self.sequence):
                    if head[2] != "OK":
                        raise RuntimeError(f"rl.lua reported {head[2]}: {lines[1][:200]}")
                    return json.loads(lines[1]), int(head[3])
            time.sleep(0.002)
        raise TimeoutError("No answer from rl.lua (is BizHawk running and the Lua Console open?)")

    def reset(self, episode, state_name, rng=None):
        telemetry, frame = self._command(episode, f"RESET {state_name}")
        track = json.loads(self._read("rl_track.json"))
        return track, telemetry

    def step(self, episode, pad):
        telemetry, _ = self._command(episode, "STEP " + " ".join(str(int(v)) for v in pad))
        return telemetry

    def snapshot(self, name):
        episode = uuid.uuid4().hex
        self._command(episode, f"SNAP {name}")

    def close(self):
        pass


# --------------------------------------------------------------------------- environment

class MarioKartEnv(gym.Env if gym else object):
    """Gymnasium environment: P2 drives Luigi Raceway (USA ROM, 2-player VS)."""
    metadata = {"render_modes": []}

    def __init__(self, backend, states=DEFAULT_STATES, max_steps=600, stuck_steps=50,
                 lost_distance=400.0, reward=None, item_pulse=False, seed=None):
        if gym is None:
            raise ImportError("pip install -r requirements-rl.txt")
        self.backend = backend
        self.states = list(states)
        self.max_steps, self.stuck_steps, self.lost_distance = max_steps, stuck_steps, lost_distance
        self.cfg = reward or RewardConfig()
        self.item_pulse = item_pulse
        self.observation_space = spaces.Box(-3.0, 3.0, shape=(OBS_SIZE,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)   # steer, throttle
        self.points = None
        self._initial_seed = seed

    # --- internals
    def _validate(self, t):
        validate_observation(t, self.episode, t.get("sequence"), t.get("frame"), len(self.points))
        return t

    def _pad(self, action):
        item = 0
        if self.item_pulse and self.steps % 20 == 0:   # same idea as live.py "pulse": 2 frames / 120
            item = 1
        return action_to_pad(action, item)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.episode = uuid.uuid4().hex
        state = (options or {}).get("state") or self.states[self.np_random.integers(len(self.states))]
        track, t = self.backend.reset(self.episode, state, rng=self.np_random)
        if self.points is None or len(self.points) != len(track["points"]):
            self.points = load_track_points(track)
        self._validate(t)
        # The countdown is not the agent's decision: wait with a neutral pad.
        for _ in range(200):
            if not t["type"] & WAITING_FLAGS:
                break
            t = self._validate(self.backend.step(self.episode, [0, 0, 0, 0, 0, 0]))
        self.telemetry = t
        self.previous_action = np.zeros(2, dtype=np.float32)
        self.steps = 0
        self.no_progress = 0
        self.best_index = t["nearest"]
        self.start_state = state
        info = {"state": state, "lap": t["lap"], "nearest": t["nearest"]}
        return build_observation(t, self.points, self.previous_action), info

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1, 1)
        pad = self._pad(action)
        prev = self.telemetry
        raw = self.backend.step(self.episode, pad)
        try:
            now = self._validate(raw)
        except ValueError as exc:
            # e.g. the game handed P2 to the CPU or a value left the checked range: end this
            # episode (with the 'lost' penalty) instead of stopping a long training run.
            self.steps += 1
            info = {"progress": 0, "path_distance": 0.0, "lap": prev["lap"], "nearest": prev["nearest"],
                    "speed": 0.0, "pad": pad, "terms": {}, "end_reason": "invalid_observation",
                    "error": str(exc)}
            return (build_observation(prev, self.points, action), -self.cfg.lost_penalty,
                    True, False, info)
        self.telemetry = now
        self.steps += 1
        reward, terms, progress, distance = step_reward(prev, now, self.points,
                                                        action[0] - self.previous_action[0], self.cfg)
        self.no_progress = 0 if progress > 0 else self.no_progress + 1
        terminated, reason = False, None
        if now["lap"] >= 3 or now["type"] & FINISHED_FLAG:
            terminated, reason = True, "finished"
            reward += self.cfg.finish_bonus
        elif distance > self.lost_distance:
            terminated, reason = True, "lost"
            reward -= self.cfg.lost_penalty
        elif self.no_progress >= self.stuck_steps:
            terminated, reason = True, "stuck"
            reward -= self.cfg.stuck_penalty
        truncated = not terminated and self.steps >= self.max_steps
        self.previous_action = action
        info = {"progress": progress, "path_distance": distance, "lap": now["lap"],
                "nearest": now["nearest"], "speed": now["speed"], "pad": pad, "terms": terms}
        if reason:
            info["end_reason"] = reason
        elif truncated:
            info["end_reason"] = "time_limit"
        return build_observation(now, self.points, action), reward, terminated, truncated, info

    def close(self):
        self.backend.close()


# --------------------------------------------------------------------------- teacher

def teacher_action(t, points):
    """The hand-written path follower (navigation.py, normal driving branch) as a normalized action.

    Used only to give the network a sensible starting point (behaviour cloning) before PPO.
    The recovery branches (spin-turn, reverse) are left out on purpose: PPO must learn those.
    """
    position = np.array([t["x"], t["z"]], dtype=float)
    nearest = int(t["nearest"])
    lookahead = int(np.clip(5 + t["speed"] * 2, 5, 18))
    target = points[(nearest + lookahead) % len(points)]
    desired = heading_to(position, target)
    error = wrap_angle(desired - yaw_radians(t["yaw"]))
    ahead = points[(nearest + lookahead + 10) % len(points)]
    turn = abs(wrap_angle(heading_to(target, ahead) - desired))
    target_speed = float(np.clip(5.0 - 2.5 * turn - 1.0 * abs(error), 2.5, 5.0))
    steer = float(np.clip(error * 160, -85, 85)) / STEER_MAX
    throttle = 1.0 if t["speed"] < target_speed else -0.3
    return np.array([steer, throttle], dtype=np.float32)


# --------------------------------------------------------------------------- deployment in live.py

class RLDriver:
    """Use a trained PPO policy inside live.run_trial (steering_policy="rl").

    Same interface as navigation.Navigator.apply, so the race runner, panel and
    evaluation keep working unchanged.
    """

    def __init__(self, model_path, track, run):
        from stable_baselines3 import PPO
        self.model = PPO.load(str(model_path), device="cpu")
        self.points = load_track_points(track)
        self.run = run
        self.previous_action = np.zeros(2, dtype=np.float32)

    def apply(self, data, sequence, frame, actions):
        t = validate_observation(data, self.run, sequence, frame, len(self.points))
        output = np.zeros_like(actions)
        info = {"active": True, "mode": "rl", "lap": t["lap"], "nearest": t["nearest"], "speed": t["speed"],
                "path_distance": float(np.linalg.norm(self.points[t["nearest"]] - np.array([t["x"], t["z"]])))}
        if t["type"] & FINISHED_FLAG or t["lap"] >= 3:
            info.update(mode="finished", stop_reason="FINISHED")
            return output, info
        if t["type"] & WAITING_FLAGS:
            info["mode"] = "waiting_start"
            return output, info
        obs = build_observation(t, self.points, self.previous_action)
        action, _ = self.model.predict(obs, deterministic=True)
        action = np.clip(np.asarray(action, dtype=np.float32), -1, 1)
        self.previous_action = action
        pad = action_to_pad(action)
        output[:] = pad
        output[:, 4] = actions[:, 4]   # keep the existing item policy (pulse) unchanged
        info["steer"] = int(pad[0])
        return output, info


# --------------------------------------------------------------------------- CLI

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="RL environment utilities")
    sub = parser.add_subparsers(dest="command", required=True)
    snap = sub.add_parser("snapshot", help="Save the current game state as an RL start state")
    snap.add_argument("name", help="letters, digits, _ or - (saved as runtime/rl/states/<name>.State)")
    probe = sub.add_parser("probe", help="Reset once and drive with the teacher for a few steps")
    probe.add_argument("--state", default=DEFAULT_STATES[0])
    probe.add_argument("--steps", type=int, default=30)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    backend = BizHawkBackend(root)
    if args.command == "snapshot":
        backend.snapshot(args.name)
        print("saved runtime/rl/states/%s.State" % args.name)
    else:
        env = MarioKartEnv(backend, states=[args.state])
        obs, info = env.reset()
        print("reset", info, np.round(obs, 3))
        total = 0.0
        for i in range(args.steps):
            obs, r, term, trunc, info = env.step(teacher_action(env.telemetry, env.points))
            total += r
            if term or trunc:
                break
        print("teacher steps", i + 1, "return", round(total, 2), info.get("end_reason"), "lap", info["lap"])
