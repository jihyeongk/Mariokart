"""A tiny kinematic kart on the recorded Luigi Raceway path, for testing the RL pipeline.

This is NOT Mario Kart 64. There are no walls, items, drifting physics or opponents.
It exists so the environment, reward, PPO training and saving can be checked in minutes
without BizHawk. Numbers were roughly matched to a real path-following run
(124a271a...: distance per frame = speed, cruising speed ~4.3, top ~5.6,
path points ~20 units apart, yaw change ~0.12 rad per 6 frames at full stick).
A policy trained here still has to be trained/fine-tuned in the real game.
"""
import json
import math
from pathlib import Path

import numpy as np

from .navigation import ROM_SHA1

ROAD_HALF_WIDTH = 70.0
TOP_SPEED, GRASS_SPEED = 5.2, 2.0
TURN_PER_FRAME = 0.125 / 6       # rad per frame at full stick (127)


def find_recorded_track(project):
    """Newest track.json written by an earlier live trial, if any."""
    trials = sorted(Path(project, "runtime", "live", "trials").glob("*/track.json"),
                    key=lambda p: p.stat().st_mtime, reverse=True)
    for path in trials:
        try:
            track = json.loads(path.read_text(encoding="utf-8"))
            if len(track.get("points", [])) > 100:
                return track
        except (OSError, ValueError):
            continue
    return None


def oval_track(count=631):
    """Fallback geometry when no recorded path exists: a stretched oval with tight ends."""
    t = np.linspace(0, 2 * math.pi, count, endpoint=False)
    x, z = 1500 * np.sin(t), 3000 * np.cos(t) + 300 * np.sin(2 * t)
    return {"points": [[float(a), 0.0, float(b)] for a, b in zip(x, z)]}


class SimBackend:
    def __init__(self, project=".", track=None, seed=0, random_start=True):
        track = track or find_recorded_track(project) or oval_track()
        self.points3 = np.asarray(track["points"], dtype=float)
        self.points = self.points3[:, [0, 2]]
        self.count = len(self.points)
        self.rng = np.random.default_rng(seed)
        self.random_start = random_start

    # same telemetry dictionary as bizhawk/telemetry.lua
    def _telemetry(self):
        speed = self.speed
        heading = np.array([-math.sin(self.yaw), math.cos(self.yaw)])
        flags = 0xC000 | (0x800 if self.lap >= 3 else 0)
        return {"schema": 1, "run_id": self.episode, "sequence": self.sequence, "frame": self.frame,
                "course": 8, "player": 2, "rom_sha1": ROM_SHA1, "type": flags,
                "x": float(self.pos[0]), "y": 0.0, "z": float(self.pos[1]),
                "yaw": int(round(self.yaw % (2 * math.pi) / (2 * math.pi) * 65536)) % 65536,
                "vx": float(heading[0] * speed), "vz": float(heading[1] * speed), "speed": float(speed),
                "lap": int(self.lap), "nearest": int(self.nearest), "path_count": self.count, "effects": 0}

    def _update_nearest(self):
        window = (self.nearest + np.arange(-25, 26)) % self.count
        d = np.linalg.norm(self.points[window] - self.pos, axis=1)
        new = int(window[np.argmin(d)])
        if self.nearest > self.count - 30 and new < 30:
            self.lap += 1            # crossed the start/finish line forward
        elif self.nearest < 30 and new > self.count - 30:
            self.lap -= 1            # crossed it backwards
        self.nearest = new
        return float(d.min())

    def reset(self, episode, state_name=None, rng=None):
        if rng is not None:
            self.rng = rng           # follow the environment's seed (reproducible episodes)
        self.episode, self.sequence, self.frame = episode, 0, 1000
        start = int(self.rng.integers(self.count)) if self.random_start else 0
        a, b = self.points[start], self.points[(start + 1) % self.count]
        tangent = math.atan2(-(b - a)[0], (b - a)[1])
        normal = np.array([-(b - a)[1], (b - a)[0]]) / (np.linalg.norm(b - a) or 1)
        self.pos = a + normal * self.rng.uniform(-30, 30)
        self.yaw = tangent + self.rng.uniform(-0.3, 0.3)
        self.speed = float(self.rng.uniform(0, 4.5))
        self.nearest, self.lap = start, 0
        self._update_nearest()
        return {"points": self.points3.tolist()}, self._telemetry()

    def step(self, episode, pad):
        stick_x, _, accelerate, brake, _, _ = pad
        steer = stick_x / 127.0
        for _ in range(6):
            distance = float(np.linalg.norm(self.points[self.nearest] - self.pos))
            limit = TOP_SPEED if distance <= ROAD_HALF_WIDTH else GRASS_SPEED
            if brake:
                self.speed = max(0.0, self.speed - 0.15)
            elif accelerate:
                self.speed += 0.06 * (limit - self.speed)
            else:
                self.speed -= 0.02 * self.speed
            if self.speed > limit:
                self.speed -= 0.1 * (self.speed - limit)
            self.speed -= 0.004 * abs(steer) * self.speed          # scrubbing speed in turns
            turn = TURN_PER_FRAME * steer * min(1.0, self.speed / 2.0)
            self.yaw += turn + self.rng.normal(0, 0.002)           # sign matches the recorded run
            self.pos = self.pos + np.array([-math.sin(self.yaw), math.cos(self.yaw)]) * self.speed
            self._update_nearest()
        self.sequence += 1
        self.frame += 6
        return self._telemetry()

    def close(self):
        pass
