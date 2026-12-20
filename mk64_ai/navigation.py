"""Read-only RAM-assisted Luigi Raceway navigation. No trained model or RAM writes."""
import math

import numpy as np

ROM_SHA1 = "579c48e211ae952530ffc8738709f078d5dd215e"


def wrap_angle(angle):
    return (angle + math.pi) % (2*math.pi) - math.pi


def validate_observation(data, run, sequence, frame, count):
    if not isinstance(data, dict) or data.get("unavailable"):
        raise ValueError("Telemetry unavailable: reload live.lua with the USA ROM, Luigi Raceway, 2-player VS")
    expected = {"schema":1, "run_id":run, "sequence":sequence, "frame":frame,
                "course":8, "player":2, "rom_sha1":ROM_SHA1, "path_count":count}
    if any(data.get(k) != v for k, v in expected.items()):
        raise ValueError("Telemetry identity/frame/course mismatch")
    for key in ("x", "y", "z", "vx", "vz", "speed", "yaw", "lap", "nearest", "type", "effects"):
        if not isinstance(data.get(key), (int, float)) or not math.isfinite(data[key]):
            raise ValueError("Invalid telemetry number: " + key)
    for key in ("yaw", "lap", "nearest", "type", "effects"):
        if not isinstance(data[key], int):
            raise ValueError("Non-integral telemetry field: " + key)
    if (not 0 <= data["nearest"] < count or not 0 <= data["yaw"] < 65536
            or not -1 <= data["lap"] <= 3 or abs(data["speed"]) > 100
            or max(abs(data[k]) for k in ("x", "y", "z")) > 30000):
        raise ValueError("Telemetry outside supported range")
    finished = data["lap"] == 3 and bool(data["type"] & 0x800)
    if data["type"] & 0xC000 != 0xC000 or (data["type"] & 0x1000 and not finished):
        raise ValueError("P2 must be an active human controller, not the game's CPU")
    return data


class Navigator:
    def __init__(self, track, run):
        if (track.get("schema") != 1 or track.get("run_id") != run or track.get("course") != 8
                or track.get("rom_sha1") != ROM_SHA1):
            raise ValueError("Invalid or stale track metadata")
        self.points = np.asarray(track.get("points"), dtype=float)
        if (self.points.ndim != 2 or self.points.shape[1] != 3 or not 100 < len(self.points) < 2000
                or not np.isfinite(self.points).all() or np.max(np.abs(self.points)) > 30000):
            raise ValueError("Invalid track geometry")
        spacing = np.linalg.norm(np.roll(self.points, -1, axis=0)-self.points, axis=1)
        if not 5 < np.median(spacing) < 80 or np.max(spacing) > 500:
            raise ValueError("Discontinuous track geometry")
        self.run = run
        self.stalled = 0
        self.reverse = 0
        self.attempts = 0
        self.aligning = False
        self.align_blocks = 0
        self.last_steer = 0
        self.progress_blocks = 0
        self.previous_nearest = None

    def apply(self, data, sequence, frame, actions):
        t = validate_observation(data, self.run, sequence, frame, len(self.points))
        output = np.zeros_like(actions)
        position = np.array([t["x"], t["z"]])
        nearest = t["nearest"]
        progress = 0 if self.previous_nearest is None else (
            (nearest-self.previous_nearest+len(self.points)//2) % len(self.points)-len(self.points)//2)
        self.previous_nearest = nearest
        self.progress_blocks = self.progress_blocks+1 if progress > 0 and t["speed"] > 1 else 0
        if self.progress_blocks >= 30:
            self.attempts = 0  # Limit repeated failures at one obstacle, not the entire race.
        distance = float(np.linalg.norm(self.points[nearest, [0,2]] - position))
        if distance > 1500:
            raise ValueError("Player position does not match the observed track")
        lookahead = int(np.clip(5 + t["speed"]*2, 5, 18))
        target = self.points[(nearest+lookahead) % len(self.points), [0,2]]
        delta = target-position
        desired = math.atan2(-delta[0], delta[1])
        yaw = t["yaw"]*2*math.pi/65536
        error = wrap_angle(desired-yaw)
        # Inspect upcoming road curvature before entering the bend.
        ahead = self.points[(nearest + lookahead + 10) % len(self.points), [0,2]]
        tangent = ahead - target
        turn = abs(wrap_angle(math.atan2(-tangent[0], tangent[1]) - desired))
        target_speed = float(np.clip(5.0 - 2.5*turn - 1.0*abs(error), 2.5, 5.0))
        info = {"active":True, "mode":"path", "heading_error_deg":math.degrees(error),
                "path_distance":distance, "nearest":nearest, "lap":t["lap"],
                "speed":t["speed"], "target_speed":target_speed,
                "recovery_attempts":self.attempts}
        if t["type"] & 0x800 or t["lap"] >= 3:
            info.update(mode="finished", stop_reason="FINISHED")
            return output, info
        if t["type"] & (0x2000 | 0x200):
            info["mode"] = "waiting_start"
            return output, info
        if abs(error) > 1.0:
            self.aligning = True
        if self.aligning and abs(error) < .3:
            self.aligning = False
            self.align_blocks = 0
            self.stalled = 0
        if self.reverse:
            output[:,1] = -127
            output[:,3] = 1
            self.reverse -= 1
            self.aligning = True
            info["mode"] = "back_out"
        elif self.aligning:
            self.align_blocks += 1
            output[:,3] = 1
            if t["speed"] < .8:
                output[:,2] = 1  # A+B spin-turn at low speed
                output[:,0] = 100 if error > 0 else -100
                info["mode"] = "align"
            else:
                info["mode"] = "brake_to_align"
            if self.align_blocks > 100:
                output[:] = 0
                info.update(mode="recovery_failed", stop_reason="RECOVERY_FAILED")
        else:
            wanted = float(np.clip(error*160, -85, 85))
            output[:,0] = round(float(np.clip(wanted, self.last_steer-18, self.last_steer+18)))
            output[:,2] = int(t["speed"] < target_speed)
            # Keep boosts/items out of the actual turnaround and far-off-road recovery.
            if abs(error) < .3 and distance < 80:
                output[:,4] = actions[:,4]
            self.stalled = self.stalled+1 if t["speed"] < .25 else 0
            if self.stalled >= 20:
                if self.attempts >= 2:
                    output[:] = 0
                    info.update(mode="recovery_failed", stop_reason="RECOVERY_FAILED")
                else:
                    self.attempts += 1
                    self.reverse = 6
                    self.stalled = 0
        info["steer"] = int(output[0,0])
        self.last_steer = int(output[0,0])
        return output, info
