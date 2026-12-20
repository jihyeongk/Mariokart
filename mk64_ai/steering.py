"""Experimental Luigi Raceway visual guards; hand-written, not learned driving."""
import numpy as np

from .dataset import player_view


def tunnel_target(image):
    view = np.asarray(player_view(image, 2), dtype=np.float64)
    r, g, b = view.transpose(2, 0, 1)
    gold = (r > 25) & (r > g * 1.12) & (g > b * 1.8)
    fraction = float(gold[5:60, 10:310].mean())
    if fraction < .75:
        return None, {"active": False, "gold_fraction": fraction}
    # The tunnel road has nearly constant R:G shading, unlike the brickwork.
    road = (abs(r - 1.23*g) < 3) & (b < .27*r) & (r > 22) & (r < 150)
    centers = []
    for y in (64, 68, 72):
        score = np.convolve(road[y-1:y+2].mean(axis=0), np.ones(9)/9, mode="same")
        good = score > .6
        good[:12] = False
        good[308:] = False
        edges = np.flatnonzero(np.diff(np.r_[False, good, False].astype(int)))
        spans = [(end-start, (start+end-1)/2) for start, end in zip(edges[::2], edges[1::2])]
        if spans:
            width, center = max(spans)
            if width >= 30:
                centers.append(center)
    if len(centers) < 2:
        return None, {"active": False, "gold_fraction": fraction, "reason": "road_not_found"}
    target = float(np.median(centers))
    return target, {"active": True, "gold_fraction": fraction, "target_x": target}


class TunnelGuard:
    def __init__(self):
        self.steer = None

    def apply(self, image, actions):
        target, info = tunnel_target(image)
        output = np.array(actions, copy=True)
        if target is None:
            self.steer = None
            return output, info
        desired = float(np.clip((target-160)*.8, -55, 55))
        self.steer = desired if self.steer is None else .5*self.steer + .5*desired
        output[:, 0] = round(self.steer)
        output[:, 1] = 0
        output[:, 2] = 1
        output[:, 3] = 0
        output[:, 5] = 0
        info["steer"] = round(self.steer)
        return output, info


def road_target(image):
    """Find the widest grey asphalt span above the kart; reject weak detections."""
    view = np.asarray(player_view(image, 2), dtype=float)
    grey = (view.max(axis=2)-view.min(axis=2) < 15) & (view.mean(axis=2) > 35) & (view.mean(axis=2) < 190)
    centers = []
    for y in (50, 58, 65):
        score = np.convolve(grey[y-1:y+2].mean(axis=0), np.ones(11)/11, mode="same")
        good = score > .65
        good[:10] = good[310:] = False
        edges = np.flatnonzero(np.diff(np.r_[False, good, False].astype(int)))
        merged = []
        for start, end in zip(edges[::2], edges[1::2]):
            if merged and start-merged[-1][1] <= 18:
                merged[-1][1] = end
            else:
                merged.append([start, end])
        spans = [(end-start, (start+end-1)/2) for start, end in merged]
        if spans:
            width, center = max(spans)
            if width >= 35:
                centers.append(center)
    if len(centers) < 2:
        return None
    return float(np.median(centers))


class RoadGuard:
    """Visual lane following with bounded suspected-stall / lost-road recovery.

    Motion is a screen heuristic, not measured speed or a collision sensor.
    Each instance belongs to one trial; two recovery attempts at most.
    """
    def __init__(self):
        self.tunnel = TunnelGuard()
        self.steer = 0.0
        self.previous = None
        self.still = 0
        self.cooldown = 0
        self.recovery = 0
        self.attempts = 0
        self.direction = 1
        self.last_target = 160.0
        self.lost = 0
        self.integral = 0.0

    def apply(self, image, actions):
        output, info = self.tunnel.apply(image, actions)
        target = info.get("target_x")
        if not info["active"] and info["gold_fraction"] < .75:
            target = road_target(image)
            if target is not None:
                change = float(np.clip(target-self.last_target, -20, 20))
                self.integral = float(np.clip(self.integral + (target-160)*.02, -20, 20))
                desired = float(np.clip((target-160)*.45 + change*1.2 + self.integral, -70, 70))
                self.steer = .5*self.steer + .5*desired
                output[:, 0] = round(self.steer)
                output[:, 1] = 0
                output[:, 2] = 1
                output[:, 3] = output[:, 5] = 0
                if abs(self.steer) > 40:
                    output[::2, 2] = 0
                info.update(active=True, mode="road", target_x=target, steer=round(self.steer))
            else:
                self.integral = 0.0
        elif info["active"]:
            info["mode"] = "tunnel"
            self.steer = info["steer"]
            self.integral = 0.0
        if target is not None:
            self.last_target = target
        # HUD and kart are outside this crop. Compare smoothed scene motion.
        # A lost road can also trigger recovery while the scenery still moves.
        sample = np.asarray(player_view(image, 2).crop((70, 35, 300, 72)).resize((46, 8)), dtype=float)
        motion = None if self.previous is None else float(np.abs(sample-self.previous).mean())
        self.previous = sample
        off_center = target is None or abs(target-160) > 45
        accelerating = bool(np.any(output[:, 2]))
        self.cooldown = max(0, self.cooldown-1)
        if not self.recovery and not self.cooldown:
            self.still = self.still+1 if motion is not None and motion < 2 and off_center and accelerating else 0
            self.lost = self.lost+1 if target is None and accelerating else 0
            if (self.still >= 20 or self.lost >= 20) and self.attempts < 2:
                self.attempts += 1
                self.direction = -1 if self.last_target < 160 else 1
                self.recovery = 18
                self.still = 0
                self.lost = 0
                self.integral = 0.0
        info.update(motion=motion, still_blocks=self.still, lost_blocks=self.lost, recovery_attempts=self.attempts)
        if self.recovery:
            output[:] = 0
            if self.recovery > 8:
                output[:, 0] = -self.direction*70
                output[:, 1] = -127
                output[:, 3] = 1
                info["mode"] = "reverse"
            else:
                output[:, 0] = self.direction*85
                output[:, 2] = 1
                info["mode"] = "rejoin"
            info["active"] = True
            self.recovery -= 1
            if not self.recovery:
                self.cooldown = 30
        return output, info
