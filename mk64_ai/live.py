"""Bounded, frame-acknowledged BizHawk trials. Load bizhawk/live.lua first."""
import argparse
import json
import os
import re
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from .dataset import ACTION_NAMES, HORIZON, pixels, player_view
from .model import features
from .steering import RoadGuard, TunnelGuard
from .navigation import Navigator


def atomic_write(path, text):
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(text, encoding="ascii")
        for attempt in range(50):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                if attempt == 49:
                    raise
                time.sleep(.02)
    finally:
        temporary.unlink(missing_ok=True)


def parse_status(text):
    lines = text.splitlines()
    if len(lines) != 2 or lines[1] != "END":
        return None
    fields = lines[0].split()
    if len(fields) != 4:
        return None
    run, sequence, state, frame = fields
    if state not in {"OBS", "DONE", "STOPPED", "STATE_LOADED", "TIMEOUT", "ERROR", "FRAME_MISMATCH"}:
        return None
    try:
        return run, int(sequence), state, int(frame)
    except ValueError:
        return None


def read_text(path):
    try:
        return Path(path).read_text(encoding="ascii")
    except (FileNotFoundError, PermissionError, UnicodeError):
        return ""


class Policy:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as model:
            if model["action_names"].tolist() != list(ACTION_NAMES) or int(model["horizon"]) != HORIZON:
                raise ValueError("Unsupported model action schema")
            self.reference = model["reference"].astype(np.float64)
            self.weights, self.bias = model["weights"].copy(), model["bias"].copy()
            self.gamma = float(model["gamma"])
        self.reference_norm = np.sum(self.reference**2, axis=1)

    def predict(self, image, player=2):
        if image.size != (320, 240):
            raise ValueError(f"Expected 320x240 game image, got {image.size}")
        x = features(pixels(player_view(image, player))[None])
        distance = (np.sum(x*x) + self.reference_norm - 2*x@self.reference.T) / x.shape[1]
        values = (np.exp(-self.gamma*np.maximum(distance, 0))@self.weights + self.bias).reshape(HORIZON,6)
        if not np.isfinite(values).all():
            raise ValueError("Model returned non-finite actions")
        action = np.empty((HORIZON,6), dtype=np.int32)
        action[:,:2] = np.rint(np.clip(values[:,:2], -1, 1)*127).astype(np.int32)
        action[:,2:] = (values[:,2:] >= .5).astype(np.int32)
        return action


def response_text(run, sequence, actions):
    values = np.asarray(actions)
    if values.shape != (HORIZON,6) or not np.isfinite(values).all() or not np.equal(values, np.rint(values)).all():
        raise ValueError("Expected six integral action rows")
    if np.any(np.abs(values[:,:2]) > 127) or not np.isin(values[:,2:], [0,1]).all():
        raise ValueError("Action out of range")
    return f"{run} {sequence}\n" + "\n".join(" ".join(str(int(n)) for n in row) for row in values) + "\nEND\n"


def apply_item_policy(actions, sequence, policy="model", interval=120):
    """Optional unlearned baseline: tap Z for two frames, then explicitly release.

    This does not inspect inventory, choose item strategy, or count successful uses.
    """
    if policy not in {"model", "pulse"} or interval < HORIZON:
        raise ValueError("Unsupported item policy or interval")
    output = np.array(actions, copy=True)
    if policy == "pulse":
        for offset in range(HORIZON):
            pressed = (sequence*HORIZON + offset) % interval < 2
            output[offset, 4] = int(pressed)
            if pressed:
                output[offset, 1] = 0  # default item direction during the tap
    return output


def run_trial(model_path, directory, blocks=60, timeout=15, neutral=False, item_policy="model", item_interval=120,
              start_state=None, steering_policy="model", stop_event=None, on_progress=None, rl_model=None):
    if not 0 <= blocks <= 3000:
        raise ValueError("Trial must contain 0..3000 blocks (0..18000 emulated frames)")
    if item_policy not in {"model", "pulse"} or item_interval < HORIZON:
        raise ValueError("Unsupported item policy or interval")
    directory = Path(directory)
    if steering_policy not in {"model", "tunnel", "road", "path", "rl"}:
        raise ValueError("Unsupported steering policy")
    if steering_policy == "rl" and (rl_model is None or not Path(rl_model).is_file()):
        raise FileNotFoundError(f"Trained RL policy not found: {rl_model}")
    if start_state is not None:
        if not re.fullmatch(r"[a-f0-9]{32}_start\.State", start_state):
            raise ValueError("Start state must be a saved trial basename")
        if not (directory / start_state).is_file():
            raise FileNotFoundError(directory / start_state)
    directory.mkdir(parents=True, exist_ok=True)
    policy = Policy(model_path)
    guard = RoadGuard() if steering_policy == "road" else TunnelGuard()
    navigator = None
    if not read_text(directory / "ready.txt").startswith("READY "):
        raise RuntimeError("Load bizhawk/live.lua in Lua Console first")
    lock = directory / "runner.lock"
    try:
        handle = lock.open("x")
    except FileExistsError as exc:
        raise RuntimeError("A live runner lock exists. Stop the other runner first.") from exc
    run = uuid.uuid4().hex
    handle.write(run); handle.close()
    trial_dir = directory / "trials" / run
    trial_dir.mkdir(parents=True)
    result = {"run_id":run, "model":str(Path(model_path).resolve()), "requested_blocks":blocks,
              "acknowledged_frames":0, "state":"STARTING", "player":2,
              "item_policy":item_policy, "item_interval_frames":item_interval,
              "start_state":start_state, "steering_policy":steering_policy,
              "rl_model":str(Path(rl_model).resolve()) if rl_model else None,
              "purpose":"observation probe" if blocks==0 else ("neutral frame-step check" if neutral else "bounded " + steering_policy + " control trial")}
    started = time.monotonic()
    try:
        (directory / "stop.txt").unlink(missing_ok=True)
        suffix = f" {start_state}" if start_state else ""
        atomic_write(directory / "request.txt", f"{run} {blocks}{suffix}\n")
        expected = 0
        base_frame = None
        deadline = time.monotonic()+timeout
        with (trial_dir / "decisions.jsonl").open("w", encoding="utf-8") as log:
            while True:
                if stop_event is not None and stop_event.is_set():
                    atomic_write(directory / "stop.txt", "stop\n")
                    stop_deadline = time.monotonic() + 2
                    while time.monotonic() < stop_deadline:
                        stopped = parse_status(read_text(directory / "status.txt"))
                        if stopped and stopped[0] == run and stopped[2] not in {"OBS"}:
                            break
                        time.sleep(.02)
                    result["state"] = "USER_STOPPED"
                    break
                status = parse_status(read_text(directory / "status.txt"))
                if status and status[0] == run:
                    _, sequence, state, frame = status
                    if state not in {"OBS", "DONE"}:
                        raise RuntimeError(f"Emulator stopped trial: {state}")
                    if sequence == expected:
                        if base_frame is None:
                            base_frame = frame
                        if frame != base_frame + sequence*HORIZON:
                            raise RuntimeError("Emulator frame acknowledgement mismatch")
                        result["acknowledged_frames"] = sequence*HORIZON
                        observation = trial_dir / f"{sequence:04}.png"
                        shutil.copyfile(directory / "observation.png", observation)
                        telemetry = None
                        if steering_policy in ("path", "rl"):
                            telemetry = json.loads(read_text(directory / "telemetry.json"))
                            if navigator is None:
                                track = json.loads(read_text(directory / "track.json"))
                                if steering_policy == "rl":
                                    from .rl_env import RLDriver  # needs requirements-rl.txt
                                    navigator = RLDriver(rl_model, track, run)
                                else:
                                    navigator = Navigator(track, run)
                                (trial_dir / "track.json").write_text(json.dumps(track), encoding="utf-8")
                        with Image.open(observation) as image:
                            model_actions = policy.predict(image)
                            actions = apply_item_policy(model_actions,sequence,item_policy,item_interval)
                            if navigator is not None:
                                actions, steering_info = navigator.apply(telemetry, sequence, frame, actions)
                            else:
                                actions, steering_info = (guard.apply(image, actions) if steering_policy!="model"
                                                          else (actions, {"active":False}))
                        if neutral:
                            actions = np.zeros_like(actions)
                        decision = {"sequence":sequence,"observation_frame":frame,
                                    "actions":actions.tolist(),"model_actions":model_actions.tolist(),
                                    "item_policy":item_policy,"sent":state=="OBS"}
                        decision["steering"] = steering_info
                        decision["telemetry"] = telemetry
                        if steering_info.get("stop_reason") and not neutral:
                            decision["sent"] = False
                        log.write(json.dumps(decision)+"\n"); log.flush()
                        if on_progress is not None:
                            on_progress(decision)
                        if steering_info.get("stop_reason") and not neutral:
                            result["state"] = steering_info["stop_reason"]
                            break
                        if state == "DONE":
                            if sequence != blocks:
                                raise RuntimeError("Premature completion")
                            result["state"] = "DONE"
                            break
                        atomic_write(directory / "response.txt", response_text(run, sequence, actions))
                        expected += 1
                        deadline = time.monotonic()+timeout
                    elif sequence > expected:
                        raise RuntimeError("Skipped observation sequence")
                if time.monotonic() >= deadline:
                    raise TimeoutError("No fresh emulator acknowledgement; trial stopped")
                time.sleep(.01)
    except BaseException as exc:
        result["state"] = "ERROR"
        result["error"] = str(exc)
        raise
    finally:
        atomic_write(directory / "stop.txt", "stop\n")
        lock.unlink(missing_ok=True)
        result["wall_seconds"] = round(time.monotonic()-started, 3)
        (trial_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("probe","check","run","stop"))
    parser.add_argument("--model", type=Path, default=Path("models/luigi_vs_v2/model.npz"))
    parser.add_argument("--directory", type=Path, default=Path("runtime/live"))
    parser.add_argument("--blocks", type=int, default=60, help="6-frame blocks; maximum 3000")
    parser.add_argument("--item-policy", choices=("model", "pulse"), default="model")
    parser.add_argument("--item-interval", type=int, default=120, help="Pulse spacing in emulator frames")
    parser.add_argument("--start-state", help="Existing <run_id>_start.State basename in the live directory")
    parser.add_argument("--steering-policy", choices=("model", "tunnel", "road", "path", "rl"), default="model")
    parser.add_argument("--rl-model", type=Path, help="trained PPO .zip for --steering-policy rl")
    args = parser.parse_args()
    if args.command == "stop":
        args.directory.mkdir(parents=True, exist_ok=True)
        atomic_write(args.directory / "stop.txt", "stop\n")
        print("Stop requested. Lua leaves the game paused.")
    else:
        blocks = 0 if args.command=="probe" else (1 if args.command=="check" else args.blocks)
        run_trial(args.model,args.directory,blocks,neutral=args.command=="check",
                  item_policy=args.item_policy,item_interval=args.item_interval,
                  start_state=args.start_state,steering_policy=args.steering_policy,rl_model=args.rl_model)
