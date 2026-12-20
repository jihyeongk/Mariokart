"""Metrics derived from acknowledged observations, not guesses about race results."""
import json
from pathlib import Path


def summarize(trial):
    trial = Path(trial)
    summary = json.loads((trial / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (trial / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if r.get("telemetry")]
    result = {"run_id": summary["run_id"], "state": summary["state"],
              "finished": summary["state"] == "FINISHED",
              "acknowledged_frames": summary["acknowledged_frames"],
              "emulated_seconds_at_60fps": summary["acknowledged_frames"] / 60,
              "note": "Elapsed simulation time includes countdown; not the game's lap timer. Distance is not a grass detector."}
    if not rows:
        return result
    first = rows[0]["telemetry"]
    last = rows[-1]["telemetry"]
    result.update(start_lap=first["lap"], end_lap=last["lap"],
                  start_path_index=first["nearest"], end_path_index=last["nearest"],
                  lap_crossings=[], recovery_episodes=0, far_from_path_frames=0,
                  max_path_distance=0, backwards_path_steps=0)
    was_recovering = False
    for i, row in enumerate(rows):
        t, steering = row["telemetry"], row["steering"]
        result["max_path_distance"] = max(result["max_path_distance"], steering.get("path_distance", 0))
        if i:
            previous = rows[i-1]
            p = previous["telemetry"]
            elapsed = t["frame"] - p["frame"]
            if elapsed != 6:
                raise ValueError("Non-contiguous observations")
            if previous["steering"].get("path_distance", 0) > 100:
                result["far_from_path_frames"] += elapsed
            delta = (t["nearest"] - p["nearest"] + t["path_count"]//2) % t["path_count"] - t["path_count"]//2
            if delta < 0:
                result["backwards_path_steps"] += -delta
            if t["lap"] > p["lap"]:
                result["lap_crossings"].append({"lap": t["lap"], "elapsed_frames": t["frame"]-first["frame"]})
        recovering = steering.get("mode") in {"align", "brake_to_align", "back_out"}
        if recovering and not was_recovering:
            result["recovery_episodes"] += 1
        was_recovering = recovering
    return result
