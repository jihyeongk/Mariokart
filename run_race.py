"""PyCharm: run a single bounded race from the current game state."""
import argparse
import json
from pathlib import Path

from mk64_ai.evaluation import summarize
from mk64_ai.live import run_trial


def main():
    parser = argparse.ArgumentParser(description="P2 path controller until finish or time limit")
    parser.add_argument("--seconds", type=int, default=300, choices=range(1,301), metavar="1..300")
    parser.add_argument("--headless", action="store_true", help="Start immediately without the control panel")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--start-state", help="Saved trial start basename; omit to use current race")
    start.add_argument("--grid-test", action="store_true", help="Restore the saved stationary starting-grid test")
    parser.add_argument("--policy", choices=("path", "rl"), default="path",
                        help="path = hand-written path follower, rl = trained PPO policy")
    parser.add_argument("--rl-model", default="models/rl/luigi_v1/final.zip",
                        help="trained PPO .zip (relative to the project) for --policy rl")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    rl_model = root / args.rl_model if args.policy == "rl" else None
    if not args.headless:
        from mk64_ai.panel import launch
        launch(root, args.seconds,
               "5f928426d2014ed18b3cd6a08daf7fa7_start.State" if args.grid_test else args.start_state,
               policy=args.policy, rl_model=rl_model)
        return
    print("최신 live.lua를 다시 불러오고 Luigi Raceway 2인 VS를 준비하세요.")
    print("완주 또는 제한 시간에 정지합니다. 중단: Ctrl+C / PyCharm 중단 버튼.")
    result = run_trial(root / "models/luigi_vs_v2/model.npz", root / "runtime/live",
                       blocks=args.seconds*10, item_policy="pulse", steering_policy=args.policy, rl_model=rl_model,
                       start_state="5f928426d2014ed18b3cd6a08daf7fa7_start.State" if args.grid_test else args.start_state)
    trial = root / "runtime/live/trials" / result["run_id"]
    report = summarize(trial)
    (trial / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("결과:", trial / "evaluation.json")


if __name__ == "__main__":
    main()
