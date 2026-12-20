"""Train / evaluate a PPO driving policy.

Typical order (see README chapter 10):
  1. sim check   : python -m mk64_ai.rl_train train --backend sim --timesteps 200000 --out models/rl/sim_check
  2. real game   : python -m mk64_ai.rl_train train --backend bizhawk --pretrain-steps 3000 --timesteps 100000 --out models/rl/luigi_v1
  3. evaluate    : python -m mk64_ai.rl_train evaluate models/rl/luigi_v1/final.zip --backend bizhawk --episodes 5
  4. race        : python run_race.py --headless --policy rl --rl-model models/rl/luigi_v1/final.zip

--pretrain-steps N first drives N steps with the hand-written path follower (the "teacher"),
then trains the policy network to copy it (behaviour cloning). PPO then improves on it with rewards.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from .rl_env import DEFAULT_STATES, BizHawkBackend, MarioKartEnv, teacher_action

ROOT = Path(__file__).resolve().parent.parent


def make_env(backend_name, states=None, max_steps=600, seed=0):
    if backend_name == "sim":
        from .rl_sim import SimBackend
        backend = SimBackend(ROOT, seed=seed)
        states = ["sim"]
    else:
        backend = BizHawkBackend(ROOT)
        states = states or DEFAULT_STATES
    return MarioKartEnv(backend, states=states, max_steps=max_steps)


class EpisodeLog:
    """Writes one CSV row per finished episode: the learning curve."""

    def __init__(self, path):
        self.path = Path(path)
        new = not self.path.exists()
        self.file = self.path.open("a", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        if new:
            self.writer.writerow(["time", "timesteps", "episode_return", "steps", "path_progress",
                                  "max_path_distance", "end_reason", "start_state"])

    def write(self, timesteps, ep):
        self.writer.writerow([round(time.time(), 1), timesteps, round(ep["return"], 2), ep["steps"],
                              ep["progress"], round(ep["max_distance"], 1), ep["end"], ep["state"]])
        self.file.flush()


def run_episode(env, choose, state=None, seed=None):
    obs, info = env.reset(seed=seed, options={"state": state} if state else None)
    ep = {"return": 0.0, "steps": 0, "progress": 0, "max_distance": 0.0, "state": info["state"]}
    while True:
        action = choose(obs, env)
        obs, reward, terminated, truncated, info = env.step(action)
        ep["return"] += reward
        ep["steps"] += 1
        ep["progress"] += info["progress"]
        ep["max_distance"] = max(ep["max_distance"], info["path_distance"])
        if terminated or truncated:
            ep["end"] = info["end_reason"]
            ep["final_lap"] = info["lap"]
            return ep


def collect_teacher(env, steps, noise=0.15, seed=0):
    """Drive with the teacher. Small random noise visits slightly-off states (a DAgger-like trick),
    but the label is always the teacher's clean action for the state actually reached."""
    rng = np.random.default_rng(seed)
    observations, actions = [], []
    obs, _ = env.reset(seed=seed)
    for _ in range(steps):
        label = teacher_action(env.telemetry, env.points)
        observations.append(obs)
        actions.append(label)
        executed = np.clip(label + rng.normal(0, noise, size=2), -1, 1)
        obs, _, terminated, truncated, _ = env.step(executed)
        if terminated or truncated:
            obs, _ = env.reset()
    return np.asarray(observations, np.float32), np.asarray(actions, np.float32)


def behaviour_clone(model, observations, actions, epochs=40, batch=256, lr=1e-3):
    """Supervised pre-training of the PPO actor (mean action) on teacher labels."""
    import torch
    policy = model.policy
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    x = torch.as_tensor(observations)
    y = torch.as_tensor(actions)
    losses = []
    for _ in range(epochs):
        order = torch.randperm(len(x))
        total = 0.0
        for i in range(0, len(x), batch):
            idx = order[i:i + batch]
            features = policy.extract_features(x[idx], policy.pi_features_extractor)
            latent = policy.mlp_extractor.forward_actor(features)
            mean = policy.action_net(latent)
            loss = torch.nn.functional.mse_loss(mean, y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        losses.append(total / len(x))
    return losses


def train(args):
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

    out = Path(args.out)
    if out.exists() and not args.resume:
        raise FileExistsError(f"Choose a new output folder (or use --resume): {out}")
    out.mkdir(parents=True, exist_ok=True)
    env = make_env(args.backend, args.states, args.max_steps, args.seed)
    log = EpisodeLog(out / "episodes.csv")

    class LogEpisodes(BaseCallback):
        def __init__(self):
            super().__init__()
            self.current = None

        def _on_step(self):
            info = self.locals["infos"][0]
            if self.current is None:
                self.current = {"return": 0.0, "steps": 0, "progress": 0, "max_distance": 0.0,
                                "state": getattr(env, "start_state", "")}
            self.current["return"] += float(self.locals["rewards"][0])
            self.current["steps"] += 1
            self.current["progress"] += info["progress"]
            self.current["max_distance"] = max(self.current["max_distance"], info["path_distance"])
            if self.locals["dones"][0]:
                self.current["end"] = info.get("end_reason", "")
                log.write(self.num_timesteps, self.current)
                if args.verbose:
                    print(f"[{self.num_timesteps:>7}] return {self.current['return']:8.1f}  "
                          f"progress {self.current['progress']:4}  end {self.current['end']}")
                self.current = None
            return True

    if args.resume:
        model = PPO.load(args.resume, env=env, device="cpu")
    else:
        model = PPO("MlpPolicy", env, seed=args.seed, device="cpu", verbose=0,
                    n_steps=args.n_steps, batch_size=64, learning_rate=args.lr, gamma=0.99,
                    gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                    policy_kwargs={"net_arch": [64, 64], "log_std_init": args.log_std_init})
    meta = {"backend": args.backend, "timesteps": args.timesteps, "pretrain_steps": args.pretrain_steps,
            "states": env.states, "max_steps": args.max_steps, "seed": args.seed, "lr": args.lr,
            "n_steps": args.n_steps, "log_std_init": args.log_std_init, "resume": args.resume}

    if args.pretrain_steps and not args.resume:
        print(f"Collecting {args.pretrain_steps} teacher steps for behaviour cloning ...")
        observations, actions = collect_teacher(env, args.pretrain_steps, seed=args.seed)
        losses = behaviour_clone(model, observations, actions)
        meta["bc_loss_first_last"] = [round(losses[0], 4), round(losses[-1], 4)]
        np.savez_compressed(out / "teacher_data.npz", observations=observations, actions=actions)
        model.save(out / "after_bc.zip")
        print(f"Behaviour cloning MSE {losses[0]:.4f} -> {losses[-1]:.4f}")

    (out / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    checkpoints = CheckpointCallback(save_freq=args.checkpoint_every, save_path=str(out / "checkpoints"),
                                     name_prefix="ppo")
    started = time.monotonic()
    try:
        model.learn(total_timesteps=args.timesteps, callback=[LogEpisodes(), checkpoints],
                    reset_num_timesteps=not args.resume)
    except KeyboardInterrupt:
        print("Interrupted - saving what was learned so far.")
    finally:
        model.save(out / "final.zip")
        log.file.close()
        env.close()
    print(f"Saved {out / 'final.zip'}  ({time.monotonic() - started:.0f} s). Learning curve: {out / 'episodes.csv'}")


def evaluate(args):
    from stable_baselines3 import PPO
    env = make_env(args.backend, args.states, args.max_steps, args.seed)
    model = PPO.load(args.model, device="cpu") if args.model != "teacher" else None

    def choose(obs, e):
        if model is None:
            return teacher_action(e.telemetry, e.points)
        return model.predict(obs, deterministic=True)[0]

    results = []
    states = env.states if args.backend == "bizhawk" else [None]
    for i in range(args.episodes):
        state = states[i % len(states)]
        ep = run_episode(env, choose, state=state, seed=args.seed + 1000 + i)
        results.append(ep)
        print(f"episode {i}: return {ep['return']:.1f}, progress {ep['progress']}, steps {ep['steps']}, "
              f"max distance {ep['max_distance']:.0f}, end {ep['end']}, start {ep['state']}")
    summary = {"model": args.model, "backend": args.backend, "episodes": len(results),
               "mean_return": float(np.mean([r["return"] for r in results])),
               "mean_progress_per_step": float(np.mean([r["progress"] / r["steps"] for r in results])),
               "end_reasons": {k: sum(r["end"] == k for r in results) for k in {r["end"] for r in results}},
               "worst_max_distance": float(max(r["max_distance"] for r in results))}
    print(json.dumps(summary, indent=2))
    env.close()
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("--backend", choices=("sim", "bizhawk"), default="bizhawk")
        p.add_argument("--states", nargs="+", help="saved .State names (runtime/rl/states or runtime/live)")
        p.add_argument("--max-steps", type=int, default=600, help="steps per episode (600 = 60 game seconds)")
        p.add_argument("--seed", type=int, default=0)
        if name == "train":
            p.add_argument("--out", required=True)
            p.add_argument("--timesteps", type=int, default=100_000)
            p.add_argument("--pretrain-steps", type=int, default=0, help="teacher steps for behaviour cloning")
            p.add_argument("--resume", help="continue from a saved .zip")
            p.add_argument("--lr", type=float, default=3e-4)
            p.add_argument("--n-steps", type=int, default=1024)
            p.add_argument("--log-std-init", type=float, default=-1.0,
                           help="initial exploration noise (std = e^x); -1 keeps a cloned policy usable")
            p.add_argument("--checkpoint-every", type=int, default=10_000)
            p.add_argument("--verbose", action="store_true")
        else:
            p.add_argument("model", help="path to a .zip, or 'teacher' for the hand-written baseline")
            p.add_argument("--episodes", type=int, default=5)
    args = parser.parse_args(argv)
    return train(args) if args.command == "train" else evaluate(args)


if __name__ == "__main__":
    main()
