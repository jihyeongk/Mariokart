"""PyCharm entry point for reinforcement learning. Right-click -> Run, or add Parameters.

Default (no parameters): train on the real game, starting from the hand-written driver
(behaviour cloning), then improve with PPO. Load bizhawk/rl.lua in BizHawk first.

Examples (Run configuration -> Parameters):
  train --backend sim --timesteps 200000 --out models/rl/sim_check        # 3~5 min, no game needed
  train --backend bizhawk --pretrain-steps 3000 --timesteps 100000 --out models/rl/luigi_v1
  train --backend bizhawk --resume models/rl/luigi_v1/final.zip --timesteps 50000 --out models/rl/luigi_v1
  evaluate models/rl/luigi_v1/final.zip --backend bizhawk --episodes 5
  evaluate teacher --backend bizhawk --episodes 5                         # baseline to compare with
"""
import sys

from mk64_ai.rl_train import main

if __name__ == "__main__":
    main(sys.argv[1:] or ["train", "--backend", "bizhawk", "--pretrain-steps", "3000",
                          "--timesteps", "100000", "--out", "models/rl/luigi_v1", "--verbose"])
