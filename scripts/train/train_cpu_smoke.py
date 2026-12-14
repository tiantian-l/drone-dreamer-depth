"""CPU smoke test of the training pipeline without Isaac: point-mass backend + NavVecEnv + official DreamerV3 loop.

Checks that spaces, the step protocol, replay, train and report all run end to end with tiny networks.
Usage (any Python 3.12 env with jax[cpu]==0.4.33, the dreamerv3 deps, torch and ruamel.yaml):
    python scripts/train/train_cpu_smoke.py [--num_envs 4] [elements overrides, e.g. --run.steps 1000]
"""

import argparse
import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(1, os.path.join(REPO, "third_party", "dreamerv3"))

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--num_obstacles", type=int, default=2)
parser.add_argument("--configs", nargs="+", default=["drone_cpu_smoke"])
parser.add_argument("--seed", type=int, default=0)
args, rest = parser.parse_known_args()

from drone_dreamer_depth.agents import dreamer_loop  # noqa: E402
from drone_dreamer_depth.envs.nav_vec_env import NavVecEnv  # noqa: E402
from drone_dreamer_depth.envs.point_mass_backend import PointMassBackend  # noqa: E402
from drone_dreamer_depth.tasks.nav_task import NavTaskCfg  # noqa: E402


def main():
    import embodied  # noqa: F401  (registers embodied.jax)
    dreamer_loop.install_xla_flag_patch()
    config = dreamer_loop.load_config(os.path.join(REPO, "third_party", "dreamerv3"),
                                      os.path.join(REPO, "configs", "dreamer", "drone_depth.yaml"), args.configs, rest)
    cfg = NavTaskCfg()
    backend = PointMassBackend(args.num_envs, num_obstacles=args.num_obstacles, seed=args.seed)
    env = NavVecEnv(backend, cfg, seed=args.seed)
    summary = dreamer_loop.train(env, config)
    print("SUMMARY", json.dumps(summary, default=str))
    assert summary["updates_total"] and summary["updates_total"] > 0, "no train updates ran"
    assert summary["episodes"] > 0, "no episode finished"
    print("CPU SMOKE: PASS")


if __name__ == "__main__":
    main()
