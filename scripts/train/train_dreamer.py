"""Train the official DreamerV3 on the Isaac Lab navigation env (task v1, s_0_empty by default).

One process, one GPU: Isaac Lab (torch, PhysX, Warp ray casting) steps all envs; JAX runs the Dreamer agent from the
overlay (scripts/verify/v5b_jax_overlay.sh) -- the V5b-0 setup (jax 0.4.33 + --xla_gpu_enable_triton_gemm=false).
Use scripts/train/train_dreamer.sh to launch.

Own flags are listed below; every other --key value goes to the Dreamer config (elements syntax), e.g.
    --run.train_ratio 256 --run.steps 1e5 --batch_size 16 --logdir outputs/train/my_run
"""

import argparse
import json
import os
import subprocess
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
DREAMER_ROOT = os.path.join(REPO, "third_party", "dreamerv3")

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

parser = argparse.ArgumentParser(description="DreamerV3 (official) + Isaac Lab depth navigation.")
parser.add_argument("--overlay", type=str, required=True, help="JAX overlay directory (v5b_jax_overlay.sh)")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--num_obstacles", type=int, default=0, help="static boxes per env (0 = s_0_empty)")
parser.add_argument("--dt", type=float, default=0.01)
parser.add_argument("--decimation", type=int, default=10)
parser.add_argument("--randomize_thruster", type=int, default=1)
parser.add_argument("--randomize_gains", type=int, default=0)
parser.add_argument("--configs", nargs="+", default=["size12m", "drone_depth"])
parser.add_argument("--max_minutes", type=float, default=0.0, help="stop after this wall time (0 = run.steps only)")
parser.add_argument("--seed_env", type=int, default=0)
add_launcher_args(parser)
args_cli, dreamer_argv = parser.parse_known_args()

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import torch  # noqa: E402

from isaaclab_physx.physics import PhysxCfg  # noqa: E402

from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402


def log(msg):
    print(f"[TRAIN] {msg}", flush=True)


def git_rev(path):
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except Exception:
        return "?"


def main():
    sim_cfg = SimulationCfg(dt=args_cli.dt, device=args_cli.device, physics=PhysxCfg(), use_newton_actuators=False)
    with launch_simulation(sim_cfg, args_cli):
        from drone_dreamer_depth.envs.nav_vec_env import NavVecEnv
        from drone_dreamer_depth.sim.isaaclab.nav_backend import IsaacBackend
        from drone_dreamer_depth.tasks.nav_task import NavTaskCfg

        sim = SimulationContext(sim_cfg)
        task_cfg = NavTaskCfg(policy_dt=args_cli.dt * args_cli.decimation)
        backend = IsaacBackend(sim, args_cli.num_envs, task_cfg.arena_lo, task_cfg.arena_hi,
                               num_obstacles=args_cli.num_obstacles, dt=args_cli.dt, decimation=args_cli.decimation,
                               contact_threshold=task_cfg.contact_force_threshold,
                               randomize_thruster=bool(args_cli.randomize_thruster),
                               randomize_gains=bool(args_cli.randomize_gains), seed=args_cli.seed_env, log=log)
        env = NavVecEnv(backend, task_cfg, seed=args_cli.seed_env)

        # JAX side: overlay + dreamerv3 appended AFTER Kit started (Isaac's numpy etc. stay first on sys.path)
        sys.path.append(args_cli.overlay)
        sys.path.append(DREAMER_ROOT)
        import embodied  # noqa: F401
        import jax

        from drone_dreamer_depth.agents import dreamer_loop
        dreamer_loop.install_xla_flag_patch(log=log)
        config = dreamer_loop.load_config(DREAMER_ROOT, os.path.join(REPO, "configs", "dreamer", "drone_depth.yaml"),
                                          args_cli.configs, dreamer_argv)
        if not os.path.isabs(config.logdir):
            config = config.update(logdir=os.path.join(REPO, config.logdir))
        os.makedirs(config.logdir, exist_ok=True)
        info = dict(
            args=vars(args_cli), dreamer_argv=dreamer_argv, task=task_cfg.to_dict(),
            repo_rev=git_rev(REPO), dreamer_rev=git_rev(DREAMER_ROOT), jax=jax.__version__,
            torch=torch.__version__, gpu=torch.cuda.get_device_name(0), setup_s=round(backend.setup_s, 1),
            xla_flags_env_at_start=os.environ.get("XLA_FLAGS", ""),
        )
        with open(os.path.join(config.logdir, "run_info.json"), "w") as fh:
            json.dump(info, fh, indent=2, default=str)
        log(f"logdir={config.logdir} repo={info['repo_rev']} dreamer={info['dreamer_rev']} jax={jax.__version__}")
        t0 = time.time()
        summary = dreamer_loop.train(env, config, max_minutes=args_cli.max_minutes, log=log, extra_info=dict(
            num_envs=args_cli.num_envs, num_obstacles=args_cli.num_obstacles))
        summary["wall_s"] = round(time.time() - t0, 1)
        with open(os.path.join(config.logdir, "summary.json"), "w") as fh:
            json.dump(summary, fh, indent=2, default=str)
        log(f"SUMMARY {json.dumps(summary, default=str)}")
        log("RESULT=DONE")


if __name__ == "__main__":
    main()
