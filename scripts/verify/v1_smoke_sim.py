"""V1 smoke test: start Isaac Lab, step an empty stage a fixed number of times, then exit.

Unlike scripts/tutorials/00_sim/create_empty.py (which loops while sim.is_running() and never
exits headless), this script stops on its own and returns exit code 0 on success.

Usage (from ~/isaac/IsaacLab, venv active, OMNI_KIT_ACCEPT_EULA=yes):
    ./isaaclab.sh -p <repo>/scripts/verify/v1_smoke_sim.py --viz none --steps 500
"""

import argparse
import time

T0 = time.perf_counter()

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="V1 smoke test: fixed-step empty stage.")
parser.add_argument("--steps", type=int, default=500, help="number of physics steps")
parser.add_argument("--dt", type=float, default=0.01, help="physics dt [s]")
add_launcher_args(parser)
args_cli = parser.parse_args()

from isaaclab.sim import SimulationCfg, SimulationContext


def log(msg: str) -> None:
    print(f"[V1-SMOKE] {msg}", flush=True)


def main() -> None:
    sim_cfg = SimulationCfg(dt=args_cli.dt, device=args_cli.device)
    with launch_simulation(sim_cfg, args_cli):
        t_launch = time.perf_counter()
        log(f"launch_s={t_launch - T0:.1f}")

        sim = SimulationContext(sim_cfg)
        sim.reset()
        t_reset = time.perf_counter()
        log(f"reset_s={t_reset - t_launch:.1f} device={sim_cfg.device}")

        # warm-up steps are not timed
        for _ in range(10):
            sim.step()

        t_start = time.perf_counter()
        for i in range(args_cli.steps):
            sim.step()
            if (i + 1) % max(1, args_cli.steps // 5) == 0:
                log(f"step {i + 1}/{args_cli.steps}")
        t_end = time.perf_counter()

        per_step_ms = (t_end - t_start) / args_cli.steps * 1e3
        log(f"steps={args_cli.steps} per_step_ms={per_step_ms:.3f} total_s={t_end - T0:.1f}")
        log("RESULT=PASS")
    # launch_simulation closes Kit on exit; a sys.exit(n) inside the block keeps its status


if __name__ == "__main__":
    main()
