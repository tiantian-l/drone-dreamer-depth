"""V5 diagnostic: why does the drone sink under the random policy?

V5 (256 envs): all 2140 out-of-box terminations were z < 0.3 m after ~3.7 s, although the random v_up command is
zero-mean. Here each group randomises only one command component (10 Hz, same ranges as V5), no obstacles:
  g0 hover      all zero
  g1 v_fwd      v_fwd ~ U[0, 2], rest 0
  g2 v_up       v_up  ~ U[-1, 1], rest 0
  g3 yaw        yaw_rate ~ U[-1, 1], rest 0
  g4 all        all three random (= V5)
  g5 fwd+yaw    v_fwd and yaw_rate random, v_up 0
Per group: height change after --duration s (no termination, no ground), fraction of physics steps where any
desired motor thrust is outside the thruster range (saturation), mean collective desired thrust / (m g), tilt,
vertical tracking: mean |v_cmd - v_meas|, signed bias mean(v_meas - v_cmd), and the residual against a first-order
reference model v_ref (gain K_vel,z = 1.75, i.e. what the Lee loop is designed to do): mean and RMS of v_meas - v_ref.
A zero-mean command through a linear first-order loop gives zero-mean height change; a clearly negative bias or
residual means a nonlinearity (thrust saturation, asymmetric motor dynamics) or a bug.
Every group is run twice: with the default vertical gain K_vel,z = 1.75 (ARL midpoint) and with --k_up_alt
(default 3.0). With a proportional velocity loop the steady vertical bias from a thrust deficit scales ~1/K_vel,z,
so the sink should shrink by roughly 1.75/3.0 if the asymmetric-motor explanation holds.
Diagnostic only: exit code 0 if it ran.
"""

import argparse
import json
import math
import os
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="V5 sink diagnostic.")
parser.add_argument("--envs_per_group", type=int, default=16)
parser.add_argument("--dt", type=float, default=0.01)
parser.add_argument("--decimation", type=int, default=10)
parser.add_argument("--duration", type=float, default=5.0)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--k_up_alt", type=float, default=3.0, help="second vertical K_vel to compare against 1.75")
parser.add_argument("--out_dir", type=str, default=os.path.join(REPO, "outputs", "verify", "v5_sink", time.strftime("%Y%m%d_%H%M%S")))
add_launcher_args(parser)
args_cli = parser.parse_args()

import torch  # noqa: E402

from isaaclab_physx.physics import PhysxCfg  # noqa: E402

from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402

GROUPS = ["hover", "v_fwd", "v_up", "yaw", "all", "fwd+yaw"]
SPAWN_Z = 20.0  # high up: nothing to hit, no ground


def log(msg):
    print(f"[V5S] {msg}", flush=True)


def main():
    torch.manual_seed(args_cli.seed)
    sim_cfg = SimulationCfg(dt=args_cli.dt, device=args_cli.device, physics=PhysxCfg(), use_newton_actuators=False)
    with launch_simulation(sim_cfg, args_cli):
        import isaaclab.sim.utils.prims as prim_utils

        from drone_dreamer_depth.sim.isaaclab.quadrotor import (
            GRAVITY,
            VelocityCommandController,
            make_quadrotor_cfg,
            reset_quadrotor,
            to_torch,
            vehicle_frame_state,
        )
        from isaaclab_contrib.assets import Multirotor

        sim = SimulationContext(sim_cfg)
        dev = sim.device
        G = len(GROUPS)
        N = 2 * G * args_cli.envs_per_group
        g = torch.arange(N, device=dev) % G
        alt = (torch.arange(N, device=dev) // G) % 2 == 1   # second half of each block: alternative vertical gain
        side = math.ceil(math.sqrt(N))
        origins = torch.tensor([[(i % side) * 10.0, (i // side) * 10.0, 0.0] for i in range(N)], device=dev)
        for i in range(N):
            prim_utils.create_prim(f"/World/Env_{i}", "Xform", translation=tuple(origins[i].tolist()))
        robot = Multirotor(make_quadrotor_cfg("/World/Env_[^/]*/Robot", sim_dt=args_cli.dt, init_pos=(0.0, 0.0, SPAWN_Z),
                                              randomize_thruster=False))
        sim.reset()
        robot.update(args_cli.dt)
        ctrl = VelocityCommandController(robot, N, dev)
        spawn = origins + torch.tensor([0.0, 0.0, SPAWN_Z], device=dev)
        reset_quadrotor(robot, ctrl, torch.arange(N, device=dev), spawn)
        robot.update(args_cli.dt)
        # after the reset: reset_idx re-samples gains from the (fixed) range, which would undo this
        K_DEF = 1.75
        ctrl.ctrl.K_vel_current[~alt, 2] = K_DEF  # set explicitly: the package default changed to 3.0 on 2026-12-14
        ctrl.ctrl.K_vel_current[alt, 2] = args_cli.k_up_alt
        K_up = torch.where(alt, torch.full((N,), args_cli.k_up_alt, device=dev), torch.full((N,), K_DEF, device=dev))
        log(f"vertical K_vel: {K_DEF} for {int((~alt).sum())} envs, {args_cli.k_up_alt} for {int(alt.sum())} envs")

        act = next(iter(robot.actuators.values()))
        rng = getattr(act.cfg, "thrust_range", None)
        t_min, t_max = (float(rng[0]), float(rng[1])) if rng is not None else (0.0, float("inf"))
        mass = ctrl.mass
        mg = (mass.reshape(-1)[0].item() if torch.is_tensor(mass) else float(mass)) * GRAVITY
        log(f"device={dev} N={N} thrust_range={rng} m*g={mg:.3f} N")

        cmd = torch.zeros(N, 4, device=dev)
        n_pol = int(args_cli.duration / (args_cli.dt * args_cli.decimation))
        sat_steps = torch.zeros(N, device=dev)
        sat_low = torch.zeros(N, device=dev)
        sat_high = torch.zeros(N, device=dev)
        coll_ratio = torch.zeros(N, device=dev)
        vz_err = torch.zeros(N, device=dev)
        vz_bias = torch.zeros(N, device=dev)       # signed mean(v_meas - v_cmd)
        ref_res = torch.zeros(N, device=dev)       # signed mean(v_meas - v_ref), v_ref = first-order model of the command
        ref_res_sq = torch.zeros(N, device=dev)
        v_ref = torch.zeros(N, device=dev)
        tilt_max = torch.zeros(N, device=dev)
        thr_min = torch.full((N,), float("inf"), device=dev)
        thr_max = torch.full((N,), -float("inf"), device=dev)
        yaw_torque = torch.zeros(N, device=dev)
        n_phys = 0
        for _ in range(n_pol):
            a = torch.rand(N, 3, device=dev) * 2 - 1
            cmd.zero_()
            fwd = (g == 1) | (g == 4) | (g == 5)
            up = (g == 2) | (g == 4)
            yaw = (g == 3) | (g == 4) | (g == 5)
            cmd[fwd, 0] = a[fwd, 0] + 1.0
            cmd[up, 2] = a[up, 1]
            cmd[yaw, 3] = a[yaw, 2]
            for _ in range(args_cli.decimation):
                ctrl.apply(cmd)
                robot.write_data_to_sim()
                sim.step(render=False)
                robot.update(args_cli.dt)
                thr = ctrl.last_thrust
                lo = (thr < t_min - 1e-6).any(1)
                hi = (thr > t_max + 1e-6).any(1)
                sat_low += lo.float()
                sat_high += hi.float()
                sat_steps += (lo | hi).float()
                thr_min = torch.minimum(thr_min, thr.min(1).values)
                thr_max = torch.maximum(thr_max, thr.max(1).values)
                coll_ratio += thr.sum(1) / mg
                yaw_torque += ctrl.last_wrench[:, 5].abs()
                st = vehicle_frame_state(robot)
                vz = st["vel_v"][:, 2]
                v_ref += (cmd[:, 2] - v_ref) * (1.0 - torch.exp(-K_up * args_cli.dt))
                vz_err += (cmd[:, 2] - vz).abs()
                vz_bias += vz - cmd[:, 2]
                ref_res += vz - v_ref
                ref_res_sq += (vz - v_ref) ** 2
                tilt_max = torch.maximum(tilt_max, st["tilt"])
                n_phys += 1
        dz = to_torch(robot.data.root_pos_w)[:, 2] - spawn[:, 2]

        out = {}
        for gi, gname in enumerate(GROUPS):
          for use_alt in (False, True):
            m = (g == gi) & (alt == use_alt)
            name = f"{gname}@K{args_cli.k_up_alt if use_alt else K_DEF}"
            out[name] = dict(
                dz_mean=round(dz[m].mean().item(), 3), dz_min=round(dz[m].min().item(), 3),
                sat_frac=round((sat_steps[m] / n_phys).mean().item(), 3),
                sat_low_frac=round((sat_low[m] / n_phys).mean().item(), 3),
                sat_high_frac=round((sat_high[m] / n_phys).mean().item(), 3),
                desired_thrust_min_max=[round(thr_min[m].min().item(), 3), round(thr_max[m].max().item(), 3)],
                collective_over_mg=round((coll_ratio[m] / n_phys).mean().item(), 3),
                mean_abs_yaw_torque=round((yaw_torque[m] / n_phys).mean().item(), 4),
                vz_abs_err_mean=round((vz_err[m] / n_phys).mean().item(), 3),
                vz_bias_mean=round((vz_bias[m] / n_phys).mean().item(), 3),
                vz_minus_ref_mean=round((ref_res[m] / n_phys).mean().item(), 3),
                vz_minus_ref_rms=round((ref_res_sq[m] / n_phys).mean().sqrt().item(), 3),
                tilt_max_deg=round(math.degrees(tilt_max[m].max().item()), 1),
            )
        for name, v in out.items():
            log(f"{name:14s} {v}")
        os.makedirs(args_cli.out_dir, exist_ok=True)
        with open(os.path.join(args_cli.out_dir, "summary.json"), "w") as fh:
            json.dump(dict(groups=out, thrust_range=[t_min, t_max], mg=mg, args=vars(args_cli),
                           gpu=torch.cuda.get_device_name(0)), fh, indent=2, default=str)
        log(f"out_dir={args_cli.out_dir}")
        log("RESULT=DONE")
        sys.exit(0)


if __name__ == "__main__":
    main()
