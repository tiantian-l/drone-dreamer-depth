"""V2: quadrotor + Lee velocity controller -- hover and velocity step responses.

Spawns N copies of ARL Robot 1 (isaaclab_contrib Multirotor) in free space with gravity, and runs a
fixed command schedule in the yaw-only vehicle frame [v_fwd, v_lat, v_up, yaw_rate]:

  hover 4 s -> v_fwd step -> hover -> v_up +step -> v_up -step -> yaw-rate step -> hover

The controller runs every physics step (dt = 0.01 s, 100 Hz). Metrics per segment and env:
steady-state error (mean over the last 1 s), 90 % rise time, overshoot; hover drift and tilt.
Writes summary.json and timeseries_env0.csv (and a PNG if matplotlib is available) to --out_dir.

Usage (from ~/isaac/IsaacLab, venv active, OMNI_KIT_ACCEPT_EULA=yes):
    ./isaaclab.sh -p <repo>/scripts/verify/v2_velocity_ctrl.py --viz none --num_envs 16 --out_dir <dir>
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

parser = argparse.ArgumentParser(description="V2: hover + velocity step test with Lee velocity controller.")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--dt", type=float, default=0.01, help="physics dt [s]")
parser.add_argument("--v_fwd", type=float, default=1.0, help="forward step [m/s]")
parser.add_argument("--v_up", type=float, default=0.5, help="vertical step magnitude [m/s]")
parser.add_argument("--yaw_rate", type=float, default=0.5, help="yaw-rate step [rad/s]")
parser.add_argument("--k_vel_z", type=float, default=None,
                    help="override the vertical Lee K_vel for all envs (default: package gains, 3.0 since 2026-12-14 / random range)")
parser.add_argument("--randomize", action="store_true", help="randomize thruster constants and Lee gains (ARL ranges)")
parser.add_argument("--out_dir", type=str, default=os.path.join(REPO, "outputs", "verify", "v2", time.strftime("%Y%m%d_%H%M%S")))
add_launcher_args(parser)
args_cli = parser.parse_args()

import torch  # noqa: E402

from isaaclab_physx.physics import PhysxCfg  # noqa: E402

from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402

# Provisional pass thresholds (to be revisited once we see the real responses).
TH = dict(
    hover_pos_drift_m=0.10,  # |p(t_end) - p(t_start)| over the last 2 s of a hover segment
    hover_tilt_deg=3.0,  # max tilt during the last 2 s of a hover segment
    vel_ss_err=0.10,  # |mean(v) - v_cmd| over the last 1 s of a step [m/s]
    vel_rise_factor=1.25,  # 90 % rise time <= factor * ln(10)/K_vel (first-order bound, per env and axis)
    yaw_rise_s=1.5,  # 90 % rise time for the yaw-rate step
    vel_overshoot=0.30,  # (peak - cmd) / cmd
    yaw_ss_err=0.10,  # [rad/s]
    min_alt_m=0.5,
)


def log(msg: str) -> None:
    print(f"[V2] {msg}", flush=True)


def build_schedule(a):
    # (name, duration_s, cmd[v_fwd, v_lat, v_up, yaw_rate], channel index measured, kind)
    return [
        ("hover_0", 4.0, [0, 0, 0, 0], None, "hover"),
        ("fwd_step", 4.0, [a.v_fwd, 0, 0, 0], 0, "step"),
        ("hover_1", 4.0, [0, 0, 0, 0], None, "hover"),
        ("up_step", 3.0, [0, 0, a.v_up, 0], 2, "step"),
        ("down_step", 3.0, [0, 0, -a.v_up, 0], 2, "step"),
        ("yaw_step", 4.0, [0, 0, 0, a.yaw_rate], 3, "step"),
        ("hover_2", 4.0, [0, 0, 0, 0], None, "hover"),
    ]


def step_metrics(t, y, cmd, y0):
    """t, y: (T,) and (T, E) tensors for one segment; cmd scalar; y0: (E,) value at segment start."""
    dy_cmd = cmd - y0  # (E,)
    last = t >= (t[-1] - 1.0)
    ss = y[last].mean(0)
    ss_err = (ss - cmd).abs()
    # rise time: first time y crosses y0 + 0.9 * (cmd - y0)
    frac = (y - y0) / torch.where(dy_cmd.abs() > 1e-6, dy_cmd, torch.ones_like(dy_cmd))
    reached = frac >= 0.9
    idx = torch.where(reached.any(0), reached.float().argmax(0), torch.full_like(ss, len(t) - 1).long())
    rise = t[idx] - t[0]
    rise = torch.where(reached.any(0), rise, torch.full_like(rise, float("inf")))
    overshoot = (frac.max(0).values - 1.0).clamp(min=0.0)
    return ss_err, rise, overshoot


def main() -> None:
    sim_cfg = SimulationCfg(dt=args_cli.dt, device=args_cli.device, physics=PhysxCfg(), use_newton_actuators=False)
    with launch_simulation(sim_cfg, args_cli):
        import isaaclab.sim.utils.prims as prim_utils

        from drone_dreamer_depth.sim.isaaclab.quadrotor import (
            VelocityCommandController,
            make_quadrotor_cfg,
            to_torch,
            vehicle_frame_state,
        )
        from isaaclab_contrib.assets import Multirotor

        sim = SimulationContext(sim_cfg)
        dev = sim.device
        N = args_cli.num_envs
        spacing = 4.0
        side = math.ceil(math.sqrt(N))
        for i in range(N):
            prim_utils.create_prim(f"/World/Env_{i}", "Xform", translation=((i % side) * spacing, (i // side) * spacing, 0.0))
        robot_cfg = make_quadrotor_cfg("/World/Env_[^/]*/Robot", sim_dt=args_cli.dt, init_pos=(0.0, 0.0, 3.0),
                                       randomize_thruster=args_cli.randomize)
        robot = Multirotor(robot_cfg)

        t0 = time.perf_counter()
        sim.reset()
        log(f"reset_s={time.perf_counter() - t0:.1f} device={dev} num_envs={N} thrusters={robot.num_thrusters} "
            f"bodies={robot.num_bodies}")
        robot.update(args_cli.dt)

        ctrl = VelocityCommandController(robot, N, dev, randomize_gains=args_cli.randomize)
        if args_cli.k_vel_z is not None:
            # no reset happens after this point, so reset_idx cannot re-sample the gain back
            ctrl.ctrl.K_vel_current[:, 2] = args_cli.k_vel_z
        log(f"K_vel (env0) = {ctrl.ctrl.K_vel_current[0].tolist()}")
        mass = ctrl.mass
        hover_thrust = (mass * 9.81).mean().item()
        log(f"mass_kg={mass.mean().item():.4f} hover_thrust_N={hover_thrust:.3f} "
            f"alloc=\n{to_torch(robot.allocation_matrix).cpu().numpy()}")

        schedule = build_schedule(args_cli)
        cmd_buf = torch.zeros(N, 4, device=dev)
        rows_t, rows = [], {k: [] for k in ("pos", "vel", "yaw_rate", "tilt", "thrust", "cmd")}
        seg_bounds = []
        k = 0
        act = next(iter(robot.actuators.values()))
        t_rng = getattr(act.cfg, "thrust_range", (0.0, float("inf")))
        des_min, des_max, sat_steps = float("inf"), -float("inf"), 0  # desired per-motor thrust vs thruster range
        t_loop = time.perf_counter()
        for name, dur, cmd, _, _ in schedule:
            n_steps = int(round(dur / args_cli.dt))
            seg_bounds.append((name, k, k + n_steps))
            cmd_buf[:] = torch.tensor(cmd, device=dev, dtype=torch.float32)
            for _ in range(n_steps):
                ctrl.apply(cmd_buf)
                des = ctrl.last_thrust
                des_min = min(des_min, des.min().item())
                des_max = max(des_max, des.max().item())
                sat_steps += int(((des < t_rng[0] - 1e-6) | (des > t_rng[1] + 1e-6)).any().item())
                robot.write_data_to_sim()
                sim.step(render=False)
                robot.update(args_cli.dt)
                s = vehicle_frame_state(robot)
                rows_t.append(k * args_cli.dt)
                rows["pos"].append(s["pos_w"].clone())
                rows["vel"].append(s["vel_v"].clone())
                rows["yaw_rate"].append(s["yaw_rate"].clone())
                rows["tilt"].append(s["tilt"].clone())
                rows["thrust"].append(to_torch(robot.data.applied_thrust).clone())
                rows["cmd"].append(cmd_buf.clone())
                k += 1
            log(f"segment {name} done ({dur:.0f} s)")
        wall = time.perf_counter() - t_loop
        log(f"steps={k} wall_s={wall:.2f} per_step_ms={wall / k * 1e3:.3f} (incl. logging)")

        t = torch.tensor(rows_t, device=dev)
        P = torch.stack(rows["pos"])  # (T, E, 3)
        V = torch.stack(rows["vel"])  # (T, E, 3)
        YR = torch.stack(rows["yaw_rate"])  # (T, E)
        TL = torch.stack(rows["tilt"])  # (T, E)
        TH_ = torch.stack(rows["thrust"])  # (T, E, nthr)
        C = torch.stack(rows["cmd"])  # (T, E, 4)

        results, ok = {}, True
        finite = bool(torch.isfinite(P).all() and torch.isfinite(V).all())
        min_alt = P[:, :, 2].min().item()  # world z; spawn height 3 m
        ok &= finite and min_alt > TH["min_alt_m"]
        results["finite"] = finite
        results["min_alt_m"] = round(min_alt, 3)
        results["k_vel_env0"] = [round(v, 4) for v in ctrl.ctrl.K_vel_current[0].tolist()]
        results["desired_thrust_min_max_N"] = [round(des_min, 3), round(des_max, 3)]
        results["thruster_range_N"] = list(t_rng)
        results["saturated_step_frac"] = round(sat_steps / max(k, 1), 4)  # steps where any env/motor is outside the range
        log(f"desired thrust min/max = {des_min:.3f}/{des_max:.3f} N (range {t_rng}), saturated steps = {sat_steps}/{k}")

        for (name, a, b), (_, _, cmd, ch, kind) in zip(seg_bounds, schedule):
            ts = t[a:b]
            if kind == "hover":
                last = ts >= ts[-1] - 2.0
                p = P[a:b][last]
                drift = (p[-1] - p[0]).norm(dim=-1)  # (E,)
                tilt = TL[a:b][last].max(0).values * 180.0 / math.pi
                vel_rms = V[a:b][last].norm(dim=-1).pow(2).mean(0).sqrt()
                r = dict(pos_drift_m_max=drift.max().item(), tilt_deg_max=tilt.max().item(),
                         vel_rms_mps_max=vel_rms.max().item(),
                         thrust_N_mean=TH_[a:b][last].sum(-1).mean().item())
                seg_ok = r["pos_drift_m_max"] < TH["hover_pos_drift_m"] and r["tilt_deg_max"] < TH["hover_tilt_deg"]
            else:
                y = YR[a:b] if ch == 3 else V[a:b][:, :, ch]
                y0 = (YR[a - 1] if ch == 3 else V[a - 1][:, ch]) if a > 0 else torch.zeros(N, device=dev)
                ss_err, rise, over = step_metrics(ts, y, float(cmd[ch]), y0)
                others = [c for c in (0, 1, 2) if c != ch]
                cross = V[a:b][ts >= ts[-1] - 1.0][:, :, others].abs().max().item()
                r = dict(cmd=cmd[ch], ss_err_max=ss_err.max().item(), rise_s_max=rise.max().item(),
                         overshoot_max=over.max().item(), cross_axis_vel_max=cross)
                lim = TH["yaw_ss_err"] if ch == 3 else TH["vel_ss_err"]
                if ch == 3:
                    rise_lim = torch.full_like(rise, TH["yaw_rise_s"])
                else:
                    k_axis = ctrl.ctrl.K_vel_current[:, ch].to(rise.device)  # (E,) gain used by each env
                    rise_lim = TH["vel_rise_factor"] * math.log(10.0) / k_axis
                r["rise_lim_s_min"] = rise_lim.min().item()
                r["rise_ratio_max"] = (rise / rise_lim).max().item()  # < 1 means within bound
                seg_ok = (r["ss_err_max"] < lim and r["rise_ratio_max"] < 1.0
                          and r["overshoot_max"] < TH["vel_overshoot"])
            r = {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in r.items()}
            r["pass"] = bool(seg_ok)
            ok &= seg_ok
            results[name] = r
            log(f"{name}: {r}")

        os.makedirs(args_cli.out_dir, exist_ok=True)
        summary = dict(result="PASS" if ok else "FAIL", thresholds=TH, args=vars(args_cli),
                       mass_kg=mass.mean().item(), hover_thrust_N=hover_thrust,
                       gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                       per_step_ms_incl_logging=wall / k * 1e3, segments=results)
        with open(os.path.join(args_cli.out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2, default=str)
        hdr = "t,x,y,z,v_fwd,v_lat,v_up,yaw_rate,tilt_deg,thrust_sum,cmd_fwd,cmd_lat,cmd_up,cmd_yaw\n"
        with open(os.path.join(args_cli.out_dir, "timeseries_env0.csv"), "w") as f:
            f.write(hdr)
            for i in range(len(rows_t)):
                vals = [t[i].item(), *P[i, 0].tolist(), *V[i, 0].tolist(), YR[i, 0].item(),
                        TL[i, 0].item() * 180 / math.pi, TH_[i, 0].sum().item(), *C[i, 0].tolist()]
                f.write(",".join(f"{v:.5f}" for v in vals) + "\n")
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            tt = t.cpu().numpy()
            fig, ax = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
            labels = ["v_fwd [m/s]", "v_lat [m/s]", "v_up [m/s]"]
            for j in range(3):
                ax[0 if j < 2 else 1].plot(tt, V[:, 0, j].cpu().numpy(), label=labels[j])
                ax[0 if j < 2 else 1].plot(tt, C[:, 0, j].cpu().numpy(), "--", label="cmd " + labels[j])
            ax[2].plot(tt, YR[:, 0].cpu().numpy(), label="yaw rate [rad/s]")
            ax[2].plot(tt, C[:, 0, 3].cpu().numpy(), "--", label="cmd yaw rate")
            ax[3].plot(tt, P[:, 0, 2].cpu().numpy(), label="z [m]")
            ax[3].plot(tt, (TL[:, 0] * 180 / math.pi).cpu().numpy(), label="tilt [deg]")
            for a_ in ax:
                a_.legend(loc="upper right", fontsize=8)
                a_.grid(alpha=0.3)
                for _, s0, _ in seg_bounds:
                    a_.axvline(s0 * args_cli.dt, color="k", alpha=0.15)
            ax[-1].set_xlabel("t [s]")
            fig.tight_layout()
            fig.savefig(os.path.join(args_cli.out_dir, "v2_response_env0.png"), dpi=110)
        except Exception as e:  # plotting is optional
            log(f"plot skipped: {e}")

        log(f"out_dir={args_cli.out_dir}")
        log(f"RESULT={summary['result']}")
        # exit inside the launch_simulation block: it keeps this status when closing Kit
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
