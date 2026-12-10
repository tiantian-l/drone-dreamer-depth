"""V5: minimal closed loop + throughput.

N envs, each with K static box obstacles (colliders, also seen by the depth camera), one quadrotor with the
Lee velocity controller, a 64x96 depth camera and a contact sensor. A random policy acts at 10 Hz
(decimation 10 at dt = 0.01 s) with the thesis action space:
    a in [-1, 1]^3 -> v_fwd = (a0 + 1) [0, 2] m/s, v_up = a1 [m/s], yaw_rate = a2 [rad/s]
Observation per step (kept on GPU): depth (N, 1, 64, 96) normalised by max range + 16-d state
(velocity in vehicle frame 3, body rates 3, projected gravity 3, last action 3, goal vector in vehicle frame 3,
altitude 1) -- a stand-in for the real NavVecEnv observation, only to include its cost.
Episodes end on collision (contact force > 1 N), leaving the box, reaching the goal or a 30 s timeout;
those envs are reset in place (teleport, thruster and controller reset).

Checks: no NaN/inf in observations; every reset puts the drone back at its spawn pose with zero velocity;
at least one collision-terminated episode (the random policy should crash).
Reports: env-steps/s (policy steps), physics steps/s, time split, GPU memory. Writes summary.json.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="V5: minimal closed loop + throughput.")
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--num_obstacles", type=int, default=10)
parser.add_argument("--dt", type=float, default=0.01)
parser.add_argument("--decimation", type=int, default=10)
parser.add_argument("--warmup_steps", type=int, default=20)
parser.add_argument("--policy_steps", type=int, default=300)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--profile", type=int, default=0, help="1: time each physics sub-step part (adds syncs, slows the loop; not for throughput numbers)")
parser.add_argument("--out_dir", type=str, default=os.path.join(REPO, "outputs", "verify", "v5", time.strftime("%Y%m%d_%H%M%S")))
add_launcher_args(parser)
args_cli = parser.parse_args()

import torch  # noqa: E402

from isaaclab_physx.physics import PhysxCfg  # noqa: E402

from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402

SPAWN = (0.0, 0.0, 2.0)
GOAL = (20.0, 0.0, 2.0)
BOX = dict(x=(-2.0, 22.0), y=(-8.0, 8.0), z=(0.3, 6.0))
EPISODE_S = 30.0


def log(msg):
    print(f"[V5] {msg}", flush=True)


def gpu_mem_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.split()
        return int(out[0])
    except Exception:
        return -1


def main():
    torch.manual_seed(args_cli.seed)
    mem0 = gpu_mem_mib()
    sim_cfg = SimulationCfg(dt=args_cli.dt, device=args_cli.device, physics=PhysxCfg(), use_newton_actuators=False)
    with launch_simulation(sim_cfg, args_cli):
        import isaaclab.sim as sim_utils
        import isaaclab.sim.utils.prims as prim_utils
        import isaaclab.utils.math as math_utils
        from isaaclab.sensors import ContactSensor, ContactSensorCfg
        from isaaclab.sensors.ray_caster import MultiMeshRayCasterCamera

        from drone_dreamer_depth.sim.isaaclab.depth_camera import DepthCameraSpec, make_depth_camera_cfg
        from drone_dreamer_depth.sim.isaaclab.quadrotor import (
            VelocityCommandController,
            make_quadrotor_cfg,
            reset_quadrotor,
            to_torch,
            vehicle_frame_state,
        )
        from isaaclab_contrib.assets import Multirotor

        sim = SimulationContext(sim_cfg)
        dev = sim.device
        N, K = args_cli.num_envs, args_cli.num_obstacles
        t_setup = time.perf_counter()
        spacing = 30.0
        side = math.ceil(math.sqrt(N))
        origins = torch.tensor([[(i % side) * spacing, (i // side) * spacing, 0.0] for i in range(N)], device=dev)
        collider = [sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True)]
        gen = torch.Generator().manual_seed(args_cli.seed)
        for i in range(N):
            prim_utils.create_prim(f"/World/Env_{i}", "Xform", translation=tuple(origins[i].tolist()))
            prim_utils.create_prim(f"/World/Env_{i}/Obstacles", "Xform")
            for k in range(K):
                size = (0.5 + torch.rand(3, generator=gen)).tolist()
                pos = [3.0 + 15.0 * torch.rand(1, generator=gen).item(),
                       -6.0 + 12.0 * torch.rand(1, generator=gen).item(),
                       0.5 + 3.5 * torch.rand(1, generator=gen).item()]
                cfg = sim_utils.CuboidCfg(size=tuple(size), collision_props=collider)
                cfg.func(f"/World/Env_{i}/Obstacles/box_{k}", cfg, translation=tuple(pos))
        robot = Multirotor(make_quadrotor_cfg("/World/Env_[^/]*/Robot", sim_dt=args_cli.dt, init_pos=SPAWN))
        contact = ContactSensor(ContactSensorCfg(prim_path="/World/Env_[^/]*/Robot/[^/]*", update_period=0.0, history_length=1))
        spec = DepthCameraSpec()
        cam = MultiMeshRayCasterCamera(make_depth_camera_cfg(
            "/World/Env_[^/]*/Robot/base_link", targets=[("/World/Env_[^/]*/Obstacles", False)], spec=spec))
        sim.reset()
        robot.update(args_cli.dt)
        ctrl = VelocityCommandController(robot, N, dev)
        all_ids = torch.arange(N, device=dev)
        spawn_w = origins + torch.tensor(SPAWN, device=dev)
        reset_quadrotor(robot, ctrl, all_ids, spawn_w)
        robot.update(args_cli.dt)
        t_setup = time.perf_counter() - t_setup
        mem_after_setup = gpu_mem_mib()
        log(f"device={dev} num_envs={N} obstacles/env={K} setup_s={t_setup:.1f} gpu_mem_MiB={mem_after_setup} (before launch {mem0})")

        goal_w = origins + torch.tensor(GOAL, device=dev)
        lo = torch.tensor([BOX["x"][0], BOX["y"][0], BOX["z"][0]], device=dev)
        hi = torch.tensor([BOX["x"][1], BOX["y"][1], BOX["z"][1]], device=dev)
        max_ep = int(EPISODE_S / (args_cli.dt * args_cli.decimation))
        ep_len = torch.zeros(N, dtype=torch.long, device=dev)
        last_action = torch.zeros(N, 3, device=dev)
        cmd = torch.zeros(N, 4, device=dev)
        obs_state = torch.zeros(N, 16, device=dev)
        obs_depth = torch.zeros(N, 1, spec.height, spec.width, device=dev)
        just_reset = torch.zeros(N, dtype=torch.bool, device=dev)
        stats = dict(collision=0, out_of_box=0, goal=0, timeout=0, nonfinite_obs=0, reset_pose_err_max=0.0,
                     reset_vel_max=0.0, resets_checked=0)
        tm = dict(physics=0.0, camera=0.0, obs=0.0, reset=0.0)
        sub = dict(ctrl_apply=0.0, write_data=0.0, sim_step=0.0, robot_update=0.0, contact_update=0.0)
        exit_axis = dict(x_lo=0, x_hi=0, y=0, z_lo=0, z_hi=0)
        done_len, done_z, done_tilt = [], [], []
        grav_w = torch.tensor([0.0, 0.0, -1.0], device=dev).expand(N, 3)

        def sync():
            torch.cuda.synchronize()
            return time.perf_counter()

        def policy_step(timed: bool):
            nonlocal last_action
            a = torch.rand(N, 3, device=dev) * 2 - 1
            cmd[:, 0] = a[:, 0] + 1.0
            cmd[:, 1] = 0.0
            cmd[:, 2] = a[:, 1]
            cmd[:, 3] = a[:, 2]
            t0 = sync()
            hit = torch.zeros(N, dtype=torch.bool, device=dev)
            prof = timed and bool(args_cli.profile)
            for _ in range(args_cli.decimation):
                if prof:
                    s0 = sync(); ctrl.apply(cmd)
                    s1 = sync(); robot.write_data_to_sim()
                    s2 = sync(); sim.step(render=False)
                    s3 = sync(); robot.update(args_cli.dt)
                    s4 = sync(); contact.update(args_cli.dt)
                    hit |= to_torch(contact.data.net_forces_w).norm(dim=-1).max(dim=1).values > 1.0
                    s5 = sync()
                    for kk, dv in zip(sub, (s1 - s0, s2 - s1, s3 - s2, s4 - s3, s5 - s4)):
                        sub[kk] += dv
                    continue
                ctrl.apply(cmd)
                robot.write_data_to_sim()
                sim.step(render=False)
                robot.update(args_cli.dt)
                contact.update(args_cli.dt)
                hit |= to_torch(contact.data.net_forces_w).norm(dim=-1).max(dim=1).values > 1.0
            t1 = sync()
            cam.update(args_cli.dt * args_cli.decimation)
            t2 = sync()
            # observation
            st = vehicle_frame_state(robot)
            quat_w = to_torch(robot.data.root_quat_w)
            yaw_q = math_utils.quat_from_euler_xyz(torch.zeros_like(st["yaw"]), torch.zeros_like(st["yaw"]), st["yaw"])
            goal_v = math_utils.quat_apply_inverse(yaw_q, goal_w - st["pos_w"])
            obs_state[:, 0:3] = st["vel_v"]
            obs_state[:, 3:6] = to_torch(robot.data.root_ang_vel_b)
            obs_state[:, 6:9] = math_utils.quat_apply_inverse(quat_w, grav_w)
            obs_state[:, 9:12] = a
            obs_state[:, 12:15] = goal_v
            obs_state[:, 15] = st["pos_w"][:, 2] - origins[:, 2]
            d = to_torch(cam.data.output["distance_to_image_plane"])[..., 0]
            obs_depth[:, 0] = d / spec.max_distance_m
            last_action = a
            bad = ~(torch.isfinite(obs_state).all(1) & torch.isfinite(obs_depth).flatten(1).all(1))
            t3 = sync()
            # terminations (ignore contacts in the first step after a reset: stale forces)
            ep_len.add_(1)
            p_local = st["pos_w"] - origins
            out = ((p_local < lo) | (p_local > hi)).any(1)
            goal = goal_v.norm(dim=1) < 1.0
            coll = hit & ~just_reset
            timeout = ep_len >= max_ep
            done = coll | out | goal | timeout | bad
            stats["collision"] += int(coll.sum())
            stats["out_of_box"] += int((out & ~coll).sum())
            stats["goal"] += int((goal & ~coll & ~out).sum())
            stats["timeout"] += int((timeout & ~coll & ~out & ~goal).sum())
            stats["nonfinite_obs"] += int(bad.sum())
            oob = out & ~coll
            exit_axis["x_lo"] += int((oob & (p_local[:, 0] < lo[0])).sum())
            exit_axis["x_hi"] += int((oob & (p_local[:, 0] > hi[0])).sum())
            exit_axis["y"] += int((oob & ((p_local[:, 1] < lo[1]) | (p_local[:, 1] > hi[1]))).sum())
            exit_axis["z_lo"] += int((oob & (p_local[:, 2] < lo[2])).sum())
            exit_axis["z_hi"] += int((oob & (p_local[:, 2] > hi[2])).sum())
            done_len.append(ep_len[done].float().cpu())
            done_z.append(p_local[done, 2].cpu())
            done_tilt.append(st["tilt"][done].cpu())
            ids = torch.nonzero(done).flatten()
            reset_quadrotor(robot, ctrl, ids, spawn_w[ids])
            if ids.numel():
                contact.reset(ids)
                ep_len[ids] = 0
            just_reset.zero_()
            just_reset[ids] = True
            t4 = sync()
            if timed:
                tm["physics"] += t1 - t0
                tm["camera"] += t2 - t1
                tm["obs"] += t3 - t2
                tm["reset"] += t4 - t3
            return ids

        def check_resets(ids):
            if ids.numel() == 0:
                return
            robot.update(0.0)
            p = to_torch(robot.data.root_pos_w)[ids]
            v = to_torch(robot.data.root_lin_vel_w)[ids]
            stats["reset_pose_err_max"] = max(stats["reset_pose_err_max"], (p - spawn_w[ids]).norm(dim=1).max().item())
            stats["reset_vel_max"] = max(stats["reset_vel_max"], v.norm(dim=1).max().item())
            stats["resets_checked"] += int(ids.numel())

        for _ in range(args_cli.warmup_steps):
            check_resets(policy_step(timed=False))
        t_start = time.perf_counter()
        for _ in range(args_cli.policy_steps):
            policy_step(timed=True)
        wall = time.perf_counter() - t_start
        # a few more steps just to verify reset correctness (not timed)
        for _ in range(20):
            check_resets(policy_step(timed=False))
        mem_peak = gpu_mem_mib()

        env_steps = N * args_cli.policy_steps
        res = dict(
            num_envs=N, obstacles_per_env=K, setup_s=round(t_setup, 1),
            env_steps_per_s=round(env_steps / wall, 1),
            physics_steps_per_s=round(env_steps * args_cli.decimation / wall, 1),
            policy_step_ms=round(wall / args_cli.policy_steps * 1e3, 2),
            split_ms_per_policy_step={k: round(v / args_cli.policy_steps * 1e3, 2) for k, v in tm.items()},
            gpu_mem_MiB=dict(before_launch=mem0, after_setup=mem_after_setup, end=mem_peak),
            episodes=dict(stats),
            out_of_box_by_axis=exit_axis,
        )
        L = torch.cat(done_len) if done_len else torch.zeros(1)
        Z = torch.cat(done_z) if done_z else torch.zeros(1)
        T = torch.cat(done_tilt) if done_tilt else torch.zeros(1)
        res["episode_len_steps_at_done"] = dict(mean=round(L.mean().item(), 1), min=int(L.min()), max=int(L.max()))
        res["z_at_done_min_mean_max"] = [round(Z.min().item(), 2), round(Z.mean().item(), 2), round(Z.max().item(), 2)]
        res["tilt_deg_at_done_mean_max"] = [round(math.degrees(T.mean().item()), 1), round(math.degrees(T.max().item()), 1)]
        if args_cli.profile:
            res["physics_substep_ms"] = {k: round(v / (args_cli.policy_steps * args_cli.decimation) * 1e3, 3) for k, v in sub.items()}
        ok = (stats["nonfinite_obs"] == 0 and stats["collision"] > 0 and stats["resets_checked"] > 0
              and stats["reset_pose_err_max"] < 0.05 and stats["reset_vel_max"] < 0.05)
        for k, v in res.items():
            log(f"{k} = {v}")
        os.makedirs(args_cli.out_dir, exist_ok=True)
        with open(os.path.join(args_cli.out_dir, f"summary_n{N}.json"), "w") as fh:
            json.dump(dict(result="PASS" if ok else "FAIL", metrics=res, args=vars(args_cli),
                           gpu=torch.cuda.get_device_name(0), camera=spec.__dict__), fh, indent=2, default=str)
        log(f"out_dir={args_cli.out_dir}")
        log(f"RESULT={'PASS' if ok else 'FAIL'}")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
