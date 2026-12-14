"""V4: collision detection (PhysX contact sensor on all drone bodies) + consistency with the depth camera.

Four env groups (i % 4), drone starts hovering at (0, 0, 2) env-local:
  g0 "wall":     static wall (collider) with its front face at x = 3; drone flies forward at 1 m/s -> must collide
  g1 "free":     same flight, nothing ahead (a pillar 1.0 m to the side as a near miss) -> no contact
  g2 "mover":    drone hovers; a 1 m kinematic cube approaches from x = 3.5 at 1 m/s -> must collide
  g3 "hover":    drone hovers; the cube passes 3 m to the side -> no contact

Checks:
  K1 every g0/g2 env reports contact (|net force| > threshold on any body), no g1/g3 env ever does
  K2 g0: drone x at first contact within [3 - 0.6, 3.0] (the body's front half-extent is < 0.6 m)
  K3 depth camera agrees: at first contact the camera's min depth is < 0.5 m (g0, g2)
  K4 contact time vs geometry: g0 contact happens after the camera's centre depth drops below 0.6 m
  K5 (--hover_init 1) |spawn height - height after 1 s hover| < 0.05 m for every env
Writes summary.json to --out_dir.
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

parser = argparse.ArgumentParser(description="V4: collision detection check.")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--dt", type=float, default=0.01)
parser.add_argument("--duration", type=float, default=7.0)
parser.add_argument("--force_threshold", type=float, default=1.0, help="[N], same as Isaac Lab's ARL task")
parser.add_argument("--hover_init", type=int, default=1, help="1: start thrusters at hover thrust after reset (K5)")
parser.add_argument("--out_dir", type=str, default=os.path.join(REPO, "outputs", "verify", "v4", time.strftime("%Y%m%d_%H%M%S")))
add_launcher_args(parser)
args_cli = parser.parse_args()

import torch  # noqa: E402

from isaaclab_physx.physics import PhysxCfg  # noqa: E402

from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402

SPAWN_Z = 2.0
WALL_X = 3.0
MOVER = 1.0


def log(msg):
    print(f"[V4] {msg}", flush=True)


def main():
    sim_cfg = SimulationCfg(dt=args_cli.dt, device=args_cli.device, physics=PhysxCfg(), use_newton_actuators=False)
    with launch_simulation(sim_cfg, args_cli):
        import isaaclab.sim as sim_utils
        import isaaclab.sim.utils.prims as prim_utils
        from isaaclab.assets import RigidObject, RigidObjectCfg
        from isaaclab.sensors import ContactSensor, ContactSensorCfg
        from isaaclab.sensors.ray_caster import MultiMeshRayCasterCamera

        from drone_dreamer_depth.sim.isaaclab.depth_camera import DepthCameraSpec, make_depth_camera_cfg
        from drone_dreamer_depth.sim.isaaclab.quadrotor import (
            VelocityCommandController,
            make_quadrotor_cfg,
            reset_quadrotor,
            to_torch,
        )
        from isaaclab_contrib.assets import Multirotor

        sim = SimulationContext(sim_cfg)
        dev = sim.device
        N = args_cli.num_envs
        g = torch.arange(N, device=dev) % 4
        spacing = 20.0
        side = math.ceil(math.sqrt(N))
        origins = torch.tensor([[(i % side) * spacing, (i // side) * spacing, 0.0] for i in range(N)], device=dev)
        collider = [sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True)]
        wall_cfg = sim_utils.CuboidCfg(size=(0.2, 6.0, 6.0), collision_props=collider)
        pillar_cfg = sim_utils.CuboidCfg(size=(0.2, 0.2, 6.0), collision_props=collider)
        mover_cfg = sim_utils.CuboidCfg(
            size=(MOVER, MOVER, MOVER),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            mass_props=[sim_utils.MassCfg(mass=1.0)],
            collision_props=collider,
        )
        for i in range(N):
            prim_utils.create_prim(f"/World/Env_{i}", "Xform", translation=tuple(origins[i].tolist()))
            gi = int(g[i])
            # every env gets one wall + one pillar + one mover (same mesh layout for the ray caster)
            wall_pos = (WALL_X + 0.1, 0.0, SPAWN_Z) if gi == 0 else (-8.0, 0.0, SPAWN_Z)
            wall_cfg.func(f"/World/Env_{i}/Wall", wall_cfg, translation=wall_pos)
            pillar_cfg.func(f"/World/Env_{i}/Pillar", pillar_cfg, translation=(WALL_X, 1.0 + 0.1, SPAWN_Z))
            mover_cfg.func(f"/World/Env_{i}/Mover", mover_cfg, translation=(0.0, 0.0, -20.0))

        robot = Multirotor(make_quadrotor_cfg("/World/Env_[^/]*/Robot", sim_dt=args_cli.dt, init_pos=(0.0, 0.0, SPAWN_Z),
                                              randomize_thruster=False))
        mover = RigidObject(RigidObjectCfg(prim_path="/World/Env_[^/]*/Mover", spawn=None))
        contact = ContactSensor(ContactSensorCfg(prim_path="/World/Env_[^/]*/Robot/[^/]*", update_period=0.0, history_length=1))
        cam = MultiMeshRayCasterCamera(make_depth_camera_cfg(
            "/World/Env_[^/]*/Robot/base_link",
            targets=[("/World/Env_[^/]*/Wall", False), ("/World/Env_[^/]*/Pillar", False), ("/World/Env_[^/]*/Mover", True)],
            spec=DepthCameraSpec(),
        ))
        sim.reset()
        robot.update(args_cli.dt)
        log(f"device={dev} num_envs={N} contact bodies={getattr(contact, 'num_sensors', '?')}")

        ctrl = VelocityCommandController(robot, N, dev)
        # V3 found the drone hovering at ~1.22 m although spawned at 2.0 m. Record the height right after
        # sim.reset(), then teleport every drone back to the spawn pose before control starts.
        z_after_sim_reset = (to_torch(robot.data.root_pos_w)[:, 2] - origins[:, 2]).clone()
        spawn = origins + torch.tensor([0.0, 0.0, SPAWN_Z], device=dev)
        reset_quadrotor(robot, ctrl, torch.arange(N, device=dev), spawn, hover_init=bool(args_cli.hover_init))
        robot.update(args_cli.dt)
        cmd = torch.zeros(N, 4, device=dev)
        fly = (g == 0) | (g == 1)
        # mover path (env-local): g2 head-on from x = 3.5 + 0.5 at 1 m/s, others 3 m to the side
        mover_y = torch.where(g == 2, torch.zeros(N, device=dev), torch.full((N,), 3.0, device=dev))
        mover_z = torch.full((N,), SPAWN_Z, device=dev)

        def mover_pose(t):
            x = (3.5 + MOVER / 2) - 1.0 * t
            pose = torch.zeros(N, 7, device=dev)
            pose[:, 0] = origins[:, 0] + x
            pose[:, 1] = origins[:, 1] + mover_y
            pose[:, 2] = origins[:, 2] + mover_z
            pose[:, 6] = 1.0
            return pose

        first_t = torch.full((N,), float("nan"), device=dev)
        x_at = torch.full((N,), float("nan"), device=dev)
        min_depth_at = torch.full((N,), float("nan"), device=dev)
        t_center_below = torch.full((N,), float("nan"), device=dev)
        hover_steps = 100  # 1 s settle before anything moves
        steps = int(args_cli.duration / args_cli.dt) + hover_steps
        z_trace = {}
        for k in range(steps):
            t = (k - hover_steps) * args_cli.dt
            if k in (0, 5, 10, 20, 50, 100):
                z_trace[f"{k * args_cli.dt:.2f}s"] = round((to_torch(robot.data.root_pos_w)[0, 2] - origins[0, 2]).item(), 3)
            if k == hover_steps:  # put the mover at the drone's actual hover height
                mover_z[:] = to_torch(robot.data.root_pos_w)[:, 2] - origins[:, 2]
            cmd.zero_()
            if t >= 0:
                cmd[fly, 0] = 1.0
                # kinematic body: pose only (PhysX rejects velocity writes on kinematic actors; V3 did the same)
                mover.write_root_pose_to_sim_index(root_pose=mover_pose(t))
            else:
                mover.write_root_pose_to_sim_index(root_pose=mover_pose(0.0))
            ctrl.apply(cmd)
            robot.write_data_to_sim()
            sim.step(render=False)
            robot.update(args_cli.dt)
            mover.update(args_cli.dt)
            contact.update(args_cli.dt)
            cam.update(args_cli.dt)

            f = to_torch(contact.data.net_forces_w)  # (N, B, 3)
            hit = f.norm(dim=-1).max(dim=1).values > args_cli.force_threshold
            if k == 0:  # decisions.md: ignore contacts on the first step after a reset (residual forces)
                hit[:] = False
            depth = to_torch(cam.data.output["distance_to_image_plane"])[..., 0]
            H, W = depth.shape[1:]
            center = depth[:, H // 2 - 1:H // 2 + 1, W // 2 - 1:W // 2 + 1].mean(dim=(1, 2))
            new_below = torch.isnan(t_center_below) & (center < 0.6) & (t >= 0)
            t_center_below[new_below] = t
            new = hit & torch.isnan(first_t)
            if new.any():
                first_t[new] = t
                x_at[new] = (to_torch(robot.data.root_pos_w)[:, 0] - origins[:, 0])[new]
                min_depth_at[new] = depth.flatten(1).min(1).values[new]

        expect = (g == 0) | (g == 2)
        detected = ~torch.isnan(first_t)
        res = {}
        res["K1_missed_envs"] = torch.nonzero(expect & ~detected).flatten().tolist()
        res["K1_false_positive_envs"] = torch.nonzero(~expect & detected).flatten().tolist()
        res["K1_false_positive_first_t"] = first_t[~expect & detected].tolist()
        g0 = (g == 0) & detected
        res["K2_g0_x_at_contact"] = [round(v, 3) for v in x_at[g0].tolist()]
        res["K2_g0_t_contact_s"] = [round(v, 2) for v in first_t[g0].tolist()]
        res["K3_min_depth_at_contact"] = [round(v, 3) for v in min_depth_at[expect & detected].tolist()]
        res["K4_g0_t_center_below_0p6"] = [round(v, 2) for v in t_center_below[g0].tolist()]
        g2 = (g == 2) & detected
        res["z_after_sim_reset_min_max"] = [round(z_after_sim_reset.min().item(), 3), round(z_after_sim_reset.max().item(), 3)]
        res["env0_z_trace_first_1s"] = z_trace
        res["hover_z_after_1s_min_max"] = [round(mover_z.min().item(), 3), round(mover_z.max().item(), 3)]
        res["g2_t_contact_s"] = [round(v, 2) for v in first_t[g2].tolist()]

        k1 = len(res["K1_missed_envs"]) == 0 and len(res["K1_false_positive_envs"]) == 0
        k2 = bool(g0.any()) and all(WALL_X - 0.6 <= v <= WALL_X for v in x_at[g0].tolist())
        k3 = bool((min_depth_at[expect & detected] < 0.5).all()) if (expect & detected).any() else False
        k4 = bool((t_center_below[g0] <= first_t[g0]).all()) if g0.any() else False
        # K5: with hover_init the drone holds its spawn height during the 1 s settle (all envs)
        sink = SPAWN_Z - mover_z
        res["K5_sink_after_1s_max"] = round(sink.abs().max().item(), 4)
        checks = dict(K1=k1, K2=k2, K3=k3, K4=k4)
        if args_cli.hover_init:
            checks["K5"] = bool(sink.abs().max().item() < 0.05)
        ok = all(checks.values())
        for kk, v in res.items():
            log(f"{kk} = {v}")
        log(f"checks = {checks}")
        os.makedirs(args_cli.out_dir, exist_ok=True)
        with open(os.path.join(args_cli.out_dir, "summary.json"), "w") as fh:
            json.dump(dict(result="PASS" if ok else "FAIL", checks=checks, metrics=res, args=vars(args_cli),
                           gpu=torch.cuda.get_device_name(0)), fh, indent=2, default=str)
        log(f"out_dir={args_cli.out_dir}")
        log(f"RESULT={'PASS' if ok else 'FAIL'}")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
