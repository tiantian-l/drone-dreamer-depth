"""V3: forward depth camera (Warp multi-mesh ray casting) on the hovering quadrotor.

Per env (env-local frame, drone hovering at (0, 0, 2) with yaw 0):
  * Wall: 0.2 m thick, 30 x 30 m, front face at x = D_i (D_i = 3.0 + 0.5 * (i % 8)).
    Every 4th env puts the wall behind the drone instead (x = -10) -> forward view must be empty.
  * Marker: 0.4 m kinematic cube (rigid body, transforms tracked). After the hover has settled it is placed
    relative to the *measured* camera position: front face X_i = (D_i or 4.0) - 1.2 ahead, 0.4 m left,
    0.3 m up, i.e. upper-left in the image (about 10-15 deg off-axis).

Checks (after a 3 s hover):
  C1 wall: distance_to_image_plane equals (wall_x - camera_x) on all wall pixels  (fronto-parallel plane)
  C2 intrinsics: distance_to_camera / distance_to_image_plane equals the per-pixel ray norm from K
  C3 orientation + projection: marker pixels' centroid matches the pinhole projection of its front face;
     it must lie in the upper-left quadrant (row 0 = top, column 0 = left)
  C4 empty view: no-wall envs read max_distance everywhere except the marker
  C5 moving obstacle: move the marker 1.0 m towards the drone -> its depth drops by 1.0 m
  C6 cost: camera update time per step at this num_envs (and per 1000 images)

Writes summary.json and depth_env*.png to --out_dir.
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

parser = argparse.ArgumentParser(description="V3: depth camera check.")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--dt", type=float, default=0.01)
parser.add_argument("--width", type=int, default=96)
parser.add_argument("--height", type=int, default=64)
parser.add_argument("--timing_steps", type=int, default=200)
parser.add_argument("--out_dir", type=str, default=os.path.join(REPO, "outputs", "verify", "v3", time.strftime("%Y%m%d_%H%M%S")))
add_launcher_args(parser)
args_cli = parser.parse_args()

import torch  # noqa: E402

from isaaclab_physx.physics import PhysxCfg  # noqa: E402

from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402

TH = dict(
    wall_depth_err_m=0.03,  # C1, max abs error over wall pixels
    ray_norm_rel_err=1e-3,  # C2
    marker_centroid_px=1.5,  # C3
    marker_depth_err_m=0.05,  # C3 (front face, nearest pixel)
    moved_depth_err_m=0.05,  # C5
)
CAM_HEIGHT_ABOVE_BASE = 0.04
SPAWN_Z = 2.0
MARKER = 0.4


def log(msg):
    print(f"[V3] {msg}", flush=True)


def main():
    sim_cfg = SimulationCfg(dt=args_cli.dt, device=args_cli.device, physics=PhysxCfg(), use_newton_actuators=False)
    with launch_simulation(sim_cfg, args_cli):
        import isaaclab.sim as sim_utils
        import isaaclab.sim.utils.prims as prim_utils
        from isaaclab.assets import RigidObject, RigidObjectCfg
        from isaaclab.sensors.ray_caster import MultiMeshRayCasterCamera

        from drone_dreamer_depth.sim.isaaclab.depth_camera import DepthCameraSpec, make_depth_camera_cfg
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
        spacing = 40.0  # walls are 30 m wide: keep envs apart (each camera only sees its own env anyway)
        side = math.ceil(math.sqrt(N))
        origins = torch.tensor([[(i % side) * spacing, (i // side) * spacing, 0.0] for i in range(N)], device=dev)
        has_wall = torch.tensor([(i % 4) != 3 for i in range(N)], device=dev)
        D = torch.tensor([3.0 + 0.5 * (i % 8) for i in range(N)], device=dev)
        wall_cfg = sim_utils.CuboidCfg(size=(0.2, 30.0, 30.0))
        marker_cfg = sim_utils.CuboidCfg(
            size=(MARKER, MARKER, MARKER),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            mass_props=[sim_utils.MassCfg(mass=1.0)],
        )
        cam_z = SPAWN_Z + CAM_HEIGHT_ABOVE_BASE
        marker_local = torch.zeros(N, 3, device=dev)
        for i in range(N):
            o = origins[i].tolist()
            prim_utils.create_prim(f"/World/Env_{i}", "Xform", translation=tuple(o))
            wx = (D[i].item() + 0.1) if has_wall[i] else -10.0
            wall_cfg.func(f"/World/Env_{i}/Wall", wall_cfg, translation=(wx, 0.0, cam_z))
            marker_local[i] = torch.tensor([0.0, 0.0, -20.0], device=dev)  # parked; placed after the hover
            marker_cfg.func(f"/World/Env_{i}/Marker", marker_cfg, translation=tuple(marker_local[i].tolist()))

        robot = Multirotor(make_quadrotor_cfg("/World/Env_[^/]*/Robot", sim_dt=args_cli.dt, init_pos=(0.0, 0.0, SPAWN_Z),
                                              randomize_thruster=False))
        marker = RigidObject(RigidObjectCfg(prim_path="/World/Env_[^/]*/Marker", spawn=None))
        spec = DepthCameraSpec(width=args_cli.width, height=args_cli.height)
        cam = MultiMeshRayCasterCamera(make_depth_camera_cfg(
            "/World/Env_[^/]*/Robot/base_link",
            targets=[("/World/Env_[^/]*/Wall", False), ("/World/Env_[^/]*/Marker", True)],
            spec=spec, data_types=("distance_to_image_plane", "distance_to_camera"),
        ))

        sim.reset()
        robot.update(args_cli.dt)
        marker.update(args_cli.dt)
        log(f"device={dev} num_envs={N} image={spec.height}x{spec.width} hfov={spec.hfov_deg:.1f} vfov={spec.vfov_deg:.1f}")

        def set_marker(local_xyz):
            pose = torch.zeros(N, 7, device=dev)
            pose[:, :3] = origins + local_xyz
            pose[:, 6] = 1.0  # (x, y, z, w)
            marker.write_root_pose_to_sim_index(root_pose=pose)

        set_marker(marker_local)
        ctrl = VelocityCommandController(robot, N, dev)
        hover = torch.zeros(N, 4, device=dev)

        def step(with_cam=True):
            ctrl.apply(hover)
            robot.write_data_to_sim()
            sim.step(render=False)
            robot.update(args_cli.dt)
            marker.update(args_cli.dt)
            if with_cam:
                cam.update(args_cli.dt)

        for _ in range(300):  # 3 s hover
            step()

        cam_local = to_torch(cam.data.pos_w) - origins
        X_front = torch.where(has_wall, D, torch.full_like(D, 4.0)) - 1.2 - cam_local[:, 0]
        marker_local = torch.stack([cam_local[:, 0] + X_front + MARKER / 2, cam_local[:, 1] + 0.4,
                                    cam_local[:, 2] + 0.3], dim=1)
        set_marker(marker_local)
        for _ in range(5):
            step()
        st = vehicle_frame_state(robot)
        log(f"env0: robot pos (local) {(to_torch(robot.data.root_pos_w)[0] - origins[0]).tolist()}, "
            f"camera pos (local) {cam_local[0].tolist()}")
        log(f"hover: max tilt {st['tilt'].max().item() * 180 / math.pi:.3f} deg, max |yaw| "
            f"{st['yaw'].abs().max().item() * 180 / math.pi:.3f} deg")

        d_ip = to_torch(cam.data.output["distance_to_image_plane"])[..., 0]  # (N, H, W)
        d_cam = to_torch(cam.data.output["distance_to_camera"])[..., 0]
        K = to_torch(cam.data.intrinsic_matrices)  # (N, 3, 3)
        cam_pos = to_torch(cam.data.pos_w)  # (N, 3) world
        H, W = d_ip.shape[1:]
        fx, fy, cx, cy = K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2]
        vv, uu = torch.meshgrid(torch.arange(H, device=dev) + 0.5, torch.arange(W, device=dev) + 0.5, indexing="ij")
        maxd = spec.max_distance_m
        res, ok = {}, True

        # marker pixels: clearly in front of the wall / of max distance
        cam_local = cam_pos - origins
        log(f"K[0] = {K[0].tolist()}")
        wall_depth = torch.where(has_wall, (D + origins[:, 0]) - cam_pos[:, 0], torch.full_like(D, maxd))
        marker_mask = d_ip < (wall_depth - 0.5)[:, None, None]
        bg_mask = ~marker_mask

        # C1 / C4: background depth
        err_bg = (d_ip - wall_depth[:, None, None]).abs().masked_fill(marker_mask, 0.0).flatten(1).max(1).values
        c1 = err_bg[has_wall].max().item()
        c4 = err_bg[~has_wall].max().item() if (~has_wall).any() else 0.0
        res["C1_wall_depth_err_m_max"] = c1
        res["C4_empty_view_err_m_max"] = c4
        ok_c1 = c1 < TH["wall_depth_err_m"] and c4 < 1e-3
        # C2: ray norm
        norm = torch.sqrt(1 + ((uu - cx[:, None, None]) / fx[:, None, None]) ** 2 + ((vv - cy[:, None, None]) / fy[:, None, None]) ** 2)
        valid = (d_ip < maxd - 1e-3) & (d_cam < maxd - 1e-3)
        rel = ((d_cam / d_ip) / norm - 1).abs().masked_fill(~valid, 0.0)
        c2 = rel.max().item()
        res["C2_ray_norm_rel_err_max"] = c2
        ok_c2 = c2 < TH["ray_norm_rel_err"]
        # C3: marker centroid vs projection of its front-face centre (camera frame: X fwd, Y left, Z up)
        front = marker_local.clone()
        front[:, 0] -= MARKER / 2
        rel_p = front - cam_local
        u_pred = cx - fx * rel_p[:, 1] / rel_p[:, 0]
        v_pred = cy - fy * rel_p[:, 2] / rel_p[:, 0]
        mk_depth = d_ip.masked_fill(~marker_mask, 1e9).flatten(1).min(1).values
        # front face only (fronto-parallel -> constant image-plane depth); the bottom and side faces of the
        # cube are also visible and would bias the silhouette centroid towards the image centre
        front_mask = marker_mask & (d_ip < (mk_depth + 0.02)[:, None, None])
        cnt = front_mask.flatten(1).sum(1).clamp(min=1)
        u_c = (uu * front_mask).flatten(1).sum(1) / cnt
        v_c = (vv * front_mask).flatten(1).sum(1) / cnt
        cen_err = torch.sqrt((u_c - u_pred) ** 2 + (v_c - v_pred) ** 2)
        upper_left = (u_c < cx) & (v_c < cy)
        mk_err = (mk_depth - rel_p[:, 0]).abs()
        res["C3_marker_pixels_min"] = int(front_mask.flatten(1).sum(1).min().item())
        res["C3_centroid_err_px_max"] = cen_err.max().item()
        res["C3_all_upper_left"] = bool(upper_left.all())
        res["C3_marker_depth_err_m_max"] = mk_err.max().item()
        res["C3_front_pixels_per_env"] = front_mask.flatten(1).sum(1).tolist()
        res["C3_env0"] = dict(u_pred=u_pred[0].item(), v_pred=v_pred[0].item(), u_c=u_c[0].item(), v_c=v_c[0].item())
        ok_c3 = (res["C3_marker_pixels_min"] > 0 and res["C3_centroid_err_px_max"] < TH["marker_centroid_px"]
                 and res["C3_all_upper_left"] and res["C3_marker_depth_err_m_max"] < TH["marker_depth_err_m"])
        img_before = d_ip.clone()

        # C5: move the marker 1 m towards the drone
        moved = marker_local.clone()
        moved[:, 0] -= 1.0
        set_marker(moved)
        for _ in range(5):
            step()
        d_ip2 = to_torch(cam.data.output["distance_to_image_plane"])[..., 0]
        mask2 = d_ip2 < (wall_depth - 0.5)[:, None, None]
        mk_depth2 = d_ip2.masked_fill(~mask2, 1e9).flatten(1).min(1).values
        drop_err = ((mk_depth - mk_depth2) - 1.0).abs()
        res["C5_moved_depth_drop_err_m_max"] = drop_err.max().item()
        ok_c5 = res["C5_moved_depth_drop_err_m_max"] < TH["moved_depth_err_m"]

        # C6: timing
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args_cli.timing_steps):
            step(with_cam=False)
        torch.cuda.synchronize()
        t_nocam = (time.perf_counter() - t0) / args_cli.timing_steps
        t0 = time.perf_counter()
        for _ in range(args_cli.timing_steps):
            step(with_cam=True)
        torch.cuda.synchronize()
        t_cam = (time.perf_counter() - t0) / args_cli.timing_steps
        res["C6_step_ms_no_cam"] = t_nocam * 1e3
        res["C6_step_ms_with_cam"] = t_cam * 1e3
        res["C6_cam_ms_per_update"] = (t_cam - t_nocam) * 1e3
        res["C6_cam_ms_per_1000_images"] = (t_cam - t_nocam) * 1e3 / N * 1000

        checks = dict(C1_C4=ok_c1, C2=ok_c2, C3=ok_c3, C5=ok_c5)
        ok = all(checks.values())
        res = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}
        for k, v in res.items():
            log(f"{k} = {v}")
        log(f"checks = {checks}")

        os.makedirs(args_cli.out_dir, exist_ok=True)
        with open(os.path.join(args_cli.out_dir, "summary.json"), "w") as f:
            json.dump(dict(result="PASS" if ok else "FAIL", checks=checks, thresholds=TH, metrics=res,
                           camera=spec.__dict__ | dict(hfov_deg=spec.hfov_deg, vfov_deg=spec.vfov_deg),
                           gpu=torch.cuda.get_device_name(0), args=vars(args_cli)), f, indent=2, default=str)
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            show = [0, 3] if N > 3 else [0]
            fig, ax = plt.subplots(len(show), 2, figsize=(9, 3.2 * len(show)), squeeze=False)
            for r, e in enumerate(show):
                for c, (img, title) in enumerate([(img_before[e], "before"), (d_ip2[e], "marker moved -1 m")]):
                    im = ax[r][c].imshow(img.cpu().numpy(), cmap="viridis", vmin=0, vmax=maxd)
                    ax[r][c].set_title(f"env {e} ({'wall' if has_wall[e] else 'no wall'}), {title}", fontsize=9)
                    ax[r][c].plot(u_pred[e].item() - 0.5, v_pred[e].item() - 0.5, "r+")
                    fig.colorbar(im, ax=ax[r][c], fraction=0.035)
            fig.tight_layout()
            fig.savefig(os.path.join(args_cli.out_dir, "depth_examples.png"), dpi=110)
        except Exception as e:
            log(f"plot skipped: {e}")
        log(f"out_dir={args_cli.out_dir}")
        log(f"RESULT={'PASS' if ok else 'FAIL'}")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
