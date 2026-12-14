"""Isaac Lab physics backend for NavVecEnv (see envs/nav_vec_env.py for the interface).

Scene per env (same building blocks as V5, scripts/verify/v5_closed_loop.py):
  /World/Env_i                      Xform at the env origin (grid, ``spacing`` apart)
  /World/Env_i/Obstacles/floor      thin collider slab under the arena (seen by the depth camera)
  /World/Env_i/Obstacles/box_k      K static boxes (s_1); K = 0 for s_0_empty
  /World/Env_i/Robot                ARL Robot 1 + Lee velocity controller (vertical K_vel 3.0), hover start
  contact sensor on all robot bodies, 64x96 depth camera ray-casting /World/Env_i/Obstacles

Construct inside ``launch_simulation`` (Kit running). One policy step = ``decimation`` physics steps.
Scene setup is the plain per-env loop of V5 (fine up to a few hundred envs; cloning is a later item).
"""

from __future__ import annotations

import math
import time

import torch

import isaaclab.sim as sim_utils
import isaaclab.sim.utils.prims as prim_utils
import isaaclab.utils.math as math_utils
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.sensors.ray_caster import MultiMeshRayCasterCamera
from isaaclab_contrib.assets import Multirotor

from drone_dreamer_depth.sim.isaaclab.depth_camera import DepthCameraSpec, make_depth_camera_cfg
from drone_dreamer_depth.sim.isaaclab.quadrotor import (
    VelocityCommandController,
    make_quadrotor_cfg,
    reset_quadrotor,
    to_torch,
    vehicle_frame_state,
)


class IsaacBackend:

    def __init__(self, sim, num_envs: int, arena_lo, arena_hi, num_obstacles: int = 0, dt: float = 0.01,
                 decimation: int = 10, spacing: float = 30.0, contact_threshold: float = 1.0,
                 randomize_thruster: bool = True, randomize_gains: bool = False, seed: int = 0, log=print):
        self.sim = sim
        self.num_envs = n = num_envs
        self.device = sim.device
        self.dt = dt
        self.decimation = decimation
        self.contact_threshold = contact_threshold
        self.spec = DepthCameraSpec()
        self.depth_shape = (self.spec.height, self.spec.width)
        dev = self.device
        t0 = time.perf_counter()
        side = math.ceil(math.sqrt(n))
        self.origins = torch.tensor([[(i % side) * spacing, (i // side) * spacing, 0.0] for i in range(n)],
                                    device=dev)
        collider = [sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True)]
        lo, hi = arena_lo, arena_hi
        floor_size = (hi[0] - lo[0] + 4.0, hi[1] - lo[1] + 4.0, 0.1)
        floor_pos = ((hi[0] + lo[0]) / 2, (hi[1] + lo[1]) / 2, lo[2] - 0.05)
        gen = torch.Generator().manual_seed(seed)
        centers, halves = [], []
        for i in range(n):
            prim_utils.create_prim(f"/World/Env_{i}", "Xform", translation=tuple(self.origins[i].tolist()))
            prim_utils.create_prim(f"/World/Env_{i}/Obstacles", "Xform")
            fcfg = sim_utils.CuboidCfg(size=floor_size, collision_props=collider)
            fcfg.func(f"/World/Env_{i}/Obstacles/floor", fcfg, translation=floor_pos)
            c_i, h_i = [], []
            for k in range(num_obstacles):
                size = (0.5 + torch.rand(3, generator=gen)).tolist()
                pos = [5.0 + 8.0 * torch.rand(1, generator=gen).item(),
                       -5.0 + 10.0 * torch.rand(1, generator=gen).item(),
                       0.5 + 3.5 * torch.rand(1, generator=gen).item()]
                cfg = sim_utils.CuboidCfg(size=tuple(size), collision_props=collider)
                cfg.func(f"/World/Env_{i}/Obstacles/box_{k}", cfg, translation=tuple(pos))
                c_i.append(pos)
                h_i.append([s / 2 for s in size])
            centers.append(c_i)
            halves.append(h_i)
        if num_obstacles:
            self._centers = torch.tensor(centers, device=dev, dtype=torch.float32)
            self._half = torch.tensor(halves, device=dev, dtype=torch.float32)
        else:
            self._centers = self._half = None
        spawn0 = (1.0, 0.0, 2.0)
        self.robot = Multirotor(make_quadrotor_cfg("/World/Env_[^/]*/Robot", sim_dt=dt, init_pos=spawn0,
                                                   randomize_thruster=randomize_thruster))
        self.contact = ContactSensor(ContactSensorCfg(prim_path="/World/Env_[^/]*/Robot/[^/]*", update_period=0.0,
                                                      history_length=1))
        self.cam = MultiMeshRayCasterCamera(make_depth_camera_cfg(
            "/World/Env_[^/]*/Robot/base_link", targets=[("/World/Env_[^/]*/Obstacles", False)], spec=self.spec))
        sim.reset()
        self.robot.update(dt)
        self.ctrl = VelocityCommandController(self.robot, n, dev, randomize_gains=randomize_gains)
        all_ids = torch.arange(n, device=dev)
        reset_quadrotor(self.robot, self.ctrl, all_ids, self.origins + torch.tensor(spawn0, device=dev))
        self.robot.update(dt)
        self.setup_s = time.perf_counter() - t0
        self._grav_w = torch.tensor([0.0, 0.0, -1.0], device=dev).expand(n, 3)
        log(f"IsaacBackend: num_envs={n} obstacles/env={num_obstacles} setup_s={self.setup_s:.1f} "
            f"depth={self.depth_shape} hfov={self.spec.hfov_deg:.1f}")

    def step(self, cmd: torch.Tensor) -> torch.Tensor:
        hit = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        for _ in range(self.decimation):
            self.ctrl.apply(cmd)
            self.robot.write_data_to_sim()
            self.sim.step(render=False)
            self.robot.update(self.dt)
            self.contact.update(self.dt)
            hit |= to_torch(self.contact.data.net_forces_w).norm(dim=-1).max(dim=1).values > self.contact_threshold
        return hit

    def reset(self, ids: torch.Tensor, pos_l: torch.Tensor, yaw: torch.Tensor) -> None:
        reset_quadrotor(self.robot, self.ctrl, ids, self.origins[ids] + pos_l, yaw=yaw)
        self.contact.reset(ids)
        self.robot.update(0.0)

    def read(self) -> dict:
        st = vehicle_frame_state(self.robot)
        quat_w = to_torch(self.robot.data.root_quat_w)
        return dict(
            pos_l=st["pos_w"] - self.origins,
            vel_w=to_torch(self.robot.data.root_lin_vel_w).clone(),
            yaw=st["yaw"],
            angvel_b=to_torch(self.robot.data.root_ang_vel_b).clone(),
            grav_b=math_utils.quat_apply_inverse(quat_w, self._grav_w),
            tilt=st["tilt"],
        )

    def render_depth(self) -> torch.Tensor:
        self.cam.update(self.dt * self.decimation)
        return to_torch(self.cam.data.output["distance_to_image_plane"])[..., 0]

    def obstacles(self):
        return self._centers, self._half
