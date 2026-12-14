"""CPU stand-in for the Isaac backend: point mass with first-order velocity tracking and an analytic depth camera.

Only for tests of the env protocol and of the Dreamer training loop on machines without Isaac (no physics fidelity).
Depth sees the floor (z = 0) and the axis-aligned box obstacles, same pinhole geometry as the Isaac camera.
"""

from __future__ import annotations

import math

import torch

G = 9.81


class PointMassBackend:

    def __init__(self, num_envs: int, num_obstacles: int = 0, device="cpu", depth_shape=(64, 96), hfov_deg=86.0,
                 max_depth=10.0, policy_dt=0.1, tau=0.3, body_radius=0.22, seed=0):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.depth_shape = tuple(depth_shape)
        self.max_depth = max_depth
        self.dt = policy_dt
        self.tau = tau
        self.body_radius = body_radius
        n = num_envs
        self.pos = torch.zeros(n, 3, device=self.device)
        self.pos[:, 2] = 2.0
        self.vel = torch.zeros(n, 3, device=self.device)
        self.yaw = torch.zeros(n, device=self.device)
        self.yaw_rate = torch.zeros(n, device=self.device)
        self.acc = torch.zeros(n, 3, device=self.device)
        h, w = self.depth_shape
        fx = (w / 2) / math.tan(math.radians(hfov_deg) / 2)
        u = (torch.arange(w, device=self.device) + 0.5 - w / 2) / fx  # right is +u
        v = (torch.arange(h, device=self.device) + 0.5 - h / 2) / fx  # down is +v
        vv, uu = torch.meshgrid(v, u, indexing="ij")
        # camera frame: x forward, y left, z up; ray (1, -u, -v), distance_to_image_plane = t along x
        self.rays_c = torch.stack([torch.ones_like(uu), -uu, -vv], dim=-1)  # (H, W, 3)
        g = torch.Generator().manual_seed(seed)
        k = num_obstacles
        if k:
            c = torch.stack([5 + 8 * torch.rand(n, k, generator=g), -5 + 10 * torch.rand(n, k, generator=g),
                             0.5 + 3.5 * torch.rand(n, k, generator=g)], -1)
            hs = 0.5 * (0.5 + torch.rand(n, k, 3, generator=g))
            self._centers, self._half = c.to(self.device), hs.to(self.device)
        else:
            self._centers = self._half = None

    def step(self, cmd: torch.Tensor) -> torch.Tensor:
        c, s = torch.cos(self.yaw), torch.sin(self.yaw)
        v_des = torch.stack([c * cmd[:, 0] - s * cmd[:, 1], s * cmd[:, 0] + c * cmd[:, 1], cmd[:, 2]], 1)
        a = (v_des - self.vel) / self.tau
        self.vel = self.vel + a * self.dt
        self.pos = self.pos + self.vel * self.dt
        self.acc = a
        self.yaw_rate = cmd[:, 3].clone()
        self.yaw = torch.atan2(torch.sin(self.yaw + self.yaw_rate * self.dt), torch.cos(self.yaw + self.yaw_rate * self.dt))
        hit = self.pos[:, 2] < self.body_radius
        if self._centers is not None:
            d = (self.pos[:, None, :] - self._centers).abs() - self._half
            pen = (d.clamp(min=0).norm(dim=-1) + d.max(-1).values.clamp(max=0)) < self.body_radius
            hit |= pen.any(1)
        return hit

    def reset(self, ids, pos_l, yaw):
        self.pos[ids] = pos_l
        self.vel[ids] = 0.0
        self.acc[ids] = 0.0
        self.yaw[ids] = yaw
        self.yaw_rate[ids] = 0.0

    def read(self):
        n = self.num_envs
        tilt = torch.atan(self.acc[:, :2].norm(dim=1) / G)
        grav_b = torch.zeros(n, 3, device=self.device)
        grav_b[:, 2] = -1.0
        angvel = torch.zeros(n, 3, device=self.device)
        angvel[:, 2] = self.yaw_rate
        return dict(pos_l=self.pos.clone(), vel_w=self.vel.clone(), yaw=self.yaw.clone(), angvel_b=angvel,
                    grav_b=grav_b, tilt=tilt)

    def render_depth(self) -> torch.Tensor:
        c, s = torch.cos(self.yaw), torch.sin(self.yaw)
        r = self.rays_c
        # rotate rays by yaw: (N, H, W, 3)
        dx = c[:, None, None] * r[..., 0] - s[:, None, None] * r[..., 1]
        dy = s[:, None, None] * r[..., 0] + c[:, None, None] * r[..., 1]
        dz = r[..., 2].expand_as(dx)
        d = torch.stack([dx, dy, dz], -1)
        o = self.pos[:, None, None, :]
        t = torch.full(dx.shape, float("inf"), device=self.device)
        # floor z = 0
        tf = -o[..., 2] / dz.clamp(max=-1e-6)
        t = torch.where(dz < -1e-6, torch.minimum(t, tf), t)
        if self._centers is not None:
            for k in range(self._centers.shape[1]):
                lo = (self._centers[:, k] - self._half[:, k])[:, None, None, :]
                hi = (self._centers[:, k] + self._half[:, k])[:, None, None, :]
                inv = 1.0 / torch.where(d.abs() < 1e-9, torch.full_like(d, 1e-9), d)
                t1, t2 = (lo - o) * inv, (hi - o) * inv
                tmin = torch.minimum(t1, t2).max(-1).values
                tmax = torch.maximum(t1, t2).min(-1).values
                ok = (tmax >= tmin) & (tmin > 0)
                t = torch.where(ok, torch.minimum(t, tmin), t)
        return t.clamp(max=self.max_depth)

    def obstacles(self):
        return self._centers, self._half
