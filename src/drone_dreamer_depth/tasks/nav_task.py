"""Navigation task v1: observation, reward and termination (pure torch, no Isaac imports, unit-testable on CPU).

Decided 2026-12-14 (session 5, "obs/reward v1"); the old PyBullet reward v2 is the starting point for the weights.

Episode
  * spawn in hover inside the arena, goal somewhere ahead; policy at 10 Hz.
  * success = ARRIVE AND HOLD: within ``goal_radius`` of the goal with speed < ``hold_speed`` for ``hold_steps``
    consecutive policy steps (default 0.5 m, 0.3 m/s, 10 steps = 1 s). Success terminates the episode.
  * collision (obstacle)      : geometric clearance of the body sphere < ``collision_clearance`` OR contact force
                                (backstop, ignored on the first step after a reset). Terminates.
  * crash                     : outside the arena box (incl. floor/ceiling), tilt > ``crash_tilt``, non-finite state.
                                Terminates.
  * timeout                   : ``max_steps`` policy steps. Truncation (is_last, not is_terminal).

Observation (no world coordinates, no absolute yaw)
  depth  (H, W, 1) uint8: [min_depth, max_depth] m -> 1..255 linear, 0 = invalid (NaN / <= 0)
  state  (STATE_DIM,) float32:
     0:3   goal vector in the heading frame [m]
     3:6   velocity in the heading frame [m/s]
     6:9   body angular rate [rad/s]
     9:12  projected gravity in the body frame (unit vector)
     12:15 previous action [-1, 1]
     15:21 flight bounds, all / bounds_clip and clipped to [0, 1]:
           height above floor, distance to ceiling, distance to the arena wall along heading-frame
           front / back / left / right
     21    hold progress = consecutive hold steps / hold_steps, [0, 1]

Reward per policy step (each term also returned for logging)
  progress    w_progress * (d_prev - d)                     (d = distance to goal)
  time        -w_time
  arrive      +arrive_bonus, once per episode, first entry into the goal zone
  zone        +w_zone * (0.5 * (1 - d / R) + 0.5 * max(0, 1 - speed / hold_speed)) while in the zone,
              paid for at most ``zone_reward_steps`` steps per episode (no farming by hovering near the goal)
  hold        +hold_bonus on success
  act_rate    -w_act_rate * ||a_t - a_{t-1}||^2
  tilt        -w_tilt * max(0, tilt - tilt_deadband)        [rad]
  proximity   -w_proximity * (1 - clearance / proximity_margin) when obstacle clearance < margin
  collision   -collision_penalty, crash -crash_penalty, timeout -timeout_penalty
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

STATE_DIM = 22
STATE_SLICES = dict(goal=(0, 3), vel=(3, 6), angvel=(6, 9), grav=(9, 12), last_action=(12, 15), bounds=(15, 21),
                    hold=(21, 22))


@dataclass
class NavTaskCfg:
    # arena (env-local frame, floor at z = 0); the flight box is the arena
    arena_lo: tuple[float, float, float] = (-1.0, -6.0, 0.0)
    arena_hi: tuple[float, float, float] = (20.0, 6.0, 5.0)
    spawn_lo: tuple[float, float, float] = (0.5, -4.0, 1.0)
    spawn_hi: tuple[float, float, float] = (3.0, 4.0, 3.0)
    spawn_yaw_range: float = math.pi  # uniform in [-range, range]
    goal_lo: tuple[float, float, float] = (14.0, -4.0, 1.0)
    goal_hi: tuple[float, float, float] = (18.0, 4.0, 3.0)
    # time
    policy_dt: float = 0.1
    max_steps: int = 300  # 30 s
    # action a in [-1, 1]^3 -> velocity command (placeholder, q3)
    v_fwd_max: float = 2.0  # v_fwd = (a0 + 1) / 2 * v_fwd_max  in [0, v_fwd_max]
    v_up_max: float = 1.0  # v_up = a1 * v_up_max
    yaw_rate_max: float = 1.0  # yaw_rate = a2 * yaw_rate_max
    # success: arrive and hold
    goal_radius: float = 0.5
    hold_speed: float = 0.3
    hold_steps: int = 10
    # collision / crash
    body_radius: float = 0.22
    collision_clearance: float = 0.10
    contact_force_threshold: float = 1.0
    crash_tilt: float = 1.2  # rad
    # observation
    min_depth: float = 0.2
    max_depth: float = 10.0
    bounds_clip: float = 10.0
    # reward weights
    w_progress: float = 6.0
    w_time: float = 0.015
    arrive_bonus: float = 10.0
    w_zone: float = 1.0
    zone_reward_steps: int = 20
    hold_bonus: float = 40.0
    w_act_rate: float = 0.02
    w_tilt: float = 0.5
    tilt_deadband: float = math.radians(15.0)
    w_proximity: float = 0.05
    proximity_margin: float = 0.3
    collision_penalty: float = 35.0
    crash_penalty: float = 30.0
    timeout_penalty: float = 25.0

    def to_dict(self):
        return dict(self.__dict__)


REWARD_TERMS = ("progress", "time", "arrive", "zone", "hold", "act_rate", "tilt", "proximity", "collision", "crash",
                "timeout")
OUTCOMES = ("success", "collision", "crash", "timeout")


def action_to_command(a: torch.Tensor, cfg: NavTaskCfg) -> torch.Tensor:
    """a (N, 3) in [-1, 1] -> command (N, 4) = [v_fwd, v_lat=0, v_up, yaw_rate] in the heading frame."""
    a = a.clamp(-1.0, 1.0)
    cmd = torch.zeros(a.shape[0], 4, device=a.device, dtype=a.dtype)
    cmd[:, 0] = (a[:, 0] + 1.0) * 0.5 * cfg.v_fwd_max
    cmd[:, 2] = a[:, 1] * cfg.v_up_max
    cmd[:, 3] = a[:, 2] * cfg.yaw_rate_max
    return cmd


def depth_to_uint8(depth: torch.Tensor, cfg: NavTaskCfg) -> torch.Tensor:
    """depth (N, H, W) metres -> (N, H, W, 1) uint8. Misses (inf or >= max) -> 255, invalid (NaN, <= 0) -> 0."""
    d = depth.float()
    invalid = torch.isnan(d) | (d <= 0.0)
    d = torch.nan_to_num(d, nan=0.0, posinf=cfg.max_depth, neginf=0.0).clamp(cfg.min_depth, cfg.max_depth)
    q = 1.0 + (d - cfg.min_depth) / (cfg.max_depth - cfg.min_depth) * 254.0
    q = torch.round(q).clamp(1, 255)
    q = torch.where(invalid, torch.zeros_like(q), q)
    return q.to(torch.uint8).unsqueeze(-1)


def rotate_to_heading(v_w: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """World vector (N, 3) -> heading (yaw-only) frame."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    x = c * v_w[:, 0] + s * v_w[:, 1]
    y = -s * v_w[:, 0] + c * v_w[:, 1]
    return torch.stack([x, y, v_w[:, 2]], dim=1)


def ray_to_box_exit(p: torch.Tensor, u: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """Distance from p (N, 2) along unit direction u (N, 2) to the boundary of the 2-D box [lo, hi].
    Points outside the box give 0."""
    big = torch.full_like(p[:, 0], 1e6)
    t = big
    for k in range(2):
        uk = u[:, k]
        pos = uk > 1e-9
        neg = uk < -1e-9
        tk = torch.where(pos, (hi[k] - p[:, k]) / uk.clamp(min=1e-9),
                         torch.where(neg, (lo[k] - p[:, k]) / uk.clamp(max=-1e-9), big))
        t = torch.minimum(t, tk)
    return t.clamp(min=0.0)


def bounds_features(pos_l: torch.Tensor, yaw: torch.Tensor, cfg: NavTaskCfg) -> torch.Tensor:
    """(N, 6): floor height, ceiling distance, wall distance front/back/left/right (heading frame), in metres
    (not yet clipped)."""
    lo = torch.tensor(cfg.arena_lo, device=pos_l.device, dtype=pos_l.dtype)
    hi = torch.tensor(cfg.arena_hi, device=pos_l.device, dtype=pos_l.dtype)
    c, s = torch.cos(yaw), torch.sin(yaw)
    f = torch.stack([c, s], 1)
    l_ = torch.stack([-s, c], 1)
    p2 = pos_l[:, :2]
    out = torch.stack([
        pos_l[:, 2] - lo[2],
        hi[2] - pos_l[:, 2],
        ray_to_box_exit(p2, f, lo[:2], hi[:2]),
        ray_to_box_exit(p2, -f, lo[:2], hi[:2]),
        ray_to_box_exit(p2, l_, lo[:2], hi[:2]),
        ray_to_box_exit(p2, -l_, lo[:2], hi[:2]),
    ], dim=1)
    return out


def sphere_box_clearance(pos_l: torch.Tensor, centers: torch.Tensor | None, half: torch.Tensor | None,
                         radius: float) -> torch.Tensor:
    """Clearance between the body sphere and the nearest axis-aligned box. centers/half (N, K, 3), env-local.
    Returns (N,), +inf when there are no obstacles. Negative = penetration."""
    if centers is None or centers.shape[1] == 0:
        return torch.full_like(pos_l[:, 0], float("inf"))
    d = (pos_l[:, None, :] - centers).abs() - half  # (N, K, 3)
    outside = d.clamp(min=0.0).norm(dim=-1)
    inside = d.max(dim=-1).values.clamp(max=0.0)
    return (outside + inside).min(dim=1).values - radius


@dataclass
class NavState:
    """Per-env episode state of the task (all (N,) / (N, 3) tensors)."""
    goal_l: torch.Tensor
    prev_dist: torch.Tensor
    prev_action: torch.Tensor
    hold_count: torch.Tensor
    zone_steps: torch.Tensor
    arrived: torch.Tensor
    ep_steps: torch.Tensor
    ignore_contact: torch.Tensor

    @staticmethod
    def zeros(n: int, device) -> "NavState":
        z = lambda *s, dt=torch.float32: torch.zeros(*s, device=device, dtype=dt)  # noqa: E731
        return NavState(goal_l=z(n, 3), prev_dist=z(n), prev_action=z(n, 3), hold_count=z(n, dt=torch.long),
                        zone_steps=z(n, dt=torch.long), arrived=z(n, dt=torch.bool), ep_steps=z(n, dt=torch.long),
                        ignore_contact=z(n, dt=torch.bool))


def sample_spawn_goal(n: int, cfg: NavTaskCfg, generator: torch.Generator | None, device):
    def u(lo, hi):
        lo_t = torch.tensor(lo, dtype=torch.float32)
        hi_t = torch.tensor(hi, dtype=torch.float32)
        return (lo_t + (hi_t - lo_t) * torch.rand(n, len(lo), generator=generator)).to(device)
    spawn = u(cfg.spawn_lo, cfg.spawn_hi)
    goal = u(cfg.goal_lo, cfg.goal_hi)
    yaw = ((torch.rand(n, generator=generator) * 2 - 1) * cfg.spawn_yaw_range).to(device)
    return spawn, goal, yaw


def reset_state(st: NavState, ids: torch.Tensor, goal_l: torch.Tensor, pos_l: torch.Tensor) -> None:
    st.goal_l[ids] = goal_l
    st.prev_dist[ids] = (goal_l - pos_l).norm(dim=1)
    st.prev_action[ids] = 0.0
    st.hold_count[ids] = 0
    st.zone_steps[ids] = 0
    st.arrived[ids] = False
    st.ep_steps[ids] = 0
    st.ignore_contact[ids] = True


def build_state_obs(pos_l, vel_w, yaw, angvel_b, grav_b, st: NavState, cfg: NavTaskCfg) -> torch.Tensor:
    obs = torch.empty(pos_l.shape[0], STATE_DIM, device=pos_l.device, dtype=torch.float32)
    obs[:, 0:3] = rotate_to_heading(st.goal_l - pos_l, yaw)
    obs[:, 3:6] = rotate_to_heading(vel_w, yaw)
    obs[:, 6:9] = angvel_b
    obs[:, 9:12] = grav_b
    obs[:, 12:15] = st.prev_action
    obs[:, 15:21] = (bounds_features(pos_l, yaw, cfg) / cfg.bounds_clip).clamp(0.0, 1.0)
    obs[:, 21] = (st.hold_count.float() / cfg.hold_steps).clamp(0.0, 1.0)
    return obs


def step_task(pos_l, vel_w, tilt, action, contact_hit, clearance, finite, st: NavState, cfg: NavTaskCfg):
    """Advance the task by one policy step for all envs (call after physics, before building the observation).

    Mutates st (prev_dist, prev_action, hold_count, zone_steps, arrived, ep_steps, ignore_contact).
    Returns reward (N,), terminated (N,), truncated (N,), terms {name: (N,)}, outcome {name: (N,) bool}.
    """
    n = pos_l.shape[0]
    dev = pos_l.device
    f32 = torch.float32
    dist = (st.goal_l - pos_l).norm(dim=1)
    speed = vel_w.norm(dim=1)
    terms = {}
    terms["progress"] = cfg.w_progress * (st.prev_dist - dist)
    terms["time"] = torch.full((n,), -cfg.w_time, device=dev, dtype=f32)

    in_zone = dist < cfg.goal_radius
    first_arrival = in_zone & ~st.arrived
    st.arrived |= in_zone
    terms["arrive"] = first_arrival.to(f32) * cfg.arrive_bonus
    pay_zone = in_zone & (st.zone_steps < cfg.zone_reward_steps)
    zone_shape = 0.5 * (1.0 - dist / cfg.goal_radius).clamp(0.0, 1.0) + 0.5 * (1.0 - speed / cfg.hold_speed).clamp(min=0.0)
    terms["zone"] = pay_zone.to(f32) * cfg.w_zone * zone_shape
    st.zone_steps += in_zone.long()
    holding = in_zone & (speed < cfg.hold_speed)
    st.hold_count = torch.where(holding, st.hold_count + 1, torch.zeros_like(st.hold_count))

    da = action - st.prev_action
    terms["act_rate"] = -cfg.w_act_rate * (da * da).sum(dim=1)
    terms["tilt"] = -cfg.w_tilt * (tilt - cfg.tilt_deadband).clamp(min=0.0)
    prox = (1.0 - clearance / cfg.proximity_margin).clamp(0.0, 1.0)
    prox = torch.where(torch.isfinite(clearance), prox, torch.zeros_like(prox))
    terms["proximity"] = -cfg.w_proximity * prox

    lo = torch.tensor(cfg.arena_lo, device=dev)
    hi = torch.tensor(cfg.arena_hi, device=dev)
    out_of_bounds = ((pos_l < lo) | (pos_l > hi)).any(dim=1)
    collision_geom = clearance < cfg.collision_clearance
    collision_contact = contact_hit & ~st.ignore_contact
    near_floor = pos_l[:, 2] - lo[2] < cfg.body_radius + 0.05
    # a contact near the floor is a ground strike (crash), otherwise an obstacle collision
    collision = (collision_geom | (collision_contact & ~near_floor)) & finite
    crash = (~collision) & (out_of_bounds | (tilt > cfg.crash_tilt) | ~finite | (collision_contact & near_floor))
    st.ep_steps += 1
    success = (~collision) & (~crash) & (st.hold_count >= cfg.hold_steps)
    timeout = (~collision) & (~crash) & (~success) & (st.ep_steps >= cfg.max_steps)

    terms["hold"] = success.to(f32) * cfg.hold_bonus
    terms["collision"] = -collision.to(f32) * cfg.collision_penalty
    terms["crash"] = -crash.to(f32) * cfg.crash_penalty
    terms["timeout"] = -timeout.to(f32) * cfg.timeout_penalty
    for k in terms:
        terms[k] = torch.nan_to_num(terms[k], nan=0.0, posinf=0.0, neginf=0.0)
    reward = sum(terms[k] for k in REWARD_TERMS)

    terminated = collision | crash | success
    truncated = timeout
    st.prev_dist = torch.where(torch.isfinite(dist), dist, st.prev_dist)
    st.prev_action = action.clone()
    st.ignore_contact[:] = False
    outcome = dict(success=success, collision=collision, crash=crash, timeout=timeout)
    extra = dict(dist=dist, speed=speed, tilt=tilt, in_zone=in_zone, out_of_bounds=out_of_bounds,
                 collision_geom=collision_geom, collision_contact=collision_contact)
    return reward, terminated, truncated, terms, outcome, extra
