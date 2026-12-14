"""Quadrotor asset + velocity controller on top of isaaclab_contrib (Isaac Lab 3.0).

Import only after Kit has been launched (``isaaclab.app.launch_simulation``).

Conventions (Isaac Lab 3.0):
  * quaternions are (x, y, z, w)
  * velocity command = [v_forward, v_lateral, v_up, yaw_rate] in the yaw-only "vehicle" frame
    (heading frame: x = nose direction projected on the ground plane, z = world up),
    which is what isaaclab_contrib's LeeVelController expects.
  * The thesis action space is (v_forward, v_up, yaw_rate); v_lateral is fixed to 0 by the task.
"""

from __future__ import annotations

import torch
import warp as wp

import isaaclab.utils.math as math_utils
from isaaclab.utils import replace
from isaaclab_assets.robots.arl_robot_1 import ARL_ROBOT_1_CFG
from isaaclab_contrib.assets import Multirotor, MultirotorCfg
from isaaclab_contrib.controllers import LeeVelControllerCfg

# Gains: midpoints of the ranges used by Isaac Lab's ARL navigation task
# (isaaclab_tasks/contrib/drone_arl/navigation/config/arl_robot_1/navigation_env_cfg.py),
# except the vertical K_vel: 3.0 instead of ARL's 1.75 (decided 2026-12-14). Aerial Gym's generic Lee config uses
# 2.0-3.0 on all three axes; V2 at 3.0: up/down t90 0.79/0.58 s (was 1.34/1.14 s), no overshoot, no saturation,
# other axes unchanged (outputs/verify/v2/20261214_173004).
LEE_VEL_GAINS_FIXED = dict(
    K_vel_range=((3.0, 3.0, 3.0), (3.0, 3.0, 3.0)),
    K_rot_range=((1.725, 1.725, 0.325), (1.725, 1.725, 0.325)),
    K_angvel_range=((0.45, 0.45, 0.0825), (0.45, 0.45, 0.0825)),
)
LEE_VEL_GAINS_ARL_RANDOM = dict(
    K_vel_range=((2.5, 2.5, 2.5), (3.5, 3.5, 3.5)),  # vertical centred on 3.0 like the fixed gains (ARL: 1.5-2.0)
    K_rot_range=((1.6, 1.6, 0.25), (1.85, 1.85, 0.4)),
    K_angvel_range=((0.4, 0.4, 0.075), (0.5, 0.5, 0.09)),
)


def to_torch(x) -> torch.Tensor:
    """Asset data fields are warp ProxyArrays in Isaac Lab 3.0; return a torch view."""
    if torch.is_tensor(x):
        return x
    if hasattr(x, "torch"):
        return x.torch
    return wp.to_torch(x)


def make_quadrotor_cfg(
    prim_path: str, sim_dt: float, init_pos=(0.0, 0.0, 2.0), randomize_thruster: bool = True
) -> MultirotorCfg:
    """ARL Robot 1 (Isaac Nucleus asset) with the thruster model integrated at the physics dt.

    randomize_thruster=False pins thrust constant and motor time constants to the range midpoints.
    """
    thr = replace(ARL_ROBOT_1_CFG.actuators["thrusters"], dt=sim_dt)
    if not randomize_thruster:
        mid = lambda r: ((r[0] + r[1]) / 2.0,) * 2  # noqa: E731
        thr = replace(
            thr,
            thrust_const_range=mid(thr.thrust_const_range),
            tau_inc_range=mid(thr.tau_inc_range),
            tau_dec_range=mid(thr.tau_dec_range),
        )
    init_state = replace(ARL_ROBOT_1_CFG.init_state, pos=tuple(init_pos))
    return replace(ARL_ROBOT_1_CFG, prim_path=prim_path, actuators={"thrusters": thr}, init_state=init_state)


class VelocityCommandController:
    """[v_fwd, v_lat, v_up, yaw_rate] (vehicle frame) -> wrench (Lee) -> per-thruster thrust.

    Same chain as isaaclab_contrib.mdp.actions.NavigationAction.apply_actions, without the
    magnitude/inclination action parameterisation. Call ``apply(cmd)`` once per physics step,
    before ``robot.write_data_to_sim()``.
    """

    def __init__(self, robot: Multirotor, num_envs: int, device: str, randomize_gains: bool = False,
                 max_inclination_rad: float = 1.0471975511965976, max_yaw_rate: float = 1.0471975511965976):
        gains = LEE_VEL_GAINS_ARL_RANDOM if randomize_gains else LEE_VEL_GAINS_FIXED
        cfg = LeeVelControllerCfg(**gains, max_inclination_angle_rad=max_inclination_rad, max_yaw_rate=max_yaw_rate)
        self.robot = robot
        self.ctrl = cfg.class_type(cfg, robot, num_envs, device)
        self.ctrl.reset()
        self.alloc_pinv = torch.linalg.pinv(to_torch(robot.allocation_matrix).to(device))
        self.last_wrench = torch.zeros(num_envs, 6, device=device)
        self.last_thrust = torch.zeros(num_envs, robot.num_thrusters, device=device)

    @property
    def mass(self) -> torch.Tensor:
        return self.ctrl.mass

    def apply(self, cmd: torch.Tensor) -> None:
        wrench = self.ctrl.compute(cmd)
        thrust = wrench @ self.alloc_pinv.T
        self.robot.set_thrust_target(thrust)
        self.last_wrench = wrench.clone()
        self.last_thrust = thrust


def vehicle_frame_state(robot: Multirotor) -> dict[str, torch.Tensor]:
    """Position (world), velocity in the yaw-only vehicle frame, yaw rate, tilt and yaw angles."""
    pos_w = to_torch(robot.data.root_pos_w)
    quat_w = to_torch(robot.data.root_quat_w)
    lin_vel_w = to_torch(robot.data.root_lin_vel_w)
    ang_vel_b = to_torch(robot.data.root_ang_vel_b)
    roll, pitch, yaw = math_utils.euler_xyz_from_quat(quat_w)
    yaw_q = math_utils.quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
    vel_v = math_utils.quat_apply_inverse(yaw_q, lin_vel_w)
    # world-z angular rate (yaw rate) from body rates
    ang_vel_w = math_utils.quat_apply(quat_w, ang_vel_b)
    roll = math_utils.wrap_to_pi(roll)
    pitch = math_utils.wrap_to_pi(pitch)
    tilt = torch.acos(torch.clamp(torch.cos(roll) * torch.cos(pitch), -1.0, 1.0))
    return dict(pos_w=pos_w, vel_v=vel_v, yaw_rate=ang_vel_w[:, 2], tilt=tilt, yaw=yaw)


GRAVITY = 9.81


def set_hover_thrust(robot: Multirotor, ctrl: VelocityCommandController, env_ids: torch.Tensor) -> None:
    """Set the thruster state (curr_thrust) of env_ids to the hover thrust m*g distributed by the allocation pinv.

    Why: in Isaac Lab 3.0 Multirotor builds the Thruster before it writes init_state.rps into default_thruster_rps,
    so the thruster gets zero initial rps and Thruster.reset_idx sets curr_thrust = 0. After every reset the drone
    then free-falls until the motors spin up; the velocity controller has no position loop, so the height is lost
    (V2/V3: 2.0 m -> 1.22 m; V4 trace: 0.012 m in 0.05 s = free fall).
    """
    A = to_torch(robot.allocation_matrix).to(ctrl.alloc_pinv.device)  # (6, n_thr)
    fz_row = int(A.sum(dim=1).abs().argmax())  # collective-thrust row
    mass = ctrl.mass
    mass = mass[env_ids] if torch.is_tensor(mass) and mass.numel() > 1 else mass
    wrench = torch.zeros(env_ids.numel(), 6, device=ctrl.alloc_pinv.device)
    wrench[:, fz_row] = torch.as_tensor(mass, device=wrench.device, dtype=wrench.dtype).reshape(-1) * GRAVITY
    hover = wrench @ ctrl.alloc_pinv.T  # (n, n_thr)
    offset = 0
    for act in robot.actuators.values():
        if not hasattr(act, "curr_thrust"):
            raise AttributeError(f"thruster actuator {type(act).__name__} has no curr_thrust; check isaaclab_contrib")
        n_thr = act.curr_thrust.shape[1]
        act.curr_thrust[env_ids] = hover[:, offset:offset + n_thr].to(act.curr_thrust.dtype)
        offset += n_thr
    # thrust_target is overwritten by ctrl.apply() before the next physics step, so it is not touched here.


def reset_quadrotor(robot: Multirotor, ctrl: VelocityCommandController, env_ids: torch.Tensor,
                    pos_w: torch.Tensor, yaw: torch.Tensor | None = None, hover_init: bool = True) -> None:
    """Teleport selected envs to pos_w (len(env_ids), 3) with the given yaw, zero velocity, reset thrusters
    and controller state. hover_init=True starts the thrusters at hover thrust (see set_hover_thrust)."""
    if env_ids.numel() == 0:
        return
    n = env_ids.numel()
    if yaw is None:
        yaw = torch.zeros(n, device=pos_w.device)
    zeros = torch.zeros_like(yaw)
    quat = math_utils.quat_from_euler_xyz(zeros, zeros, yaw)  # (x, y, z, w)
    pose = torch.cat([pos_w, quat], dim=1)
    robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
    robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=pos_w.device), env_ids=env_ids)
    robot.reset(env_ids)
    ctrl.ctrl.reset_idx(env_ids)
    if hover_init:
        set_hover_thrust(robot, ctrl, env_ids)
