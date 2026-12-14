"""Batched navigation env with the embodied (official DreamerV3) step protocol.

One object holds all N envs (embodied.Driver wants one env object per index, so the training loop drives this
class directly, see agents/dreamer_loop.py).

step(acts) with acts = {'action': (N, 3) float in [-1, 1], 'reset': (N,) bool}  ->  obs dict of numpy arrays:
    depth (N, H, W, 1) uint8, state (N, 22) float32, reward (N,) float32,
    is_first / is_last / is_terminal (N,) bool, plus 'log/*' (N,) float32 scalars.
Semantics (same as embodied envs): an env whose reset flag is set returns the first observation of a new episode
(is_first=True, reward 0) instead of stepping its episode. The loop sets reset=True for an env one step after it
returned is_last=True. Physics always steps all envs together; envs being reset get a zero (hover) command during
that step and are teleported to a new spawn afterwards, so their first observation is taken at the new spawn.

The physics side is a backend (IsaacBackend for the real thing, PointMassBackend for CPU tests) with:
    num_envs, device, depth_shape (H, W)
    step(cmd (N, 4)) -> contact_hit (N,) bool         one policy step (decimation physics steps)
    reset(ids, pos_l (n, 3), yaw (n,))               teleport + hover thrust + controller reset
    read() -> dict(pos_l, vel_w, yaw, angvel_b, grav_b, tilt)    after step/reset
    render_depth() -> (N, H, W) metres               for the current poses
    obstacles() -> (centers (N, K, 3), half (N, K, 3)) env-local, or (None, None)
"""

from __future__ import annotations

import numpy as np
import torch

from drone_dreamer_depth.tasks import nav_task as T


class NavVecEnv:

    def __init__(self, backend, cfg: T.NavTaskCfg, seed: int = 0):
        self.backend = backend
        self.cfg = cfg
        self.n = backend.num_envs
        self.device = backend.device
        self.gen = torch.Generator().manual_seed(seed)
        self.st = T.NavState.zeros(self.n, self.device)
        self.zero_action = torch.zeros(self.n, 3, device=self.device)
        self.episodes_started = 0

    # ---- spaces (elements is imported lazily: it lives in the JAX overlay) ----
    @property
    def obs_space(self):
        import elements
        h, w = self.backend.depth_shape
        spaces = {
            "depth": elements.Space(np.uint8, (h, w, 1)),
            "state": elements.Space(np.float32, (T.STATE_DIM,)),
            "reward": elements.Space(np.float32),
            "is_first": elements.Space(bool),
            "is_last": elements.Space(bool),
            "is_terminal": elements.Space(bool),
        }
        for k in self.log_keys():
            spaces[k] = elements.Space(np.float32)
        return spaces

    @property
    def act_space(self):
        import elements
        return {"action": elements.Space(np.float32, (3,), -1.0, 1.0), "reset": elements.Space(bool)}

    @staticmethod
    def log_keys():
        keys = [f"log/r_{k}" for k in T.REWARD_TERMS]
        keys += [f"log/{k}" for k in T.OUTCOMES]
        keys += ["log/dist", "log/speed", "log/tilt_deg", "log/in_zone", "log/min_clearance", "log/collision_geom",
                 "log/collision_contact", "log/out_of_bounds", "log/hold_count"]
        return keys

    # ---- protocol ----
    def step(self, acts: dict) -> dict:
        cfg, st = self.cfg, self.st
        reset = torch.as_tensor(np.asarray(acts["reset"]), device=self.device, dtype=torch.bool)
        action = torch.as_tensor(np.asarray(acts["action"]), device=self.device, dtype=torch.float32)
        action = torch.nan_to_num(action).clamp(-1.0, 1.0)
        action = torch.where(reset[:, None], self.zero_action, action)
        cmd = T.action_to_command(action, cfg)
        # reset envs hover in place during this physics step (v = 0, yaw rate = 0)
        cmd[reset] = 0.0

        contact_hit = self.backend.step(cmd)
        s = self.backend.read()
        finite = torch.isfinite(s["pos_l"]).all(1) & torch.isfinite(s["vel_w"]).all(1) & torch.isfinite(s["tilt"])
        pos_safe = torch.nan_to_num(s["pos_l"])
        centers, half = self.backend.obstacles()
        clearance = T.sphere_box_clearance(pos_safe, centers, half, cfg.body_radius)
        reward, terminated, truncated, terms, outcome, extra = T.step_task(
            pos_safe, torch.nan_to_num(s["vel_w"]), torch.nan_to_num(s["tilt"], nan=10.0), action, contact_hit,
            clearance, finite, st, cfg)

        # envs flagged reset: start a new episode (overrides whatever step_task computed for them)
        ids = torch.nonzero(reset).flatten()
        if ids.numel():
            self._reset_envs(ids)
            s = self.backend.read()
        depth = self.backend.render_depth()

        obs_state = T.build_state_obs(torch.nan_to_num(s["pos_l"]), torch.nan_to_num(s["vel_w"]), s["yaw"],
                                      torch.nan_to_num(s["angvel_b"]), torch.nan_to_num(s["grav_b"]), st, cfg)
        obs_state = torch.nan_to_num(obs_state, nan=0.0, posinf=0.0, neginf=0.0)
        is_first = reset
        reward = torch.where(reset, torch.zeros_like(reward), reward)
        terminated = terminated & ~reset
        truncated = truncated & ~reset
        is_last = terminated | truncated

        logs = {f"log/r_{k}": torch.where(reset, torch.zeros_like(v), v) for k, v in terms.items()}
        for k, v in outcome.items():
            logs[f"log/{k}"] = (v & ~reset).float()
        logs["log/dist"] = extra["dist"]
        logs["log/speed"] = extra["speed"]
        logs["log/tilt_deg"] = torch.rad2deg(extra["tilt"])
        logs["log/in_zone"] = extra["in_zone"].float()
        logs["log/min_clearance"] = torch.nan_to_num(clearance, posinf=99.0).clamp(max=99.0)
        logs["log/collision_geom"] = (extra["collision_geom"] & ~reset).float()
        logs["log/collision_contact"] = (extra["collision_contact"] & ~reset).float()
        logs["log/out_of_bounds"] = (extra["out_of_bounds"] & ~reset).float()
        logs["log/hold_count"] = st.hold_count.float()

        out = {
            "depth": T.depth_to_uint8(depth, cfg),
            "state": obs_state,
            "reward": reward.float(),
            "is_first": is_first,
            "is_last": is_last,
            "is_terminal": terminated,
        }
        out.update({k: torch.nan_to_num(v.float()) for k, v in logs.items()})
        return {k: v.detach().cpu().numpy() for k, v in out.items()}

    def _reset_envs(self, ids: torch.Tensor) -> None:
        spawn, goal, yaw = T.sample_spawn_goal(ids.numel(), self.cfg, self.gen, self.device)
        self.backend.reset(ids, spawn, yaw)
        T.reset_state(self.st, ids, goal, spawn)
        self.episodes_started += int(ids.numel())

    def goal_local(self) -> torch.Tensor:
        return self.st.goal_l

    def close(self):
        if hasattr(self.backend, "close"):
            self.backend.close()
