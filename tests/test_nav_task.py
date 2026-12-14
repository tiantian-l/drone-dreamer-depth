"""CPU tests of the v1 task layer and of the NavVecEnv step protocol (point-mass backend). Run: pytest tests/"""

import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from drone_dreamer_depth.envs.nav_vec_env import NavVecEnv  # noqa: E402
from drone_dreamer_depth.envs.point_mass_backend import PointMassBackend  # noqa: E402
from drone_dreamer_depth.tasks import nav_task as T  # noqa: E402

CFG = T.NavTaskCfg()


def test_action_to_command_ranges():
    a = torch.tensor([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [5.0, -5.0, 0.0]])
    c = T.action_to_command(a, CFG)
    assert torch.allclose(c[0], torch.tensor([0.0, 0.0, -1.0, -1.0]))
    assert torch.allclose(c[1], torch.tensor([2.0, 0.0, 1.0, 1.0]))
    assert torch.allclose(c[2], torch.tensor([1.0, 0.0, 0.0, 0.0]))
    assert torch.allclose(c[3], torch.tensor([2.0, 0.0, -1.0, 0.0]))  # clipped


def test_depth_to_uint8():
    d = torch.tensor([[[0.2, 10.0, 5.1, float("inf"), float("nan"), 0.0, 0.05, 20.0]]])
    q = T.depth_to_uint8(d, CFG)[0, 0, :, 0].tolist()
    assert q[0] == 1 and q[1] == 255 and q[3] == 255 and q[7] == 255
    assert q[4] == 0 and q[5] == 0
    assert q[6] == 1
    assert q[2] == round(1 + (5.1 - 0.2) / 9.8 * 254)


def test_bounds_features_heading_frame():
    pos = torch.tensor([[0.0, 0.0, 1.0]])
    # arena x [-1, 20], y [-6, 6], z [0, 5]
    f = T.bounds_features(pos, torch.tensor([0.0]), CFG)[0]
    assert torch.allclose(f, torch.tensor([1.0, 4.0, 20.0, 1.0, 6.0, 6.0]), atol=1e-5)
    f = T.bounds_features(pos, torch.tensor([math.pi / 2]), CFG)[0]  # facing +y: front = +y wall, left = -x wall
    assert torch.allclose(f, torch.tensor([1.0, 4.0, 6.0, 6.0, 1.0, 20.0]), atol=1e-4)


def test_sphere_box_clearance():
    pos = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    c = torch.tensor([[[1.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]])
    h = torch.full((2, 1, 3), 0.5)
    cl = T.sphere_box_clearance(pos, c, h, 0.2)
    assert torch.allclose(cl, torch.tensor([0.3, 0.3]))
    assert torch.isinf(T.sphere_box_clearance(pos, None, None, 0.2)).all()


def _st(n, goal, pos):
    st = T.NavState.zeros(n, "cpu")
    T.reset_state(st, torch.arange(n), goal, pos)
    st.ignore_contact[:] = False
    return st


def _step(st, pos, vel, action=None, tilt=None, hit=None, clearance=None, cfg=CFG):
    n = pos.shape[0]
    return T.step_task(pos, vel, torch.zeros(n) if tilt is None else tilt,
                       torch.zeros(n, 3) if action is None else action,
                       torch.zeros(n, dtype=torch.bool) if hit is None else hit,
                       torch.full((n,), float("inf")) if clearance is None else clearance,
                       torch.ones(n, dtype=torch.bool), st, cfg)


def test_arrive_and_hold_success_after_hold_steps():
    goal = torch.tensor([[5.0, 0.0, 2.0]])
    pos = torch.tensor([[5.1, 0.0, 2.0]])
    st = _st(1, goal, torch.tensor([[1.0, 0.0, 2.0]]))
    total_arrive = 0.0
    for k in range(CFG.hold_steps):
        r, term, trunc, terms, out, _ = _step(st, pos, torch.zeros(1, 3))
        total_arrive += terms["arrive"].item()
        if k < CFG.hold_steps - 1:
            assert not term.item() and not out["success"].item()
    assert term.item() and out["success"].item() and terms["hold"].item() == CFG.hold_bonus
    assert total_arrive == CFG.arrive_bonus  # paid once


def test_hold_resets_when_too_fast_and_zone_reward_capped():
    goal = torch.tensor([[5.0, 0.0, 2.0]])
    st = _st(1, goal, goal.clone())
    fast = torch.tensor([[0.5, 0.0, 0.0]])
    paid = 0
    for _ in range(CFG.zone_reward_steps + 15):
        r, term, *_rest = _step(st, goal.clone(), fast)
        terms = _rest[1]
        paid += int(terms["zone"].item() > 0)
        assert st.hold_count.item() == 0 and not term.item()
    assert paid == CFG.zone_reward_steps


def test_collision_crash_timeout():
    goal = torch.tensor([[15.0, 0.0, 2.0]] * 4)
    pos = torch.tensor([[2.0, 0.0, 2.0], [2.0, 0.0, 2.0], [2.0, 0.0, 6.0], [2.0, 0.0, 2.0]])
    st = _st(4, goal, pos)
    clearance = torch.tensor([0.05, float("inf"), float("inf"), float("inf")])
    tilt = torch.tensor([0.0, 1.3, 0.0, 0.0])
    r, term, trunc, terms, out, _ = _step(st, pos, torch.zeros(4, 3), tilt=tilt, clearance=clearance)
    assert out["collision"].tolist() == [True, False, False, False]
    assert out["crash"].tolist() == [False, True, True, False]
    assert term.tolist() == [True, True, True, False] and not trunc.any()
    st.ep_steps[3] = CFG.max_steps - 1
    r, term, trunc, terms, out, _ = _step(st, pos[3:4].repeat(4, 1), torch.zeros(4, 3))
    assert trunc[3].item() and not term[3].item() and terms["timeout"][3].item() == -CFG.timeout_penalty


def test_contact_ignored_first_step_after_reset():
    goal = torch.tensor([[15.0, 0.0, 2.0]])
    pos = torch.tensor([[2.0, 0.0, 2.0]])
    st = T.NavState.zeros(1, "cpu")
    T.reset_state(st, torch.arange(1), goal, pos)
    hit = torch.tensor([True])
    *_a, out, _ = _step(st, pos, torch.zeros(1, 3), hit=hit)
    assert not out["collision"].item()
    *_a, out, _ = _step(st, pos, torch.zeros(1, 3), hit=hit)
    assert out["collision"].item()


def test_env_protocol_point_mass():
    n = 3
    env = NavVecEnv(PointMassBackend(n, num_obstacles=1), CFG, seed=1)
    acts = {"action": np.zeros((n, 3), np.float32), "reset": np.ones(n, bool)}
    obs = env.step(acts)
    assert obs["is_first"].all() and (obs["reward"] == 0).all() and not obs["is_last"].any()
    assert obs["depth"].shape == (n, 64, 96, 1) and obs["depth"].dtype == np.uint8
    assert obs["state"].shape == (n, T.STATE_DIM) and obs["state"].dtype == np.float32
    for k, sp in env.obs_space.items():
        assert obs[k].shape == (n,) + sp.shape, k
    # floor visible in the lower half, nothing above the horizon (z up, level camera)
    assert obs["depth"][:, -1].mean() < obs["depth"][:, 0].mean()
    # fly straight down into the floor in env 0 -> crash, then reset
    steps = 0
    acts = {"action": np.zeros((n, 3), np.float32), "reset": np.zeros(n, bool)}
    acts["action"][:, 0] = -1.0
    acts["action"][0, 1] = -1.0
    while True:
        obs = env.step(acts)
        steps += 1
        if obs["is_last"][0]:
            break
        assert steps < 100
    assert obs["is_terminal"][0] and obs["log/crash"][0] == 1.0 and obs["reward"][0] < -20
    acts["reset"] = obs["is_last"].copy()
    obs = env.step(acts)
    assert obs["is_first"][0] and obs["reward"][0] == 0 and not obs["is_first"][1]
    assert np.isfinite(obs["state"]).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
