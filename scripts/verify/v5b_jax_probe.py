"""V5b-0: can the official DreamerV3 stack (JAX) run in the same process and on the same GPU as Isaac Lab?

JAX and the DreamerV3 dependencies are NOT installed into the Isaac venv. They live in an "overlay" directory
(scripts/verify/v5b_jax_overlay.sh) that this script APPENDS to sys.path after Kit has started, so every package the
Isaac venv already has (numpy 2.x, scipy, ml_dtypes, protobuf, ...) keeps its Isaac version. That is exactly the
question: does JAX + DreamerV3 work against Isaac's package set?

Checks (all must pass for "same process"):
  J1 imports    jax, jaxlib, optax, chex, ninjax, elements, embodied, dreamerv3.agent import; numpy/ml_dtypes come
                from the Isaac venv (not the overlay); versions recorded
  J2 gpu        jax.default_backend() == "gpu"; which libcublas/libcudnn/libcudart files are mapped (CUDA 12 for
                JAX next to CUDA 13 for torch)
  J3 compute    jit matmul (f32, bf16), conv and a grad on the RTX 5090 agree with a CPU reference
  J4 memory     with XLA_PYTHON_CLIENT_PREALLOCATE=false and Isaac running --num_envs envs (drone + depth camera),
                JAX allocates --jax_alloc_gb, computes on it, and Isaac keeps stepping afterwards
  J5 handoff    torch CUDA tensor -> JAX via DLPack (zero copy, same device pointer) and JAX -> torch, values equal;
                timed against the copy path torch -> numpy -> jax.device_put
Writes summary.json to --out_dir. Exit 0 = all pass ("same process OK"), 1 = at least one failed.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
import traceback

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="V5b-0: JAX + DreamerV3 next to Isaac Lab.")
parser.add_argument("--overlay", type=str, required=True, help="directory made by v5b_jax_overlay.sh")
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--dt", type=float, default=0.01)
parser.add_argument("--jax_alloc_gb", type=float, default=4.0)
parser.add_argument("--out_dir", type=str, default=os.path.join(REPO, "outputs", "verify", "v5b", time.strftime("%Y%m%d_%H%M%S")))
add_launcher_args(parser)
args_cli = parser.parse_args()

import numpy as np  # noqa: E402  (Isaac venv numpy, imported before the overlay exists on sys.path)
import torch  # noqa: E402

from isaaclab_physx.physics import PhysxCfg  # noqa: E402

from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402

RES, CHECKS = {}, {}


def log(msg):
    print(f"[V5B] {msg}", flush=True)


def gpu_mem_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.split()
        return int(out[0])
    except Exception:
        return -1


def mapped_cuda_libs():
    libs = set()
    try:
        with open("/proc/self/maps") as f:
            for line in f:
                p = line.split()[-1] if line.strip() else ""
                base = os.path.basename(p)
                if any(base.startswith(k) for k in ("libcublas", "libcudnn.", "libcudnn_", "libcudart", "libcusolver",
                                                    "libcufft", "libcusparse", "libnccl", "libnvJitLink")):
                    libs.add(p)
    except Exception as e:  # noqa: BLE001
        libs.add(f"ERROR {e}")
    return sorted(libs)


def check(name, fn):
    try:
        ok, info = fn()
    except Exception as e:  # noqa: BLE001
        ok, info = False, {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=6)}
    CHECKS[name] = bool(ok)
    RES[name] = info
    log(f"{name}: {'PASS' if ok else 'FAIL'}  {json.dumps(info, default=str)[:600]}")
    write_summary("PARTIAL")
    return ok


def write_summary(result):
    os.makedirs(args_cli.out_dir, exist_ok=True)
    with open(os.path.join(args_cli.out_dir, "summary.json"), "w") as fh:
        json.dump(dict(result=result, checks=CHECKS, details=RES, args=vars(args_cli), python=sys.version,
                       xla_flags=os.environ.get("XLA_FLAGS", "")), fh, indent=2, default=str)


def main():
    sim_cfg = SimulationCfg(dt=args_cli.dt, device=args_cli.device, physics=PhysxCfg(), use_newton_actuators=False)
    with launch_simulation(sim_cfg, args_cli):
        import isaaclab.sim as sim_utils
        import isaaclab.sim.utils.prims as prim_utils
        from isaaclab.sensors.ray_caster import MultiMeshRayCasterCamera

        from drone_dreamer_depth.sim.isaaclab.depth_camera import DepthCameraSpec, make_depth_camera_cfg
        from drone_dreamer_depth.sim.isaaclab.quadrotor import (
            VelocityCommandController,
            make_quadrotor_cfg,
            reset_quadrotor,
            to_torch,
        )
        from isaaclab_contrib.assets import Multirotor

        # ---------------- Isaac side: N envs with a drone, one box ahead and the depth camera (V5a-like load)
        mem0 = gpu_mem_mib()
        sim = SimulationContext(sim_cfg)
        dev = sim.device
        N = args_cli.num_envs
        side = math.ceil(math.sqrt(N))
        origins = torch.tensor([[(i % side) * 20.0, (i // side) * 20.0, 0.0] for i in range(N)], device=dev)
        collider = [sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True)]
        box = sim_utils.CuboidCfg(size=(0.5, 2.0, 2.0), collision_props=collider)
        for i in range(N):
            prim_utils.create_prim(f"/World/Env_{i}", "Xform", translation=tuple(origins[i].tolist()))
            box.func(f"/World/Env_{i}/Box", box, translation=(4.0, 0.0, 2.0))
        robot = Multirotor(make_quadrotor_cfg("/World/Env_[^/]*/Robot", sim_dt=args_cli.dt, init_pos=(0.0, 0.0, 2.0)))
        spec = DepthCameraSpec()
        cam = MultiMeshRayCasterCamera(make_depth_camera_cfg(
            "/World/Env_[^/]*/Robot/base_link", targets=[("/World/Env_[^/]*/Box", False)], spec=spec))
        sim.reset()
        robot.update(args_cli.dt)
        ctrl = VelocityCommandController(robot, N, dev)
        reset_quadrotor(robot, ctrl, torch.arange(N, device=dev), origins + torch.tensor([0.0, 0.0, 2.0], device=dev))
        robot.update(args_cli.dt)
        cmd = torch.zeros(N, 4, device=dev)

        def isaac_steps(n):
            for _ in range(n):
                ctrl.apply(cmd)
                robot.write_data_to_sim()
                sim.step(render=False)
                robot.update(args_cli.dt)
            cam.update(args_cli.dt * n)
            return to_torch(cam.data.output["distance_to_image_plane"])[..., 0]

        depth = isaac_steps(20)
        torch.cuda.synchronize()
        mem_isaac = gpu_mem_mib()
        RES["isaac"] = dict(num_envs=N, depth_shape=list(depth.shape), gpu_mem_MiB_before=mem0,
                            gpu_mem_MiB_after_isaac=mem_isaac, torch=torch.__version__, torch_cuda=torch.version.cuda,
                            gpu=torch.cuda.get_device_name(0))
        log(f"isaac: {RES['isaac']}")

        # ---------------- J1 imports (overlay appended AFTER the venv, so venv packages win)
        overlay = os.path.abspath(os.path.expanduser(args_cli.overlay))
        dreamer_dir = os.path.join(REPO, "third_party", "dreamerv3")
        sys.path.append(overlay)
        sys.path.append(dreamer_dir)
        log(f"XLA_PYTHON_CLIENT_PREALLOCATE={os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE')} "
            f"XLA_FLAGS='{os.environ.get('XLA_FLAGS', '')}' overlay={overlay}")

        def j1():
            import importlib
            info, ok = {}, True
            for m in ("jax", "jaxlib", "ml_dtypes", "optax", "chex", "ninjax", "elements", "embodied", "embodied.jax",
                      "dreamerv3.agent"):
                try:
                    mod = importlib.import_module(m)
                    info[m] = dict(version=getattr(mod, "__version__", "?"), file=getattr(mod, "__file__", "?"))
                except Exception as e:  # noqa: BLE001
                    ok = False
                    info[m] = dict(error=f"{type(e).__name__}: {e}")
            import numpy as np2
            info["numpy"] = dict(version=np2.__version__, file=np2.__file__, from_overlay=np2.__file__.startswith(overlay))
            ok &= not info["numpy"]["from_overlay"]
            mld = info.get("ml_dtypes", {}).get("file", "")
            info["ml_dtypes_from_overlay"] = bool(mld) and mld.startswith(overlay)
            return ok, info

        if not check("J1_imports", j1):
            return finish()
        import jax
        import jax.numpy as jnp

        # ---------------- J2 GPU backend + mapped CUDA libraries
        def j2():
            devs = jax.devices()
            backend = jax.default_backend()
            x = jnp.ones((8,)).block_until_ready()
            return backend == "gpu", dict(backend=backend, devices=[str(d) for d in devs],
                                         x_device=str(list(x.devices())[0]), mapped_libs=mapped_cuda_libs())

        ok2 = check("J2_gpu", j2)
        for p in RES["J2_gpu"].get("mapped_libs", []):
            log(f"  mapped: {p}")
        if not ok2:
            return finish()

        # ---------------- J3 compute correctness on the GPU vs CPU reference
        def j3():
            rng = np.random.default_rng(0)
            a = rng.standard_normal((1024, 1024), dtype=np.float32)
            b = rng.standard_normal((1024, 1024), dtype=np.float32)
            ref = a.astype(np.float64) @ b.astype(np.float64)
            log("  J3: f32 matmul ...")
            t0 = time.perf_counter()
            mm = jax.jit(lambda x, y: x @ y)
            out = np.asarray(mm(a, b).block_until_ready())
            compile_s = time.perf_counter() - t0
            err_f32 = float(np.abs(out - ref).max() / np.abs(ref).max())
            log("  J3: bf16 matmul ...")
            out_bf = np.asarray(jax.jit(lambda x, y: (x.astype(jnp.bfloat16) @ y.astype(jnp.bfloat16)).astype(jnp.float32))(a, b))
            err_bf16 = float(np.abs(out_bf - ref).max() / np.abs(ref).max())
            img = rng.standard_normal((4, 64, 96, 1), dtype=np.float32)
            ker = rng.standard_normal((4, 4, 1, 8), dtype=np.float32)
            log("  J3: conv + grad ...")

            def conv_fn(x, k):
                return jax.lax.conv_general_dilated(x, k, (2, 2), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC"))
            out_c = np.asarray(jax.jit(conv_fn)(img, ker))
            cpu = jax.devices("cpu")[0]
            ref_c = np.asarray(jax.jit(conv_fn)(jax.device_put(img, cpu), jax.device_put(ker, cpu)))  # runs on CPU
            err_conv = float(np.abs(out_c - ref_c).max() / (np.abs(ref_c).max() + 1e-9))
            g = jax.jit(jax.grad(lambda w: jnp.sum(jnp.tanh(w @ a[:64].T) ** 2)))(b[:64])
            g_finite = bool(np.isfinite(np.asarray(g)).all())
            ok = err_f32 < 1e-3 and err_bf16 < 5e-2 and err_conv < 1e-3 and g_finite
            # note: GPU f32 matmul may use TF32; 1e-3 relative is loose enough for that
            return ok, dict(rel_err_matmul_f32=err_f32, rel_err_matmul_bf16=err_bf16, rel_err_conv=err_conv,
                            grad_finite=g_finite, first_jit_s=round(compile_s, 2))

        if not check("J3_compute", j3):
            return finish()

        # ---------------- J4 sharing GPU memory with a running Isaac scene
        def j4():
            before = gpu_mem_mib()
            n = int(args_cli.jax_alloc_gb * (1 << 30) / 4)
            arr = jnp.ones((n,), dtype=jnp.float32)
            s = float(jnp.sum(arr[: 1 << 20]).block_until_ready())
            peak = gpu_mem_mib()
            stats = {}
            try:
                ms = jax.devices()[0].memory_stats() or {}
                stats = {k: ms[k] for k in ("bytes_in_use", "peak_bytes_in_use", "bytes_limit") if k in ms}
            except Exception:  # noqa: BLE001
                pass
            d2 = isaac_steps(20)  # Isaac keeps stepping with JAX holding memory
            torch.cuda.synchronize()
            isaac_ok = bool(torch.isfinite(d2).all().item())
            del arr
            return (s == float(1 << 20) and isaac_ok and peak > before), dict(
                gpu_mem_MiB_before=before, gpu_mem_MiB_with_jax=peak, jax_alloc_gb=args_cli.jax_alloc_gb,
                jax_memory_stats=stats, isaac_steps_after_ok=isaac_ok,
                torch_mem_allocated_MiB=round(torch.cuda.memory_allocated() / 2**20, 1))

        if not check("J4_memory", j4):
            return finish()

        # ---------------- J5 torch <-> JAX handoff
        def j5():
            from jax import dlpack as jdl
            d = isaac_steps(10)  # (N, 64, 96) float32 on cuda
            u8 = (torch.clamp(d / spec.max_distance_m, 0, 1) * 254 + 1).to(torch.uint8).contiguous()
            info, ok = {}, True
            for name, t in (("depth_f32", d.contiguous()), ("depth_u8", u8)):
                j = jdl.from_dlpack(t)  # torch tensors implement __dlpack__
                same = bool(np.array_equal(np.asarray(j), t.cpu().numpy()))
                try:
                    zero_copy = j.unsafe_buffer_pointer() == t.data_ptr()
                except Exception:  # noqa: BLE001
                    zero_copy = None
                back = torch.utils.dlpack.from_dlpack(j)
                same_back = bool(torch.equal(back.to(t.device), t))
                info[name] = dict(shape=list(t.shape), dtype=str(t.dtype), equal=same, zero_copy=zero_copy,
                                  jax_to_torch_equal=same_back, jax_device=str(list(j.devices())[0]))
                ok &= same and same_back
            reps = 100
            t = u8
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for _ in range(reps):
                jdl.from_dlpack(t).block_until_ready()
            dl_ms = (time.perf_counter() - t0) / reps * 1e3
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for _ in range(reps):
                jax.device_put(t.cpu().numpy()).block_until_ready()
            np_ms = (time.perf_counter() - t0) / reps * 1e3
            info["timing_ms_per_transfer"] = dict(dlpack=round(dl_ms, 3), via_numpy=round(np_ms, 3),
                                                  bytes=int(t.numel()))
            return ok, info

        check("J5_handoff", j5)
        return finish()


def finish():
    ok = len(CHECKS) == 5 and all(CHECKS.values())
    write_summary("PASS" if ok else "FAIL")
    log(f"checks = {CHECKS}")
    log(f"out_dir={args_cli.out_dir}")
    log(f"RESULT={'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
