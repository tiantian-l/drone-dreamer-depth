"""Official DreamerV3 training loop for one batched env (NavVecEnv).

Mirrors third_party/dreamerv3/embodied/run/train.py (upstream e01491f) step for step; the only structural change is
that embodied.Driver (one env object per index) is replaced by a loop over our single batched env. Per env index the
transition handed to replay.add / logfn is exactly what Driver would build: obs + masked actions + policy outs + logs.
Agent, replay, stream and logger come unchanged from dreamerv3/main.py (make_replay, make_stream, make_logger).

Needs jax, elements, embodied, dreamerv3 importable (the caller puts the overlay and third_party/dreamerv3 on
sys.path first).
"""

from __future__ import annotations

import collections
import os
import pathlib
import subprocess
import time

import numpy as np

REQUIRED_XLA_FLAGS = ("--xla_gpu_enable_triton_gemm=false",)


def install_xla_flag_patch(log=print):
    """embodied.jax.internal.setup() overwrites XLA_FLAGS before the JAX backend starts; with platform 'cuda' it does
    not add the triton-gemm flag that the RTX 5090 (sm_120) needs with jax 0.4.33 (V5b-0: Triton crash in the bf16
    GEMM autotuner). Wrap setup so the required flags are appended after it ran. No change to the submodule."""
    import embodied.jax.internal as internal
    if getattr(internal.setup, "_ddd_patched", False):
        return
    orig = internal.setup

    def setup(*args, **kwargs):
        orig(*args, **kwargs)
        flags = os.environ.get("XLA_FLAGS", "")
        for f in REQUIRED_XLA_FLAGS:
            if f not in flags:
                flags = (flags + " " + f).strip()
        os.environ["XLA_FLAGS"] = flags
        log(f"XLA_FLAGS after embodied setup: {flags}")

    setup._ddd_patched = True
    internal.setup = setup


def load_config(dreamer_root: str, our_yaml: str, names: list[str], argv: list[str]):
    """defaults -> each name in ``names`` (looked up in upstream configs.yaml, then in our yaml) -> CLI overrides
    (elements flag syntax, e.g. --run.train_ratio 256 --batch_size 8)."""
    import elements
    import ruamel.yaml as yaml
    up = yaml.YAML(typ="safe").load(elements.Path(pathlib.Path(dreamer_root) / "dreamerv3" / "configs.yaml").read())
    ours = yaml.YAML(typ="safe").load(pathlib.Path(our_yaml).read_text())
    config = elements.Config(up["defaults"])
    for name in names:
        block = ours[name] if name in ours else up[name]
        config = config.update(block)
    config = elements.Flags(config).parse(argv)
    config = config.update(logdir=config.logdir.format(timestamp=elements.timestamp()))
    return config


def make_agent(config, obs_space, act_space):
    from dreamerv3.agent import Agent
    import elements
    obs_space = {k: v for k, v in obs_space.items() if not k.startswith("log/")}
    act_space = {k: v for k, v in act_space.items() if k != "reset"}
    return Agent(obs_space, act_space, elements.Config(
        **config.agent,
        logdir=config.logdir,
        seed=config.seed,
        jax=config.jax,
        batch_size=config.batch_size,
        batch_length=config.batch_length,
        replay_context=config.replay_context,
        report_length=config.report_length,
        replica=config.replica,
        replicas=config.replicas,
    ))


def gpu_mem_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.split()
        return float(out[0])
    except Exception:
        return -1.0


def train(env, config, max_minutes: float = 0.0, log=print, extra_info: dict | None = None):
    """Run embodied.run.train semantics on the batched env. Returns a summary dict."""
    import elements
    import embodied
    from functools import partial as bind
    from dreamerv3 import main as dmain

    args = config.run
    logdir = elements.Path(config.logdir)
    logdir.mkdir()
    config.save(logdir / "config.yaml")

    n = env.n
    obs_space, act_space = env.obs_space, env.act_space
    agent = make_agent(config, obs_space, act_space)
    replay = dmain.make_replay(config, "replay")
    logger = dmain.make_logger(config)

    step = logger.step
    usage = elements.Usage(**args.usage)
    train_agg = elements.Agg()
    epstats = elements.Agg()
    episodes = collections.defaultdict(elements.Agg)
    policy_fps = elements.FPS()
    train_fps = elements.FPS()

    batch_steps = config.batch_size * config.batch_length
    should_train = elements.when.Ratio(args.train_ratio / batch_steps)
    should_log = embodied.LocalClock(args.log_every)
    should_report = embodied.LocalClock(args.report_every)
    should_save = embodied.LocalClock(args.save_every)
    outcome_counts = collections.Counter()
    n_episodes = [0]

    def logfn(tran, worker):  # same as embodied/run/train.py
        episode = episodes[worker]
        tran["is_first"] and episode.reset()
        episode.add("score", tran["reward"], agg="sum")
        episode.add("length", 1, agg="sum")
        episode.add("rewards", tran["reward"], agg="stack")
        for key, value in tran.items():
            if value.dtype == np.uint8 and value.ndim == 3:
                if worker == 0:
                    episode.add(f"policy_{key}", value, agg="stack")
            elif key.startswith("log/"):
                assert value.ndim == 0, (key, value.shape, value.dtype)
                episode.add(key + "/avg", value, agg="avg")
                episode.add(key + "/max", value, agg="max")
                episode.add(key + "/sum", value, agg="sum")
        if tran["is_last"]:
            for k in ("success", "collision", "crash", "timeout"):
                if tran[f"log/{k}"] > 0.5:
                    outcome_counts[k] += 1
            n_episodes[0] += 1
            result = episode.result()
            logger.add({"score": result.pop("score"), "length": result.pop("length")}, prefix="episode")
            rew = result.pop("rewards")
            if len(rew) > 1:
                result["reward_rate"] = (np.abs(rew[1:] - rew[:-1]) >= 0.01).mean()
            epstats.add(result)

    stream_train = iter(agent.stream(dmain.make_stream(config, replay, "train")))
    stream_report = iter(agent.stream(dmain.make_stream(config, replay, "report")))
    carry_train = [agent.init_train(config.batch_size)]
    carry_report = agent.init_report(config.batch_size)

    cp = elements.Checkpoint(logdir / "ckpt")
    cp.step = step
    cp.agent = agent
    cp.replay = replay
    if args.from_checkpoint:
        elements.checkpoint.load(args.from_checkpoint, dict(agent=bind(agent.load, regex=args.from_checkpoint_regex)))
    cp.load_or_save()

    # Driver.reset: zero actions, reset all envs on the first step
    acts = {k: np.zeros((n,) + v.shape, v.dtype) for k, v in act_space.items()}
    acts["reset"] = np.ones(n, bool)
    carry = agent.init_policy(n)
    policy_keys = [k for k in obs_space if not k.startswith("log/")]

    log(f"Start training loop: envs={n} train_ratio={args.train_ratio} batch={config.batch_size}x"
        f"{config.batch_length} -> {n * args.train_ratio / batch_steps:.2f} updates per env step batch")
    t_start = time.time()
    t_env = t_pol = t_add = t_train = 0.0
    n_vec = n_upd = n_upd_win = 0
    first_update_s = None
    while step < args.steps:
        if max_minutes and (time.time() - t_start) > max_minutes * 60:
            log(f"max_minutes={max_minutes} reached")
            break
        t0 = time.perf_counter()
        obs = env.step(acts)
        t1 = time.perf_counter()
        logs = {k: v for k, v in obs.items() if k.startswith("log/")}
        pobs = {k: obs[k] for k in policy_keys}
        carry, pacts, outs = agent.policy(carry, pobs, mode="train")
        assert all(k not in pacts for k in outs), (list(outs.keys()), list(pacts.keys()))
        if pobs["is_last"].any():
            mask = ~pobs["is_last"]
            pacts = {k: v * mask.reshape((-1,) + (1,) * (v.ndim - 1)).astype(v.dtype) for k, v in pacts.items()}
        acts = {**pacts, "reset": pobs["is_last"].copy()}
        t2 = time.perf_counter()
        trans = {**pobs, **pacts, **outs, **logs}
        for i in range(n):
            trn = elements.tree.map(lambda x: x[i], trans)
            replay.add(trn, i)
            logfn(trn, i)
        step.increment(n)
        policy_fps.step(n)
        t3 = time.perf_counter()
        if len(replay) >= batch_steps:
            for _ in range(should_train(step)):
                batch = next(stream_train)
                carry_train[0], touts, mets = agent.train(carry_train[0], batch)
                train_fps.step(batch_steps)
                if "replay" in touts:
                    replay.update(touts["replay"])
                train_agg.add(mets, prefix="train")
                n_upd += 1
                n_upd_win += 1
                if first_update_s is None:
                    first_update_s = time.time() - t_start
                    log(f"first train update after {first_update_s:.1f} s (includes compile), "
                        f"replay items={len(replay)}")
        t4 = time.perf_counter()
        t_env += t1 - t0
        t_pol += t2 - t1
        t_add += t3 - t2
        t_train += t4 - t3
        n_vec += 1

        if should_report(step) and len(replay):
            agg = elements.Agg()
            for _ in range(config.consec_report * args.report_batches):
                carry_report, mets = agent.report(carry_report, next(stream_report))
                agg.add(mets)
            logger.add(agg.result(), prefix="report")

        if should_log(step):
            perf_now = {
                "env_ms": 1e3 * t_env / max(n_vec, 1),
                "policy_ms": 1e3 * t_pol / max(n_vec, 1),
                "replay_add_ms": 1e3 * t_add / max(n_vec, 1),
                "train_ms_per_vec_step": 1e3 * t_train / max(n_vec, 1),
                "train_ms_per_update": 1e3 * t_train / max(n_upd_win, 1),
                "updates": n_upd,
                "gpu_mem_MiB": gpu_mem_mib(),
                "wall_min": (time.time() - t_start) / 60,
                "episodes": n_episodes[0],
            }
            for k in ("success", "collision", "crash", "timeout"):
                perf_now[f"outcome_{k}"] = outcome_counts[k]
            logger.add(perf_now, prefix="perf")
            log("step={} eps={} | env {:.1f} ms, policy {:.1f} ms, add {:.1f} ms, train {:.1f} ms/vec-step "
                "({:.0f} ms/update, {} updates) | gpu {:.0f} MiB | outcomes {}".format(
                    int(step), n_episodes[0], perf_now["env_ms"], perf_now["policy_ms"], perf_now["replay_add_ms"],
                    perf_now["train_ms_per_vec_step"], perf_now["train_ms_per_update"], n_upd,
                    perf_now["gpu_mem_MiB"], dict(outcome_counts)))
            t_env = t_pol = t_add = t_train = 0.0
            n_vec = n_upd_win = 0
            logger.add(train_agg.result())
            logger.add(epstats.result(), prefix="epstats")
            logger.add(replay.stats(), prefix="replay")
            logger.add(usage.stats(), prefix="usage")
            logger.add({"fps/policy": policy_fps.result()})
            logger.add({"fps/train": train_fps.result()})
            logger.add({"timer": elements.timer.stats()["summary"]})
            logger.write()

        if should_save(step):
            cp.save()

    cp.save()
    logger.close()
    summary = dict(steps=int(step), episodes=n_episodes[0], outcomes=dict(outcome_counts), updates_total=n_upd,
                   first_update_s=first_update_s, wall_min=(time.time() - t_start) / 60, logdir=str(logdir))
    if extra_info:
        summary.update(extra_info)
    return summary
