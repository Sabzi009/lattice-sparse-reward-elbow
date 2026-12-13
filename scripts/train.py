"""Train one run from a configuration file.

Usage:
    python scripts/train.py --config configs/dense_ppo.yaml --seed 0

Writes results/raw/<config name>_s<seed>/ containing: the config used, run metadata
(software versions, hardware, git commit, wall time), episode logs, the evaluation
learning curve, exploration logs, the final evaluation and the trained model.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402

from elbow.agents import build_agent  # noqa: E402
from elbow.callbacks import EvalCurve, ExplorationLogger  # noqa: E402
from elbow.env import make_elbow_env  # noqa: E402
from elbow.evaluation import evaluate  # noqa: E402

PACKAGES = ["myosuite", "mujoco", "gymnasium", "stable-baselines3", "sb3-contrib", "torch", "numpy"]


def git_state():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--", "src", "scripts", "configs"],
                                             cwd=ROOT, text=True).strip())
        return commit, dirty
    except Exception:
        return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default=str(ROOT / "results" / "raw"))
    ap.add_argument("--timesteps", type=int, default=None, help="override, for quick tests only")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    allowed = cfg["seeds"] + cfg.get("pilot_seeds", [])
    if args.seed not in allowed:
        sys.exit(f"seed {args.seed} is not in the config's pre-registered seeds {allowed}")
    total = args.timesteps or cfg["total_timesteps"]
    run_id = f"{cfg['name']}_s{args.seed}" + ("" if args.timesteps is None else f"_test{total}")
    out = Path(args.out) / run_id
    if (out / "final_eval.json").exists():
        sys.exit(f"{out} already has results; refusing to overwrite")
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, out / "config.yaml")

    torch.set_num_threads(cfg.get("torch_threads", 1))
    commit, dirty = git_state()
    meta = {
        "run_id": run_id, "seed": args.seed, "total_timesteps": total,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit, "git_uncommitted_changes": dirty,
        "python": sys.version.split()[0], "platform": platform.platform(),
        "machine": platform.machine(), "processor": platform.processor(), "cpu_count": os.cpu_count(),
        "packages": {p: metadata.version(p) for p in PACKAGES},
    }

    def make(i):
        def f():
            env = make_elbow_env(cfg["reward_mode"], cfg.get("hold_steps", 1))
            return Monitor(env, str(out / f"monitor_env{i}"))
        return f

    venv = VecNormalize(DummyVecEnv([make(i) for i in range(cfg.get("n_envs", 16))]))
    venv.seed(args.seed)
    model = build_agent(cfg["method"], venv, seed=args.seed, sde_freq=cfg.get("sde_freq", 1),
                        log_std_init=cfg.get("log_std_init", 0.0))
    callbacks = [
        ExplorationLogger(str(out / "exploration.npz"), cfg.get("log_every", 20_000)),
        EvalCurve(str(out / "eval_curve.csv"), cfg.get("eval_every", 20_000), cfg.get("eval_episodes", 20)),
    ]
    t0 = time.time()
    model.learn(total_timesteps=total, callback=callbacks)
    meta["train_seconds"] = time.time() - t0

    final = evaluate(model, venv, cfg.get("final_eval_episodes", 50), keep_trajectories=True)
    traj = final.pop("trajectories")
    np.savez_compressed(out / "final_trajectories.npz",
                        target=np.array([t["target"] for t in traj]),
                        angle=np.stack([t["angle"] for t in traj]),
                        act=np.stack([t["act"] for t in traj]))
    (out / "final_eval.json").write_text(json.dumps(final, indent=1))
    model.save(out / "model.zip")
    venv.save(str(out / "vecnormalize.pkl"))
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
    meta["total_seconds"] = time.time() - t0
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({"run_id": run_id, **final["summary"], "minutes": round(meta["total_seconds"] / 60, 1)}))


if __name__ == "__main__":
    main()
