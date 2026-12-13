"""Analyses that need the trained models (run once after training, before build_paper_assets.py).

Usage:
    python scripts/analyse_policies.py            # main study
    python scripts/analyse_policies.py --pilot    # pilot runs only

Writes to results/derived/:
- reference_baselines.json : random-action and zero-action policies on the fixed evaluation set
  (Section 8 of the brief: the scaled agent must do better than a random baseline)
- policy_noise.csv          : per run, the exploration noise of the untrained and the trained policy
  on the same states: noise size per muscle, mean |correlation| between muscles, and the mean
  correlation within flexors, within extensors and between flexors and extensors (synergy structure)
- policy_noise_matrices.npz : the mean 6x6 noise-correlation matrix per run (untrained and trained)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from sb3_contrib import RecurrentPPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402

from elbow.agents import build_agent  # noqa: E402
from elbow.analysis import PILOT_SEED, RUN_RE  # noqa: E402
from elbow.env import make_elbow_env  # noqa: E402
from elbow.evaluation import EVAL_SEED_BASE, evaluate_fn  # noqa: E402

EXT, FLEX = [0, 1, 2], [3, 4, 5]  # TRIlong TRIlat TRImed | BIClong BICshort BRA
N_EPISODES = 10


def reference_baselines(out: Path, n_episodes=50):
    space = make_elbow_env("dense").action_space
    rng = np.random.default_rng(0)
    rand = evaluate_fn(lambda o, s, st: (rng.uniform(space.low, space.high, (1,) + space.shape), s), None, n_episodes)
    zero = evaluate_fn(lambda o, s, st: (np.zeros((1,) + space.shape), s), None, n_episodes)
    res = {"random_actions": rand["summary"], "zero_actions": zero["summary"], "n_episodes": n_episodes}
    (out / "reference_baselines.json").write_text(json.dumps(res, indent=1))
    print("reference baselines:", {k: round(v["solved_fraction"], 3) for k, v in res.items() if isinstance(v, dict)})


def noise_stats(policy, obs_seq, starts):
    """Action-noise covariance of `policy` along a sequence of normalised observations."""
    state = None
    covs = []
    with torch.no_grad():
        for obs, start in zip(obs_seq, starts):
            o = torch.as_tensor(obs, dtype=torch.float32)
            if state is None:
                n = policy.lstm_hidden_state_shape
                state = (torch.zeros(n[0], 1, n[2]), torch.zeros(n[0], 1, n[2]))
            dist, state = policy.get_distribution(o, state, torch.as_tensor([float(start)]))
            d = dist.distribution
            cov = d.covariance_matrix[0] if hasattr(d, "covariance_matrix") else torch.diag(d.stddev[0] ** 2)
            covs.append(cov.numpy())
    covs = np.array(covs)
    sd = np.sqrt(np.einsum("nii->ni", covs))
    corr = covs / (sd[:, :, None] * sd[:, None, :])
    c = corr.mean(0)
    off = ~np.eye(6, dtype=bool)
    block = lambda a, b: float(np.mean([c[i, j] for i in a for j in b if i != j]))  # noqa: E731
    return {"noise_sd": float(sd.mean()), "mean_abs_corr": float(np.abs(corr[:, off]).mean()),
            "corr_flex_flex": block(FLEX, FLEX), "corr_ext_ext": block(EXT, EXT),
            "corr_flex_ext": block(FLEX, EXT)}, c


def analyse_run(d: Path):
    cfg = yaml.safe_load(open(d / "config.yaml"))
    seed = int(RUN_RE.match(d.name).group(3))
    venv = VecNormalize.load(str(d / "vecnormalize.pkl"), DummyVecEnv([lambda: make_elbow_env("dense")]))
    venv.training, venv.norm_reward = False, False
    trained = RecurrentPPO.load(d / "model.zip", device="cpu")
    untrained = build_agent(cfg["method"], venv, seed=seed, sde_freq=cfg.get("sde_freq", 1),
                            log_std_init=cfg.get("log_std_init", 0.0))
    # States visited by the trained policy on the first evaluation episodes
    obs_seq, starts = [], []
    for ep in range(N_EPISODES):
        venv.seed(EVAL_SEED_BASE + ep)
        obs, state, start = venv.reset(), None, np.ones((1,), bool)
        for _ in range(100):
            obs_seq.append(obs.copy()); starts.append(bool(start[0]))
            a, state = trained.predict(obs, state=state, episode_start=start, deterministic=True)
            obs, _, done, _ = venv.step(a)
            start = done
            if done[0]:
                break
    if cfg["method"] in ("lattice_sde",):
        for p in (trained.policy, untrained.policy):
            p.reset_noise(1)
    s_un, c_un = noise_stats(untrained.policy, obs_seq, starts)
    s_tr, c_tr = noise_stats(trained.policy, obs_seq, starts)
    return s_un, s_tr, c_un, c_tr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--raw", default=str(ROOT / "results" / "raw"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    out = ROOT / "results" / ("derived_pilot" if args.pilot else "derived")
    out.mkdir(parents=True, exist_ok=True)
    reference_baselines(out)
    rows, mats = [], {}
    for d in sorted(Path(args.raw).iterdir()):
        m = RUN_RE.match(d.name)
        if not m or not (d / "model.zip").exists() or (int(m.group(3)) == PILOT_SEED) != args.pilot:
            continue
        s_un, s_tr, c_un, c_tr = analyse_run(d)
        row = {"run": d.name, "condition": m.group(1), "method": m.group(2), "seed": int(m.group(3))}
        row.update({f"untrained_{k}": v for k, v in s_un.items()})
        row.update({f"trained_{k}": v for k, v in s_tr.items()})
        rows.append(row)
        mats[f"{d.name}__untrained"], mats[f"{d.name}__trained"] = c_un, c_tr
        print(d.name, {k: round(v, 3) for k, v in row.items() if isinstance(v, float)})
    if rows:
        with open(out / "policy_noise.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        np.savez_compressed(out / "policy_noise_matrices.npz", **mats)
    print("written to", out)


if __name__ == "__main__":
    main()
