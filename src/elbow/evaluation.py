"""Evaluation on a fixed set of targets, scored on task metrics (not on the training reward).

Every policy, whatever reward it was trained with, is evaluated on the same episodes
(environment seeds EVAL_SEED_BASE + i), with a deterministic policy and frozen
observation-normalisation statistics.
"""
from __future__ import annotations

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from elbow.env import POSE_THD, make_elbow_env

EVAL_SEED_BASE = 100_000
HOLD_LEVELS = (10, 25)


def _eval_env(train_vecnorm: VecNormalize) -> VecNormalize:
    env = VecNormalize(DummyVecEnv([lambda: make_elbow_env("dense")]), training=False,
                       norm_obs=train_vecnorm.norm_obs, norm_reward=False,
                       clip_obs=train_vecnorm.clip_obs)
    env.obs_rms = train_vecnorm.obs_rms.copy()
    return env


def evaluate(model, train_vecnorm: VecNormalize, n_episodes: int = 50,
             keep_trajectories: bool = False) -> dict:
    env = _eval_env(train_vecnorm)
    episodes, trajectories = [], []
    for i in range(n_episodes):
        env.seed(EVAL_SEED_BASE + i)
        obs = env.reset()
        lstm_state, start = None, np.ones((1,), dtype=bool)
        dists, efforts, angles, acts, streak, max_streak = [], [], [], [], 0, 0
        target = None
        for _ in range(1000):
            action, lstm_state = model.predict(obs, state=lstm_state, episode_start=start,
                                               deterministic=True)
            obs, _, done, infos = env.step(action)
            start = done
            info = infos[0]
            d = info["dist"]
            target = info["target"]
            dists.append(d)
            efforts.append(info["effort"])
            angles.append(info["angle"])
            if keep_trajectories:
                acts.append(env.venv.envs[0].unwrapped.data.act.copy())
            streak = streak + 1 if d < POSE_THD else 0
            max_streak = max(max_streak, streak)
            if done[0]:
                break
        dists = np.asarray(dists)
        ep = {
            "target": float(target),
            "solved_fraction": float(np.mean(dists < POSE_THD)),  # the paper's adjusted solved fraction
            "final_error": float(dists[-1]),
            "mean_error": float(np.mean(dists)),
            "dense_return": float(np.sum(-dists + (dists < POSE_THD))),
            "effort": float(np.mean(efforts)),
            "max_streak": int(max_streak),
        }
        for k in HOLD_LEVELS:
            ep[f"held_{k}"] = bool(max_streak >= k)
        episodes.append(ep)
        if keep_trajectories:
            trajectories.append({"target": float(target), "angle": np.asarray(angles),
                                 "act": np.asarray(acts)})
    env.close()
    summary = {k: float(np.mean([e[k] for e in episodes]))
               for k in episodes[0] if k != "target"}
    out = {"summary": summary, "episodes": episodes}
    if keep_trajectories:
        out["trajectories"] = trajectories
    return out
