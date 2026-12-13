"""Training-time logging: where the arm goes during exploration, and learning curves.

ExplorationLogger records, for every block of `log_every` environment steps:
- a histogram of the elbow angles visited (state-space coverage),
- the fraction of training episodes that reached the target window at least once,
- the mean step at which an episode first reached the window (time to first success),
- the fraction of episodes that held the window for 10 and 25 consecutive steps.
EvalCurve evaluates the current policy on the fixed evaluation set every `eval_every` steps.
"""
from __future__ import annotations

import csv
import time

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from elbow.env import POSE_THD
from elbow.evaluation import evaluate

ANGLE_BINS = np.linspace(0.0, 2.27, 46)  # elbow range in about 3 degree bins


class ExplorationLogger(BaseCallback):
    def __init__(self, out_path: str, log_every: int = 20_000):
        super().__init__()
        self.out_path, self.log_every = out_path, log_every
        self.blocks = []
        self._reset_block()

    def _reset_block(self):
        self.hist = np.zeros(len(ANGLE_BINS) - 1, dtype=np.int64)
        self.ep_reached, self.ep_first, self.ep_hold10, self.ep_hold25 = [], [], [], []

    def _on_training_start(self):
        n = self.training_env.num_envs
        self.t = np.zeros(n, dtype=int)
        self.first = np.full(n, -1)
        self.streak = np.zeros(n, dtype=int)
        self.maxstreak = np.zeros(n, dtype=int)
        self.block_start = 0

    def _on_step(self) -> bool:
        infos, dones = self.locals["infos"], self.locals["dones"]
        for i, info in enumerate(infos):
            if "angle" not in info:
                continue
            self.hist += np.histogram([info["angle"]], bins=ANGLE_BINS)[0]
            inside = info["dist"] < POSE_THD
            if inside and self.first[i] < 0:
                self.first[i] = self.t[i]
            self.streak[i] = self.streak[i] + 1 if inside else 0
            self.maxstreak[i] = max(self.maxstreak[i], self.streak[i])
            self.t[i] += 1
            if dones[i]:
                self.ep_reached.append(self.first[i] >= 0)
                if self.first[i] >= 0:
                    self.ep_first.append(self.first[i])
                self.ep_hold10.append(self.maxstreak[i] >= 10)
                self.ep_hold25.append(self.maxstreak[i] >= 25)
                self.t[i], self.first[i], self.streak[i], self.maxstreak[i] = 0, -1, 0, 0
        if self.num_timesteps - self.block_start >= self.log_every:
            self._close_block()
        return True

    def _close_block(self):
        self.blocks.append({
            "timesteps": self.num_timesteps,
            "hist": self.hist.copy(),
            "frac_reached": float(np.mean(self.ep_reached)) if self.ep_reached else np.nan,
            "mean_first_success_step": float(np.mean(self.ep_first)) if self.ep_first else np.nan,
            "frac_hold10": float(np.mean(self.ep_hold10)) if self.ep_hold10 else np.nan,
            "frac_hold25": float(np.mean(self.ep_hold25)) if self.ep_hold25 else np.nan,
        })
        self.block_start = self.num_timesteps
        self._reset_block()

    def _on_training_end(self):
        if self.hist.sum() > 0:
            self._close_block()
        np.savez_compressed(
            self.out_path,
            angle_bins=ANGLE_BINS,
            timesteps=np.array([b["timesteps"] for b in self.blocks]),
            hist=np.stack([b["hist"] for b in self.blocks]) if self.blocks else np.zeros((0, 45)),
            **{k: np.array([b[k] for b in self.blocks]) for k in
               ("frac_reached", "mean_first_success_step", "frac_hold10", "frac_hold25")},
        )


class EvalCurve(BaseCallback):
    def __init__(self, out_csv: str, eval_every: int = 20_000, n_episodes: int = 20):
        super().__init__()
        self.out_csv, self.eval_every, self.n_episodes = out_csv, eval_every, n_episodes
        self.next_eval = eval_every
        self.rows = []

    def _evaluate(self):
        t = time.time()
        s = evaluate(self.model, self.model.get_vec_normalize_env(), self.n_episodes)["summary"]
        s.update(timesteps=self.num_timesteps, eval_seconds=time.time() - t)
        self.rows.append(s)
        with open(self.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            w.writeheader()
            w.writerows(self.rows)

    def _on_training_start(self):
        self._evaluate()  # performance before any training

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            self._evaluate()
            self.next_eval += self.eval_every
        return True
