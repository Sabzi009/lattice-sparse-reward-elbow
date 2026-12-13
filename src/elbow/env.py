"""Elbow Pose environment with the reward conditions used in this project.

Everything except the reward is the MyoSuite task `myoElbowPose1D6MRandom-v0` with the
setting the Lattice authors used (`reset_type="init"`: every episode starts from the same
pose). The reward conditions are:

- "dense": the Lattice paper's reward, computed by MyoSuite with the authors' weights
  (pose 1, bonus 0, penalty 1, act_reg 0, solved 1). Per step this is
  -|target - angle| + 1 if |target - angle| < 0.175 rad.
- "hold": 1 on every step on which the elbow has been within `window_rad` of the target
  for at least `hold_steps` consecutive steps, otherwise 0. `hold_steps=1` means
  "reward whenever inside the window".

The hold reward is computed here from the joint angle, not taken from MyoSuite's reward
terms, so it does not depend on the MyoSuite version.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from myosuite import make_env

ENV_ID = "myoElbowPose1D6MRandom-v0"
POSE_THD = 0.175  # rad, the paper's success threshold for Elbow Pose (about 10 degrees)

# Reward weights from third_party/lattice_original/src/main_pose_elbow.py
LATTICE_DENSE_WEIGHTS = {
    "pose": 1, "bonus": 0, "penalty": 1, "act_reg": 0, "solved": 1, "done": 0, "sparse": 0,
}


class ElbowRewardWrapper(gym.Wrapper):
    """Replaces the reward according to the chosen condition and adds state to `info`."""

    def __init__(self, env: gym.Env, reward_mode: str = "dense", hold_steps: int = 1,
                 window_rad: float = POSE_THD):
        super().__init__(env)
        if reward_mode not in ("dense", "hold"):
            raise ValueError(f"unknown reward_mode {reward_mode!r}")
        if reward_mode == "hold" and hold_steps < 1:
            raise ValueError("hold_steps must be >= 1")
        self.reward_mode = reward_mode
        self.hold_steps = hold_steps
        self.window_rad = window_rad
        self._streak = 0

    def _state(self):
        u = self.env.unwrapped
        angle = float(u.data.qpos[0])
        target = float(np.squeeze(u.target_jnt_value))
        return angle, target, abs(target - angle), u.data.act.copy()

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._streak = 0
        angle, target, dist, act = self._state()
        info.update(angle=angle, target=target, dist=dist)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        angle, target, dist, act = self._state()
        inside = dist < self.window_rad
        self._streak = self._streak + 1 if inside else 0
        if self.reward_mode == "hold":
            reward = float(self._streak >= self.hold_steps)
        info.update(angle=angle, target=target, dist=dist, inside=inside,
                    streak=self._streak, effort=float(np.mean(act)),
                    success_pose=dist < POSE_THD)
        return obs, float(reward), terminated, truncated, info


def make_elbow_env(reward_mode: str = "dense", hold_steps: int = 1,
                   window_rad: float = POSE_THD) -> gym.Env:
    env = make_env(ENV_ID, reset_type="init", weighted_reward_keys=LATTICE_DENSE_WEIGHTS)
    return ElbowRewardWrapper(env, reward_mode=reward_mode, hold_steps=hold_steps,
                              window_rad=window_rad)
