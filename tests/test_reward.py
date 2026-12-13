"""Unit tests for the hold-time reward, using a scripted fake arm so the expected
rewards can be worked out by hand."""
import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from elbow.env import POSE_THD, ElbowRewardWrapper, make_elbow_env  # noqa: E402


class FakeArm(gym.Env):
    """Elbow angle follows a scripted list; target fixed at 1.0 rad; original reward = 7."""
    observation_space = gym.spaces.Box(-np.inf, np.inf, (1,))
    action_space = gym.spaces.Box(0, 1, (6,))

    def __init__(self, angles):
        self.angles, self.k = angles, 0
        self.data = SimpleNamespace(qpos=np.array([0.0]), act=np.zeros(6))
        self.target_jnt_value = np.array([1.0])

    def reset(self, seed=None, options=None):
        self.k = 0
        self.data.qpos[0] = 0.0
        return np.zeros(1), {}

    def step(self, action):
        self.data.qpos[0] = self.angles[self.k]
        self.k += 1
        return np.zeros(1), 7.0, False, self.k >= len(self.angles), {}


IN, OUT = 1.0 + POSE_THD / 2, 1.0 + 2 * POSE_THD  # inside / outside the 10 degree window


def rewards(angles, **kw):
    env = ElbowRewardWrapper(FakeArm(angles), **kw)
    env.reset()
    return [env.step(env.action_space.sample())[1] for _ in angles]


def test_dense_mode_keeps_original_reward():
    assert rewards([IN, OUT], reward_mode="dense") == [7.0, 7.0]


def test_hold_1_rewards_every_step_inside():
    assert rewards([OUT, IN, IN, OUT, IN], reward_mode="hold", hold_steps=1) == [0, 1, 1, 0, 1]


def test_hold_3_needs_three_consecutive_steps_and_resets_on_leaving():
    seq = [IN, IN, IN, IN, OUT, IN, IN, IN]
    assert rewards(seq, reward_mode="hold", hold_steps=3) == [0, 0, 1, 1, 0, 0, 0, 1]


def test_streak_resets_between_episodes():
    env = ElbowRewardWrapper(FakeArm([IN, IN]), reward_mode="hold", hold_steps=2)
    env.reset(); env.step(None); env.reset()
    assert env.step(None)[1] == 0.0


def test_invalid_settings_rejected():
    with pytest.raises(ValueError):
        ElbowRewardWrapper(FakeArm([IN]), reward_mode="sparse")
    with pytest.raises(ValueError):
        ElbowRewardWrapper(FakeArm([IN]), reward_mode="hold", hold_steps=0)


def test_real_env_matches_paper_setup():
    env = make_elbow_env("dense")
    u = env.unwrapped
    starts = []
    for s in range(3):
        env.reset(seed=s)
        starts.append(float(u.data.qpos[0]))
    assert starts == [starts[0]] * 3, "Lattice used reset_type='init': same start pose every episode"
    assert u.pose_thd == pytest.approx(0.175)
    assert env.observation_space.shape == (9,)
    assert env.action_space.shape == (6,)
    n, done = 0, False
    while not done:
        _, _, te, tr, _ = env.step(env.action_space.sample()); n += 1; done = te or tr
    assert n == 100


def test_real_env_dense_reward_is_lattice_formula():
    env = make_elbow_env("dense")
    env.reset(seed=0)
    for _ in range(20):
        _, r, _, _, info = env.step(env.action_space.sample())
        d = info["dist"]
        assert r == pytest.approx(-d + float(d < POSE_THD), abs=1e-6)
