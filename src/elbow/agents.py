"""Builds PPO / Lattice-PPO agents with the Lattice authors' Elbow Pose hyperparameters.

Hyperparameters are copied from third_party/lattice_original/src/main_pose_elbow.py.
Methods:
- "ppo":          RecurrentPPO with independent Gaussian noise (the paper's PPO baseline)
- "lattice":      Lattice noise, not state-dependent (the authors' README example command)
- "lattice_sde":  state-dependent Lattice (gSDE-based), noise resampled every `sde_freq` steps
"""
from __future__ import annotations

import torch.nn as nn
from sb3_contrib import RecurrentPPO

from lattice_port.policies import LatticeRecurrentActorCriticPolicy

# From main_pose_elbow.py (Lattice commit 846d02f)
AUTHOR_PPO_KWARGS = dict(
    batch_size=32,
    n_steps=128,
    learning_rate=2.55673e-05,
    ent_coef=3.62109e-06,
    clip_range=0.3,
    gamma=0.99,
    gae_lambda=0.9,
    max_grad_norm=0.7,
    vf_coef=0.835671,
    n_epochs=10,
)

METHODS = ("ppo", "lattice", "lattice_sde")


def build_agent(method: str, env, seed: int, sde_freq: int = 1, log_std_init: float = 0.0,
                std_reg: float = 0.0, device: str = "cpu", ppo_overrides: dict | None = None):
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    use_lattice = method in ("lattice", "lattice_sde")
    use_sde = method == "lattice_sde"
    ppo_kwargs = dict(AUTHOR_PPO_KWARGS)
    ppo_kwargs.update(ppo_overrides or {})
    policy_kwargs = dict(
        use_lattice=use_lattice,
        use_expln=True,
        ortho_init=False,
        log_std_init=log_std_init,
        activation_fn=nn.ReLU,
        # Same network as the authors' net_arch=[dict(pi=[256, 256], vf=[256, 256])] (SB3 2.x format)
        net_arch=dict(pi=[256, 256], vf=[256, 256]),
        std_clip=(1e-3, 10),
        expln_eps=1e-6,
        full_std=False,
        std_reg=std_reg,
    )
    return RecurrentPPO(
        LatticeRecurrentActorCriticPolicy,
        env,
        use_sde=use_sde,
        sde_sample_freq=sde_freq,
        policy_kwargs=policy_kwargs,
        seed=seed,
        device=device,
        verbose=0,
        **ppo_kwargs,
    )
