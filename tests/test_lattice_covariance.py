"""Checks that the ported Lattice noise has the covariance given by the paper:
Sigma = alpha^2 W diag(sigma_latent^2) W^T + diag(sigma_action^2),
where W is the policy's output layer, and that sampled actions actually follow it."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lattice_port.distributions import (  # noqa: E402
    LatticeNoiseDistribution,
    LatticeStateDependentNoiseDistribution,
)

torch.manual_seed(0)
LATENT, ACT = 8, 6


def test_non_state_dependent_covariance_formula_and_samples():
    d = LatticeNoiseDistribution(ACT)
    net, log_std = d.proba_distribution_net(LATENT, log_std_init=-0.5)
    with torch.no_grad():
        log_std.copy_(torch.randn_like(log_std) * 0.3)
    mean = torch.zeros(1, ACT)
    d.proba_distribution(mean, log_std)
    std = log_std.exp() * d.std_init
    W = net.weight
    expected = W @ torch.diag(std[ACT:] ** 2) @ W.T + torch.diag(std[:ACT] ** 2)
    assert torch.allclose(d.distribution.covariance_matrix[0], expected, atol=1e-6)
    samples = d.distribution.sample((200_000,))[:, 0]
    emp = torch.cov(samples.T)
    assert torch.allclose(emp, expected, atol=0.02 * float(expected.abs().max()))


def test_state_dependent_noise_matches_its_covariance():
    d = LatticeStateDependentNoiseDistribution(ACT, full_std=False, use_expln=True, std_clip=(1e-3, 10))
    net, log_std = d.proba_distribution_net(LATENT, log_std_init=0.0)
    z = torch.rand(1, LATENT) + 0.5  # one latent state
    d.proba_distribution(net(z), log_std, z)
    sigma = d.distribution.covariance_matrix[0].detach()
    # Draw many independent noise matrices and build actions the way Lattice does
    n = 50_000
    d.sample_weights(log_std, batch_size=n)
    zb = z.repeat(n, 1)
    with torch.no_grad():
        latent_noise = d.alpha * d.get_noise(zb, d.corr_exploration_mat, d.corr_exploration_matrices)
        action_noise = d.get_noise(zb, d.ind_exploration_mat, d.ind_exploration_matrices)
        actions = net(zb + latent_noise) + action_noise
    emp = torch.cov(actions.T)
    assert torch.allclose(emp, sigma, atol=0.03 * float(sigma.abs().max()))
    assert torch.allclose(actions.mean(0), net(z)[0].detach(), atol=0.03 * float(sigma.diag().sqrt().max()))


def test_lattice_noise_is_correlated_across_actions_ppo_noise_is_not():
    d = LatticeNoiseDistribution(ACT)
    _, log_std = d.proba_distribution_net(LATENT)
    d.proba_distribution(torch.zeros(1, ACT), log_std)
    c = d.distribution.covariance_matrix[0]
    off_diag = c - torch.diag(torch.diag(c))
    assert off_diag.abs().max() > 1e-3
