"""How much of Lattice's exploration noise is the correlated, latent part? (needs the trained models)

Lattice's action noise has covariance  Sigma = L + D,  where L = alpha^2 W Sigma_z W^T comes from the noise on
the last hidden layer (the only source of correlation between muscles) and D is diagonal (independent noise on
each muscle). A low correlation between muscles can therefore mean either
  (a) W never learned coordinated muscle patterns: L itself is barely correlated, or
  (b) L is correlated but small next to D, so it is diluted in the total.
This script separates the two, for every Lattice run, on the same states as scripts/analyse_policies.py:
  latent_share       mean over states and muscles of diag(L) / diag(Sigma): the share of each muscle's noise
                     variance that comes from the latent term
  latent_only_corr   mean |L_ij| / sqrt(L_ii L_jj) over muscle pairs: the correlation the latent term alone
                     would give (the structure of W)
  total_corr         mean |Sigma_ij| / sqrt(Sigma_ii Sigma_jj): must equal mean_abs_corr in policy_noise.csv
                     (a check that both scripts measure the same thing)
All three are computed exactly from the noise distribution, not from samples.

Usage:  python scripts/analyse_latent_share.py      (writes results/derived/latent_share.csv)
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from sb3_contrib import RecurrentPPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402

from analyse_policies import N_EPISODES  # noqa: E402  (same states as the main noise analysis)
from elbow.agents import build_agent  # noqa: E402
from elbow.analysis import PILOT_SEED, RUN_RE  # noqa: E402
from elbow.env import make_elbow_env  # noqa: E402
from elbow.evaluation import EVAL_SEED_BASE  # noqa: E402
from lattice_port.distributions import LatticeNoiseDistribution, LatticeStateDependentNoiseDistribution  # noqa: E402


def split_covariance(policy, obs_seq, starts):
    """Total covariance and its independent (diagonal) part, state by state."""
    state, out = None, []
    ad = policy.action_dist
    with torch.no_grad():
        for obs, start in zip(obs_seq, starts):
            o = torch.as_tensor(obs, dtype=torch.float32)
            if state is None:
                n = policy.lstm_hidden_state_shape
                state = (torch.zeros(n[0], 1, n[2]), torch.zeros(n[0], 1, n[2]))
            dist, state = policy.get_distribution(o, state, torch.as_tensor([float(start)]))
            total = dist.distribution.covariance_matrix[0]
            if isinstance(ad, LatticeStateDependentNoiseDistribution):
                _, ind_std = ad.get_std(policy.log_std)
                diag = (torch.mm(ad._latent_sde ** 2, ind_std ** 2) + ad.std_reg ** 2)[0]
            elif isinstance(ad, LatticeNoiseDistribution):
                std = policy.log_std.exp() * ad.std_init
                diag = std[: ad.action_dim] ** 2
            else:
                raise TypeError("not a Lattice policy")
            out.append((total.numpy(), diag.numpy()))
    return out


def stats(pairs):
    off = ~np.eye(6, dtype=bool)
    share, lat_corr, tot_corr = [], [], []
    for total, diag in pairs:
        latent = total.copy()
        latent[np.diag_indices(6)] -= diag
        ld, td = np.clip(np.diag(latent), 1e-12, None), np.diag(total)
        share.append(ld / td)
        lat_corr.append(np.abs(latent / np.sqrt(np.outer(ld, ld)))[off])
        tot_corr.append(np.abs(total / np.sqrt(np.outer(td, td)))[off])
    return float(np.mean(share)), float(np.mean(lat_corr)), float(np.mean(tot_corr))


def states(trained, venv):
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
    return obs_seq, starts


def main():
    torch.set_num_threads(1)
    rows = []
    for d in sorted((ROOT / "results" / "raw").iterdir()):
        m = RUN_RE.match(d.name)
        if not m or m.group(2) not in ("lattice", "lattice_sde") or int(m.group(3)) == PILOT_SEED:
            continue
        if not (d / "model.zip").exists():
            sys.exit(f"{d.name}: model.zip missing (download trained_models.zip from the release, see README)")
        cfg = yaml.safe_load(open(d / "config.yaml"))
        venv = VecNormalize.load(str(d / "vecnormalize.pkl"), DummyVecEnv([lambda: make_elbow_env("dense")]))
        venv.training, venv.norm_reward = False, False
        trained = RecurrentPPO.load(d / "model.zip", device="cpu")
        untrained = build_agent(cfg["method"], venv, seed=int(m.group(3)), sde_freq=cfg.get("sde_freq", 1),
                                log_std_init=cfg.get("log_std_init", 0.0))
        obs_seq, starts = states(trained, venv)
        if cfg["method"] == "lattice_sde":
            for p in (trained.policy, untrained.policy):
                p.reset_noise(1)
        row = {"run": d.name, "condition": m.group(1), "method": m.group(2), "seed": int(m.group(3))}
        for tag, pol in (("untrained", untrained.policy), ("trained", trained.policy)):
            s, lc, tc = stats(split_covariance(pol, obs_seq, starts))
            row.update({f"{tag}_latent_share": s, f"{tag}_latent_only_corr": lc, f"{tag}_total_corr": tc})
        rows.append(row)
        print(d.name, {k: round(v, 3) for k, v in row.items() if isinstance(v, float)})
    out = ROOT / "results" / "derived" / "latent_share.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print("written to", out)


if __name__ == "__main__":
    main()
