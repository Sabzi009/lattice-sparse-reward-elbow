# Porting notes

Lattice was written for Stable-Baselines3 1.6.1, gym and MyoSuite 1.2.4
(mujoco-py), which do not run natively on Apple Silicon. This project ports the
Lattice exploration code to current Gymnasium, Stable-Baselines3 and MyoSuite.

Every change from `third_party/lattice_original/` is listed below with its reason.

| File | Change | Reason |
|---|---|---|
| `src/lattice_port/distributions.py` | None (verbatim copy of `models/distributions.py`) | |
| `src/lattice_port/policies.py` | Import path `models.distributions` -> `lattice_port.distributions` | New package location |
| Training configuration | `net_arch=[dict(pi=[256,256], vf=[256,256])]` -> `net_arch=dict(pi=[256,256], vf=[256,256])` | List-of-dict format removed in SB3 2.x; same network |

## Why the verbatim copy behaves the same on SB3 2.9.2 (checked 13 Dec 2026)
Source-level comparison (docstrings and type hints ignored) of every base-class method Lattice inherits or calls:
- `DiagGaussianDistribution` / `StateDependentNoiseDistribution`: `sample`, `mode`, `actions_from_params`,
  `log_prob_from_params`, `sample_weights` identical; `__init__` differs only in no longer pre-setting attributes to `None`
  (Lattice sets them itself).
- `ActorCriticPolicy` / `RecurrentActorCriticPolicy`: `_get_action_dist_from_latent`, `reset_noise`, `_predict` identical;
  other differences only add the optional non-shared feature extractor (Lattice uses the default shared one).
- Default policy settings identical (LSTM 256 units, separate critic LSTM, 1 layer).
- `RecurrentPPO.collect_rollouts`: identical logic (tensor dtype handling only).
- `RecurrentPPO.train`: SB3-contrib 1.6.0 resampled the noise matrices before each minibatch when `use_sde=True`;
  2.9.2 does not. The PPO loss uses the distribution's covariance, not the sampled matrices, and matrices are
  resampled at the start of each rollout in both versions, so this changes the random-number sequence only.
- Time limits: gym 0.13 marked time-limit stops with `TimeLimit.truncated`, which SB3 1.6.1 used to bootstrap;
  Gymnasium + SB3 2.9.2 does the same. No special handling needed.

## Open question resolved by the pilot
The README example (`--use_lattice`) uses the non-state-dependent `LatticeNoiseDistribution`; the paper's
equations and hyperparameter tables point to the state-dependent version (`--use_sde --use_lattice`).
Both run on the port; the dense-reward pilot reports which reproduces the paper's Elbow Pose result.

## Environment comparison: MyoSuite 1.2.4 vs current (checked 13 Dec 2026)
- Same: muscle parameters, segment masses and inertias, joint range (0 to 2.27 rad),
  target range, pose threshold (0.175 rad), timestep 0.002 s x 10 substeps,
  100-step episodes, observation keys (qpos, qvel, pose_err, act), act_reg formula.
- Different: the `bonus` reward term was rewritten (not used: Lattice sets its weight to 0);
  visual-only mesh changes; Gymnasium separates termination from truncation.
- Lattice overrides `reset_type` to `"init"` (fixed start pose); the port does the same.
- Not verified: the compiled 1.2.4 model binary itself (compared against the earliest
  public XML, April 2023), and MuJoCo 2.1 vs 3.x numerical differences.
