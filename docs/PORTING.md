# Porting notes

Lattice was written for Stable-Baselines3 1.6.1, gym and MyoSuite 1.2.4
(mujoco-py), which do not run natively on Apple Silicon. This project ports the
Lattice exploration code to current Gymnasium, Stable-Baselines3 and MyoSuite.

Every change from `third_party/lattice_original/` is listed below with its reason.

| File | Change | Reason |
|---|---|---|
| `src/lattice_port/distributions.py` | None: byte-identical copy of `src/models/distributions.py` | |
| `src/lattice_port/policies.py` | Line 2: `from models.distributions import (` became `from lattice_port.distributions import (` | The original imports its sibling module by the folder name `models`, which is not a package here |
| `main_pose_elbow.py` (training script) | Replaced by `scripts/train.py` and `src/elbow/agents.py`, which build the same `RecurrentPPO` with the same hyperparameters, network and Lattice options; `net_arch` written in the Stable-Baselines3 2.x format (`dict(pi=[256, 256], vf=[256, 256])`) | Config-driven runs with full records; SB3 2.x no longer accepts the list-of-dicts format |
| Starting noise, `log_std_init` | 0 (the Stable-Baselines3 default) for every method except the small-noise PPO controls, whose value is the variable under study. The authors' `main_pose_elbow.py` defaults to -1, and the paper (Section 5.2) reports 1 for its Lattice runs on Elbow Pose | Fixed in the pre-registration before the main runs. The dense-reward reproduction still matched the paper's solved fractions (0.963 vs 0.95 for PPO). Noted in the paper (Sections III-E and VII) |

To confirm the two ported files: `diff third_party/lattice_original/src/models/distributions.py
src/lattice_port/distributions.py` prints nothing, and the same for `.../models/ppo/policies.py` against
`src/lattice_port/policies.py` prints only the import line above. `python scripts/check_port_equivalence.py`
compares, method by method and ignoring docstrings and type hints, every Stable-Baselines3 / SB3-Contrib
base-class method that Lattice inherits or calls, between the versions Lattice was written for (1.6.1 / 1.6.0)
and the versions installed, and prints SAME or the differing lines for review.
`tests/test_lattice_covariance.py` checks that sampled actions follow the covariance in the paper.

## Environment comparison: MyoSuite 1.2.4 vs current (checked 13 Dec 2026)
- Same: muscle parameters, segment masses and inertias, joint range (0 to 2.27 rad),
  target range, pose threshold (0.175 rad), timestep 0.002 s x 10 substeps,
  100-step episodes, observation keys (qpos, qvel, pose_err, act), act_reg formula.
- Different: the `bonus` reward term was rewritten (not used: Lattice sets its weight to 0);
  visual-only mesh changes; Gymnasium separates termination from truncation.
- Lattice overrides `reset_type` to `"init"` (fixed start pose); the port does the same.
- Not verified: the compiled 1.2.4 model binary itself (compared against the earliest
  public XML, April 2023), and MuJoCo 2.1 vs 3.x numerical differences.
