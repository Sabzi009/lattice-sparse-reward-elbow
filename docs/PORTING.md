# Porting notes

Lattice was written for Stable-Baselines3 1.6.1, gym and MyoSuite 1.2.4
(mujoco-py), which do not run natively on Apple Silicon. This project ports the
Lattice exploration code to current Gymnasium, Stable-Baselines3 and MyoSuite.

Every change from `third_party/lattice_original/` is listed below with its reason.

| File | Change | Reason |
|---|---|---|
| (to be filled as the port is written) | | |

## Environment comparison: MyoSuite 1.2.4 vs current (checked 13 Dec 2026)
- Same: muscle parameters, segment masses and inertias, joint range (0 to 2.27 rad),
  target range, pose threshold (0.175 rad), timestep 0.002 s x 10 substeps,
  100-step episodes, observation keys (qpos, qvel, pose_err, act), act_reg formula.
- Different: the `bonus` reward term was rewritten (not used: Lattice sets its weight to 0);
  visual-only mesh changes; Gymnasium separates termination from truncation.
- Lattice overrides `reset_type` to `"init"` (fixed start pose); the port does the same.
- Not verified: the compiled 1.2.4 model binary itself (compared against the earliest
  public XML, April 2023), and MuJoCo 2.1 vs 3.x numerical differences.
