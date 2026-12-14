# Exploratory follow-up (Addendum A): results

Added AFTER the main results, to test one explanation they suggested. Not a pre-registered hypothesis: report it as exploratory.

Method `ppo_matched`: PPO with starting noise s.d. 0.143 per muscle (median trained noise of the 20 state-dependent Lattice runs). Comparison: d = AUC(lattice_sde) - AUC(ppo_matched).

- dense: d = -0.082 [-0.127, -0.025], P(Lattice sd > PPO matched) = 0.04; n = 5 vs 5
- hold1: d = -0.155 [-0.228, -0.081], P(Lattice sd > PPO matched) = 0.00; n = 5 vs 5
- hold10: d = -0.229 [-0.279, -0.142], P(Lattice sd > PPO matched) = 0.00; n = 5 vs 5
- hold25: d = -0.222 [-0.300, -0.134], P(Lattice sd > PPO matched) = 0.00; n = 5 vs 5

**Verdict (Addendum A): NOISE SIZE SUFFICES (CI not above 0 in any condition)**

## Noise s.d. per muscle (IQM over runs; untrained -> trained)

- ppo: 1.000 -> 0.735 (n = 20)
- ppo_small: 0.036 -> 0.030 (n = 20)
- lattice: 1.155 -> 0.848 (n = 20)
- lattice_sde: 0.034 -> 0.140 (n = 20)
- ppo_matched: 0.144 -> 0.104 (n = 20)
- Check: matched value 0.143 equals the median trained noise of the 20 state-dependent Lattice runs (0.1430).
