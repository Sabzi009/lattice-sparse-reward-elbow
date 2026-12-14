# Pre-registration: main study

Written after the pilot (seed 100, 13 Dec 2026) and **before** any main-study run (seeds 0 to 4).
Committed to the repository before the main runs start; the commit timestamp is the record.
Any later change to this file is listed under "Deviations" with its date and reason.

## Background

Lattice (Chiappa et al., 2023) gave no advantage over PPO on the dense-reward MyoSuite Elbow Pose
task. The authors offer two explanations: pose tasks define dense targets so exploration matters
less, and in pose tasks the target prescribes every joint so learned muscle synergies cannot be
exploited. The pilot suggested a third: with the authors' settings, state-dependent Lattice starts
with about 30 times less exploration noise per muscle than PPO (0.036 vs 1.0).

## Design

- Task: MyoSuite `myoElbowPose1D6MRandom-v0`, fixed start pose (as the authors), 100-step episodes.
- Independent variable 1, reward condition: dense (the paper's reward) / hold 1 / hold 10 / hold 25,
  where hold k gives reward 1 only on steps after the elbow has stayed within 10 deg (0.175 rad, the
  paper's threshold) of the target for k consecutive steps, and 0 otherwise.
- Independent variable 2, exploration method (2 x 2):
  | | independent noise | Lattice noise |
  |---|---|---|
  | large starting noise | PPO (log_std_init 0) | Lattice, not state-dependent |
  | small starting noise | PPO, log_std_init = ln(0.036) = -3.32 | Lattice, state-dependent, period 1 |
- Everything else identical: the authors' Elbow Pose hyperparameters, 600,000 environment steps,
  16 parallel environments, VecNormalize, recurrent policy (LSTM 256).
- Seeds 0, 1, 2, 3, 4 for every cell: 80 runs. No run is excluded or repeated for its result.
- Evaluation: every 20,000 steps on 20 fixed targets, and at the end on 50 fixed targets
  (environment seeds 100000 + i), deterministic policy, frozen observation normalisation.
  Every policy is scored on task metrics, never on its own training reward.

## Measures

- Primary: area under the learning curve (AUC) of the solved fraction (fraction of steps within
  10 deg of the target on the fixed evaluation targets), normalised to [0, 1].
- Secondary: steps to reach 90% solved (censored at 600,000), final solved fraction, final
  held-25 rate, final muscle effort (mean activation), co-contraction (mean of min(flexor, extensor)
  activation after 0.5 s), exploration coverage and time to first success during training, and the
  correlation between muscles of the policy's exploration noise (untrained and trained).
- Reporting: interquartile mean (IQM) over seeds with 95% percentile bootstrap CIs (10,000 resamples);
  differences between methods as difference of IQMs with bootstrap CI and probability of improvement.

## Hypotheses and decision rules

- H1 (manipulation check): for every method, AUC under hold 25 is lower than under dense.
  Supported if the 95% CI of AUC(hold25) - AUC(dense) lies below 0 for all four methods.
- H2 (main question): Lattice's advantage over its noise-matched PPO grows as the reward gets sparser.
  Tested separately for large noise (Lattice vs PPO) and small noise (state-dependent Lattice vs
  small-noise PPO). Advantage = AUC(Lattice) - AUC(PPO). Supported for a pair if both the least-squares
  slope of the advantage over the four conditions (in order dense, hold 1, hold 10, hold 25) and the
  advantage at hold 25 have 95% CIs above 0. Contradicted if either CI lies below 0. Otherwise
  inconclusive. Support at either noise size supports the authors' dense-reward explanation; no
  support at either is evidence against it (and, by elimination, for their task-structure explanation
  or for the noise-size explanation).
- H3 (noise-size explanation): the slow learning and low effort of state-dependent Lattice come from
  its small starting noise, not its structure. Supported if, in the dense condition, (a) AUC(PPO) -
  AUC(small-noise PPO) has a CI above 0, (b) effort(PPO) - effort(small-noise PPO) has a CI above 0,
  and (c) the structure effect at small noise, |AUC(state-dep. Lattice) - AUC(small-noise PPO)|, is
  smaller than the noise-size effect in (a).
- No verdict is given for a cell with fewer than 3 completed seeds.

## Pilot (not part of the results)

Seed 100, five configurations, run 13 Dec 2026 at commit c68bd57: dense PPO, dense Lattice (README),
dense state-dependent Lattice, hold-25 PPO, hold-25 state-dependent Lattice. Used only to choose the
design above (hold rewards instead of narrower windows, AUC as primary metric, the small-noise
control and its value). Pilot runs are reported as such and never pooled with the main study.

## Deviations

None. The 80 main runs were trained at commit 5708d6b exactly as specified above and analysed with the
rules above (results/summary/hypotheses.md, built 14 Dec 2026).

## Addendum A: exploratory follow-up (written 14 Dec 2026, AFTER the main results, BEFORE the follow-up runs)

This addendum is not part of the pre-registration. It was written after seeing the main results and is
reported in the paper as an exploratory follow-up.

Why. The main noise analysis (results/derived/policy_noise.csv) showed that the two small-noise methods
start matched (initial noise s.d. about 0.035 per muscle) but drift apart: the state-dependent Lattice's
noise grows during training (median trained s.d. 0.143 over its 20 runs, range 0.075 to 0.234), while
small-noise PPO's stays near 0.03. So the small advantage of the state-dependent Lattice over small-noise
PPO (H3, structure effect) could come from its correlated structure or simply from having more noise
later in training.

Design. One extra method, `ppo_matched`: identical to small-noise PPO except that its starting noise s.d.
is 0.143 (log_std_init = -1.94), the median trained noise of the state-dependent Lattice. Same four
reward conditions, same seeds (0 to 4), same budget, hyperparameters, evaluation and statistics: 20 runs.
Training code is unchanged from the main runs (commit 5708d6b); only configuration and analysis files
are added. build_paper_assets.py checks this with git and keeps every pre-registered output computed
from the 80 main runs only.

Comparison and decision rule, fixed now. In each condition, d = AUC(state-dep. Lattice) - AUC(ppo_matched),
IQM difference with a 95% bootstrap CI (10,000 resamples), plus P(Lattice > PPO matched).
- "Noise size suffices": the CI of d is not above 0 in any condition.
- "Structure adds beyond noise size": the CI of d is above 0 in at least two conditions.
- "Mixed": otherwise.
The trained noise of `ppo_matched` is also reported, because its noise may change during training too.

How to read it. Small-noise PPO matches the state-dependent Lattice's noise at the start; ppo_matched
matches it at the end. Lattice's noise lies between the two throughout training, so the two controls
bracket it. If Lattice beats the start-matched control but not the end-matched one, its advantage is
within what noise size alone can produce.
