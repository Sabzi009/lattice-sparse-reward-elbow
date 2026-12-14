# Pre-registered hypotheses: results

Decision rules are those in docs/PREREGISTRATION.md. Primary metric: AUC; secondary: steps to 90%.

## H1: hold rewards slow learning for every method

- ppo: AUC(hold25) - AUC(dense) = -0.278 [-0.484, -0.116], P(hold25 > dense) = 0.00
- ppo_small: AUC(hold25) - AUC(dense) = -0.186 [-0.326, -0.138], P(hold25 > dense) = 0.00
- lattice: AUC(hold25) - AUC(dense) = -0.591 [-0.747, -0.289], P(hold25 > dense) = 0.00
- lattice_sde: AUC(hold25) - AUC(dense) = -0.229 [-0.265, -0.170], P(hold25 > dense) = 0.00

**Verdict H1: SUPPORTED**

## H2 (main): Lattice's advantage over its noise-matched PPO grows as the reward gets sparser

- large noise (lattice vs ppo): trend slope per sparsity step = -0.093 [-0.167, 0.008]; advantage at hold 25 = -0.312 [-0.546, 0.039], P(Lattice > PPO) = 0.16
  - **Verdict: INCONCLUSIVE (CIs include zero)**
- small noise (lattice_sde vs ppo_small): trend slope per sparsity step = -0.016 [-0.037, 0.030]; advantage at hold 25 = 0.043 [-0.007, 0.186], P(Lattice > PPO) = 0.64
  - **Verdict: INCONCLUSIVE (CIs include zero)**

## H3: starting-noise size, not noise structure, explains the state-dependent Lattice's behaviour

- dense: noise-size effect AUC(PPO large) - AUC(PPO small) = 0.292 [0.282, 0.305]; structure effect at small noise AUC(Lattice sd) - AUC(PPO small) = 0.086 [0.065, 0.122]; effort(PPO large) - effort(PPO small) = 0.377 [0.330, 0.434]
  - |noise effect| > |structure effect|: True
- hold1: noise-size effect AUC(PPO large) - AUC(PPO small) = 0.370 [0.319, 0.444]; structure effect at small noise AUC(Lattice sd) - AUC(PPO small) = 0.072 [-0.002, 0.157]; effort(PPO large) - effort(PPO small) = 0.386 [0.252, 0.509]
  - |noise effect| > |structure effect|: True
- hold10: noise-size effect AUC(PPO large) - AUC(PPO small) = 0.379 [0.320, 0.442]; structure effect at small noise AUC(Lattice sd) - AUC(PPO small) = 0.045 [-0.005, 0.117]; effort(PPO large) - effort(PPO small) = 0.329 [0.222, 0.413]
  - |noise effect| > |structure effect|: True
- hold25: noise-size effect AUC(PPO large) - AUC(PPO small) = 0.201 [-0.007, 0.405]; structure effect at small noise AUC(Lattice sd) - AUC(PPO small) = 0.043 [-0.007, 0.186]; effort(PPO large) - effort(PPO small) = 0.485 [0.268, 0.667]
  - |noise effect| > |structure effect|: True

(a) noise effect on AUC CI above 0: True; (b) noise effect on effort CI above 0: True; (c) |structure effect| < noise effect: True
Extra (not pre-registered): margin of (c), noise effect - |structure effect| = 0.206 [0.170, 0.228]

**Verdict H3: SUPPORTED**
