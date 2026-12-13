# Does exploration structure matter under sparse reward?
### Lattice vs PPO on MyoSuite Elbow Pose (BIOE70077 coursework)

> Status: in progress. This README is completed as the project develops.

## Coursework task
Lattice (Chiappa et al., NeurIPS 2023) gave no advantage over standard PPO on the
dense-reward MyoSuite Elbow Pose task. The authors suggest this is because dense
targets make exploration less important. This project tests that explanation by
making the reward progressively sparser and comparing PPO and Lattice-PPO under
matched training budgets.

## Source paper and code
- Paper: Chiappa, A. S., Marin Vargas, A., Huang, A. Z., Mathis, A. (2023).
  *Latent Exploration for Reinforcement Learning.* NeurIPS 2023.
- Code: https://github.com/amathislab/lattice, MIT licence.
- Built from commit `846d02fa993b9b80ce5ecb806463e0a05711bad3` (23 Feb 2024).
  An unmodified copy of its code is in `third_party/lattice_original/`
  (binary model assets omitted; see that commit for them).

## Repository layout
| Folder | Contents |
|---|---|
| `third_party/lattice_original/` | Authors' code, unchanged |
| `src/` | Port of Lattice to current MyoSuite / Stable-Baselines3, and this project's code |
| `configs/` | One configuration file per experiment |
| `scripts/` | Scripts to run experiments and generate every figure and table |
| `tests/` | Equivalence tests (port vs original) and environment/reward tests |
| `results/raw/` | Raw logs and evaluation results |
| `figures/` | Figures as they appear in the paper |
| `docs/` | Porting notes and the pre-registered analysis plan |

## Own work vs inherited work
To be completed: see `docs/PORTING.md`.

## Installation
To be completed with exact versions once the environment is verified.

## Generative AI acknowledgement
To be completed.
