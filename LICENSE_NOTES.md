# Licence and attribution notes

Everything reused in this project, with its source, version, licence and how it is used
(brief Sections 10 and 14). Licences of installed packages were read from their package metadata.

| What | Source and version | Licence | How it is used here |
|---|---|---|---|
| Lattice (code) | https://github.com/amathislab/lattice, commit `846d02fa993b9b80ce5ecb806463e0a05711bad3` | MIT | Unchanged copy in `third_party/lattice_original/`; `models/distributions.py` and `models/ppo/policies.py` copied to `src/lattice_port/` with one import changed (see docs/PORTING.md); hyperparameters copied from `main_pose_elbow.py` |
| MyoSuite | https://github.com/MyoHub/myosuite, 3.1.0 (PyPI) | Apache-2.0 | Unchanged; provides the `myoElbowPose1D6MRandom-v0` task |
| myo-sim (models) | MyoSuite model package, 0.2.5 (PyPI) | Apache 2.0 | Unchanged; the elbow musculoskeletal model |
| MuJoCo | https://github.com/google-deepmind/mujoco, 3.17.0 | Apache-2.0 | Unchanged; physics engine and rendering |
| Stable-Baselines3 | https://github.com/DLR-RM/stable-baselines3, 2.9.2 | MIT | Unchanged; PPO infrastructure, VecNormalize |
| SB3-Contrib | https://github.com/Stable-Baselines-Team/stable-baselines3-contrib, 2.9.2 | MIT | Unchanged; RecurrentPPO |
| Gymnasium | https://github.com/Farama-Foundation/Gymnasium, 1.2.3 | MIT | Unchanged; environment interface |
| PyTorch | https://pytorch.org, 2.15.0 | See package metadata | Unchanged; neural networks |
| BIOE70077 starter repository | Provided by Dr Faraz Janan, Imperial College London | Permitted for coursework use, including public repositories | README headings and licence-notes format followed; statistics convention (mean, SD, 95% bootstrap CI of the mean) reproduced as a cross-check in `src/elbow/analysis.py` |

All other code in `src/elbow/`, `scripts/` and `tests/` was written for this project (see README, "My contribution").
