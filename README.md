# Does exploration structure matter under sparse reward? Lattice vs PPO on MyoSuite Elbow Pose

BIOE70077 Reinforcement Learning for Bioengineers, coursework (2026-27).

> Status: main study in progress. Sections marked TO COMPLETE are filled in once all runs have finished.

## Coursework task

Lattice (Chiappa et al., NeurIPS 2023) explores by correlating noise across muscles, yet gave no
advantage over standard PPO on the dense-reward MyoSuite Elbow Pose task; the authors suggest that
dense targets make exploration unimportant there. This project tests that explanation: does Lattice's
advantage over PPO grow as the reward becomes sparser (rewarding the arm only after it has held the
target for 1, 10 or 25 consecutive steps)? A second factor, starting noise size, separates the effect of
noise **structure** from noise **magnitude**. Hypotheses and decision rules are fixed in
[docs/PREREGISTRATION.md](docs/PREREGISTRATION.md), committed before the main runs.

## Source paper and repository

- Paper: A. S. Chiappa, A. Marin Vargas, A. Z. Huang and A. Mathis, "Latent Exploration for Reinforcement
  Learning", *Advances in Neural Information Processing Systems* 36 (NeurIPS 2023). arXiv:2305.20065.
- Repository: https://github.com/amathislab/lattice
- Version built from: commit `846d02fa993b9b80ce5ecb806463e0a05711bad3` (23 Feb 2024)
- Licence: MIT (see [LICENSE_NOTES.md](LICENSE_NOTES.md) for every reused component)

## My contribution

| Inherited, unchanged | Inherited, adapted | My own |
|---|---|---|
| `third_party/lattice_original/` (authors' code); MyoSuite task and model; Stable-Baselines3 / SB3-Contrib | `src/lattice_port/`: Lattice's distribution and policy files, one import line changed to run on current SB3 and MyoSuite ([docs/PORTING.md](docs/PORTING.md) documents and tests the equivalence) | Hold-k reward conditions (`src/elbow/env.py`); the small-noise PPO control; config-driven training with full run records (`scripts/train.py`); fixed-target evaluation (`src/elbow/evaluation.py`); exploration and noise-structure analyses (`src/elbow/callbacks.py`, `scripts/analyse_policies.py`); statistics and every figure and table (`src/elbow/analysis.py`, `src/elbow/plotting.py`, `scripts/build_paper_assets.py`); tests (`tests/`) |

## Installation

Tested on macOS (Apple Silicon), Python 3.11, CPU only.

```bash
conda create -y -n lattice-sparse python=3.11
conda activate lattice-sparse
pip install -r requirements.txt            # direct dependencies
# exact versions used for every reported run: environment.lock.txt (pip freeze)
python -m pytest -q tests                  # 12 tests, about 30 s
```

## Data and environment setup

No dataset: data come from interaction with the MyoSuite simulator (`myoElbowPose1D6MRandom-v0`,
MyoSuite 3.1.0, MuJoCo 3.17.0), installed by the command above. The task is used with the authors'
fixed start pose (`reset_type="init"`).

## Running the experiments

| Experiment | Command | Seeds |
|---|---|---|
| Pilot (design only, not reported as results) | `bash scripts/run_pilot.sh` | 100 |
| One run | `python scripts/train.py --config configs/dense_ppo.yaml --seed 0` | |
| Baseline (reproduction): PPO and Lattice, dense reward | `python scripts/run_experiments.py --only dense_` | 0-4 |
| Full study (16 configs x 5 seeds = 80 runs) | `caffeinate -i python scripts/run_experiments.py --parallel 10` | 0-4 |

Every hyperparameter is in `configs/` (one file per condition) and `src/elbow/agents.py` (the authors'
Elbow Pose settings, shared by all conditions). `scripts/run_experiments.py` skips finished runs, so it
can be stopped and restarted.

Each run writes `results/raw/<condition>_<method>_s<seed>/`: the config used, `meta.json` (software
versions, hardware, git commit, wall time), episode logs, `eval_curve.csv`, `exploration.npz`,
`final_eval.json`, `final_trajectories.npz`, and the trained model (`model.zip`, not committed; see below).

## Expected runtime and hardware

TO COMPLETE from `results/tables/compute.tex`. Pilot: about 57 to 66 minutes per run with five runs in
parallel on an Apple Silicon MacBook Pro (12 CPU threads), one CPU thread per run.

## Regenerating the figures and tables

```bash
bash scripts/make_all_paper_assets.sh
```

runs the tests, the policy analyses (`scripts/analyse_policies.py`), builds every figure, table and
in-text number (`scripts/build_paper_assets.py`), and renders the arm (`scripts/render_arm.py`). The build
stops if any run is missing or invalid (`results/summary/integrity.md`).

| In the paper | File | Made by |
|---|---|---|
| Figures 1-7 | `figures/*.pdf`, `figures/arm/*.pdf` | build_paper_assets.py, render_arm.py |
| Tables | `results/tables/*.tex` (and `.csv` with full precision) | build_paper_assets.py |
| Every number in the text | `results/summary/numbers.tex` (LaTeX macros) | build_paper_assets.py |
| Hypothesis verdicts | `results/summary/hypotheses.md` | build_paper_assets.py |

Statistics: interquartile mean over seeds with 95% percentile bootstrap confidence intervals
(10,000 resamples, fixed RNG; Agarwal et al., 2021); mean, SD and 95% bootstrap CI of the mean are also
reported (`results/tables/main_results.csv`, `main_results_mean_sd.tex`).

## Trained models and video

TO COMPLETE: link to where `model.zip` files are hosted (not included, per the brief) and to the videos.

## Known limitations

TO COMPLETE. Known so far: one task with one joint; simulated muscles; current MyoSuite/MuJoCo rather
than the paper's 1.2.4/2.1 (differences documented in docs/PORTING.md); the paper's energy measure is not
defined, so energy is compared only qualitatively; the small-noise PPO is matched to state-dependent
Lattice only at initialisation.

## Generative AI acknowledgement and collaboration

I used **Claude** (Claude Opus 5.5; Anthropic; https://claude.ai) throughout this project: to brainstorm
and refine the project idea, to write and debug the code (the port of the Lattice code to current library
versions, the reward wrappers, the training, evaluation and analysis scripts, and the tests), to search the
literature and check the references, and to draft and edit the text of the paper, which I then reviewed and
revised.

Agents, plugins and connections (Section 14 of the brief): Claude was used through the **Claude desktop
app** (built by Anthropic, obtained from https://claude.ai/download). Its built-in connections let it read
and edit files in this project folder, check on training runs from a sandboxed shell on my computer, and
read the coursework support website in a built-in browser. No passwords, credentials or personal data were
given to it.

I launched every training run myself on my own computer; the raw logs are in `results/raw/`. No
collaboration with other students.

I confirm that the submitted work is my own and that every reported result comes from my own logged runs.

## Citation and licence

See [LICENSE_NOTES.md](LICENSE_NOTES.md). If you use this code, cite the Lattice paper above and MyoSuite
(V. Caggiano, H. Wang, G. Durandau, M. Sartori and V. Kumar, "MyoSuite: A contact-rich simulation suite
for musculoskeletal motor control", L4DC 2022).

## Folder structure

```
configs/            one configuration file per experimental condition (16)
docs/               pre-registration, porting notes, paper checklist, literature table, LaTeX snippets
figures/            figures as they appear in the paper (vector PDF + PNG preview)
results/raw/        every run: config, metadata, logs, curves, evaluation (models linked, not committed)
results/derived/    analyses of the trained policies
results/tables/     every table (LaTeX + CSV)
results/summary/    in-text numbers, hypothesis verdicts, integrity checks, asset manifest
scripts/            training, launching, analysis, figure and table generation
src/elbow/          this project's code
src/lattice_port/   Lattice, ported (one import changed)
tests/              unit tests and end-to-end pipeline tests
third_party/        the authors' Lattice code, unchanged
```
