# Paper checklist: every requirement, the evidence for it, and where it comes from

How to use: everything marked **[auto]** is produced by `bash scripts/make_all_paper_assets.sh`
from the raw results. Items marked **[you]** need your judgement or writing. Tick items as they are done.
Source of each requirement in brackets: S4 = brief Section 4 (mandatory), S7/S8/S9/S10 = brief sections,
R1-R5 = rubric criteria.

## 0. Template and statistics conventions (from the module's support site)

- [x] Write the paper in the module's official template, with the fifteen elements in order: the source is LaTeX
  (`\input{results/summary/numbers.tex}`), and `scripts/build_docx.py` sets it on the module's Word template.
- Statistics follow the module starter repository's convention (95% percentile bootstrap CI over seeds,
  10,000 resamples, fixed RNG) and, as the starter itself recommends for few runs, report the IQM
  (Agarwal et al., 2021) as the primary point estimate; mean and SD are in main_results_mean_sd.tex.
- [x] Five seeds per condition, as in the source paper (no further justification needed).
- [x] Use the Toolkit's "Abstract checker" and "Claim and evidence map" on the draft.

## 1. Page plan (IEEE two-column, 12 pages max incl. references)

| Section | Target length | Main assets |
|---|---|---|
| Title, author, abstract, keywords | 0.4 p | numbers.tex (headline result) |
| 1 Introduction | 0.8 p | Fig 1 (arm filmstrip + reward conditions) |
| 2 Related Work | 1.0 p | Table: literature |
| 3 Methodology | 1.8 p | equations; Table: methods; algorithm box (hold reward) |
| 4 Experimental Design | 1.2 p | Table: hyperparameters; Table: compute |
| 5 Results | 2.5 p | Fig 2 reproduction; Table: reproduction; Table: baselines; Fig 3 learning curves; Fig 4 hypothesis; Table: main results; Fig 5 exploration; Fig 6 effort/noise; Fig 7 trajectories |
| 6 Discussion | 1.3 p | hypotheses.md; comparison with paper and DEP-RL |
| 7 Limitations | 0.4 p | |
| 8 Conclusion | 0.3 p | |
| 9 Code and data availability, 10 Acknowledgements | 0.3 p | repo URL + tag |
| References | 1.0 p | ~20 verified references |
| **Total** | **~11 p** | leaves ~1 page of slack |

If space runs out, move to the supplementary folder in this order: Fig 7 hold-25 version, exploration
(dense) figure, steps-to-90 hypothesis figure (keep the AUC one), literature table (summarise in text).

## 2. Figures (S7: vector PDF, uncertainty shown, baseline in the same plot, self-contained captions, referenced in text)

| # | File | Answers | Made by | Status |
|---|---|---|---|---|
| 1a | figures/arm/dense_ppo_s0_ep1_filmstrip.pdf | What the task is | render_arm.py [auto] | [x] |
| 1b | figures/fig_reward_conditions.pdf | What dense / hold-k rewards mean | build [auto] | [x] |
| 2 | figures/fig_reproduction.pdf | Does the baseline reproduce the paper? (R3) | build [auto] | [x] |
| 3 | figures/fig_learning_curves.pdf | How each method learns in each condition | build [auto] | [x] |
| 4 | figures/fig_hypothesis_auc.pdf | **The answer to the coursework task (H2)** | build [auto] | [x] |
| 4s | figures/fig_hypothesis_steps_to_90.pdf | Same, secondary metric (supplementary) | build [auto] | [x] |
| 5 | figures/fig_exploration_hold25.pdf | Mechanism: where each method explores | build [auto] | [x] |
| 6 | figures/fig_effort_noise.pdf | Effort, co-contraction, learned muscle correlation (H3) | build [auto] | [x] |
| 7 | figures/fig_trajectories_dense.pdf | Qualitative evidence (S4 item 7) | build [auto] | [x] |
| v | figures/arm/*.mp4 | Optional video, linked from paper and README | render_arm.py [auto] | [x] |

## 3. Tables

| File | Content | Status |
|---|---|---|
| results/tables/literature.tex | Comparison table required by S7 [auto from docs/literature_table.csv; **[you] verify every row**] | [x] |
| results/tables/methods.tex | The 2x2 design with measured starting noise [auto] | [x] |
| results/tables/hyperparameters.tex | Every hyperparameter (S10: no setting left to guess) [auto] | [x] |
| results/tables/reproduction.tex | Ours vs paper, Elbow Pose [auto; **[you] verify paper values, then set verified: true in docs/paper_reference_values.yaml**] | [x] |
| results/tables/baselines.tex | Trained vs random and zero-action policies (S8) [auto] | [x] |
| results/tables/main_results.tex | All metrics, IQM [95% CI], every cell [auto] | [x] |
| results/tables/compute.tex | Hardware, versions, wall time, CPU-hours (S8, R3) [auto] | [x] |

## 4. Numbers in the text

- [x] `\input{results/summary/numbers.tex}` in the paper preamble; every number in the text uses a macro
  (e.g. `\HTwoLargeNoiseAdvHoldTwentyFive`), so no number is typed by hand (R5: every number traceable).
- [x] results/summary/hypotheses.md read before writing Results/Discussion; verdicts reported as computed.
- [x] results/summary/integrity.md says "All checks passed".

## 5. Section-by-section content (S9 and the rubric)

**Title** [you]: names method and contribution, e.g. "Does Exploration Structure Matter Under Sparse
Reward? Lattice vs PPO on Musculoskeletal Elbow Control".

**Author information** [you]: name, CID, repository URL.

**Abstract (150-250 words)** [you]: problem; coursework task; method; contribution; setting; headline
number from numbers.tex; conclusion. Must make a specific claim (S9).

**Keywords (4-6)** [you]: reinforcement learning, exploration, Lattice, musculoskeletal control, sparse reward, MyoSuite.

**1 Introduction** [you]: why exploration matters for muscle-driven control (overactuation, DEP-RL);
Lattice's pose-task null result and the authors' two explanations; the coursework task; numbered
contributions (1. reproduction on a modern stack with documented port; 2. controlled 2x2 x 4 study of
noise structure and size under increasing sparsity; 3. mechanism analyses: exploration coverage,
learned noise correlation, effort and co-contraction); one-sentence finding.

**2 Related Work** [you]: organised by theme: (a) exploration noise in continuous control (Gaussian,
gSDE, coloured/pink noise, on-policy coloured noise); (b) exploration in musculoskeletal RL (DEP-RL,
Lattice, SAR, MyoChallenge); (c) sparse rewards. Literature table. Every citation checked.

**3 Methodology** [you, with assets]:
- [x] MDP: states (angle, velocity, pose error, 6 activations; normalised), actions (6 excitations),
  rewards (dense formula; hold-k definition as an algorithm box), discount gamma = 0.99, episode length 100.
- [x] PPO objective (clipped surrogate), GAE (lambda = 0.9), recurrent policy and critic.
- [x] Lattice: latent and action noise, the covariance Sigma = alpha^2 W diag(sigma_z^2) W^T + diag(sigma_a^2);
  state-dependent version; period. Explain every equation in words. Verified by tests/test_lattice_covariance.py.
- [x] Inherited vs own work stated plainly: Lattice code unchanged except one import (docs/PORTING.md);
  MyoSuite unchanged; own work = port verification, hold rewards, small-noise control, evaluation,
  logging, analyses.
- [x] Known limitations from the literature (pose tasks; compute; overhead 20-30%).

**4 Experimental Design** [you, with assets]: baseline definition; IVs, DVs; evaluation protocol;
seeds; pre-registration (link + commit); hyperparameters table; compute table; scaled-reproduction
statement (S8: what was reduced and why: 5 seeds as paper, single task out of 8, CPU, modern stack).

**5 Results** [you, with assets]: reproduction first (Fig 2, Table reproduction, Table baselines),
then H1, H2 (Fig 3, Fig 4, Table main), then mechanism (Fig 5, Fig 6, Fig 7). Uncertainty with every
comparison. Report negative and inconclusive results as such (S13).

**6 Discussion** [you]: interpret each result; compare with Lattice paper and DEP-RL; at least one
alternative explanation per key result (S7): e.g. reward scale vs sparsity, VecNormalize reward
scaling, LSTM memory, noise magnitude changing during training, single task. State what the evidence
does and does not establish.

**7 Limitations** [you]: one task (1 DoF); 5 seeds; simulated muscles; modern MyoSuite/MuJoCo vs paper;
paper's energy measure undefined; small-noise match only at initialisation; hold-k is one form of sparsity.

**8 Conclusion** [you]: restate contribution and evidence; nothing new.

**9 Code and data availability** [you]: repository URL, the git tag (e.g. `v1.0-submission`), what the
supplementary zip contains, where trained models are hosted (not in the zip).

**10 Acknowledgements** [you]: Claude (model version, Anthropic, https://claude.ai) and anything else
used, what each helped with; statement that every result comes from your own logged runs.

**11 References** [you]: full, consistent style; every entry checked; no fabricated references.

## 6. Mandatory requirements (S4: a missing item drops that criterion to the lowest band)

- [x] Source paper and repository cited, start commit recorded (846d02f) - README, Methodology
- [x] Coursework task / hypothesis stated - Introduction; H1-H3 with decision rules and the pre-registration commit in Section IV; docs/PREREGISTRATION.md
- [x] Working baseline - dense PPO runs
- [x] Reproduction or justified scaled reproduction - Fig 2, Table reproduction
- [x] Well-delimited contribution distinct from the original - Methodology, PORTING.md
- [x] Controlled comparison - matched budgets checked by integrity.md
- [x] Quantitative and qualitative evidence - tables/figures + Fig 7, arm renders
- [x] Critical discussion - Discussion
- [x] Complete paper within 12 pages
- [x] Supplementary zip and public repository

## 7. Supplementary folder and README (S10)

- [x] Zip named FirstName_LastName_supplementary.zip; paper named FirstName_LastName.pdf
- [x] README: task; source paper + repo + commit; own vs inherited; install + exact versions
  (requirements.txt, environment.lock.txt); environment setup; commands for baseline and study with
  seeds; runtime + hardware; how to regenerate every figure/table (`bash scripts/make_all_paper_assets.sh`);
  known limitations; AI acknowledgement; licences (Lattice MIT, MyoSuite Apache-2.0)
- [x] configs/ has a file for every reported experiment; results/raw/ has every run (logs, curves, meta)
- [x] Trained models (model.zip) uploaded elsewhere and linked, not zipped
- [x] Reproducibility audit: fresh clone, follow README, regenerate Fig 4 (S7)
- [x] Repository public from the deadline until marks are returned; tag matches the zip

## 8. Things only you can do

- [x] Verify the paper's Table T7 values in docs/paper_reference_values.yaml against the PDF; set verified: true
- [x] Verify every row of docs/literature_table.csv against its source; set verified to yes
- [x] Scan Google Scholar "Cited by" for Lattice for anything on sparse reward (novelty check)
- [ ] Optional: ask the module leader (support site, Ask tab) whether an AI-suggested question is fine
- [ ] Read every drafted section until you can explain it without notes
- [ ] Confirm the Canvas deadline (the brief's cover page shows a later release date)
