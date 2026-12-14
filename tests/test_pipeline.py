"""End-to-end test of the paper-asset pipeline on synthetic runs with a known, planted effect.

Builds a fake results/raw for the full 4 methods x 4 conditions x 5 seeds design, in which
Lattice's advantage over PPO (large noise) is planted to grow with sparsity, then checks that
build_paper_assets.py (1) produces every figure, table and number, (2) recovers the planted
effect as SUPPORTED, and (3) refuses to build when a run is missing.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONDS = {"dense": 0, "hold1": 1, "hold10": 2, "hold25": 3}
METHODS = ["ppo", "ppo_small", "lattice", "lattice_sde"]
EXPECTED_FIGS = ["fig_reward_conditions", "fig_reproduction", "fig_learning_curves", "fig_hypothesis_auc",
                 "fig_hypothesis_steps_to_90", "fig_exploration_hold25", "fig_exploration_dense",
                 "fig_effort_noise", "fig_trajectories_dense", "fig_trajectories_hold25"]
EXPECTED_TABLES = ["main_results", "reproduction", "hyperparameters", "methods", "baselines", "compute",
                   "literature"]


def fake_run(raw: Path, cond, method, seed, rng, commit="abc1234def"):
    d = raw / f"{cond}_{method}_s{seed}"
    d.mkdir(parents=True)
    k = CONDS[cond]
    # learning speed: sparsity slows everyone; planted: Lattice (large noise) is slowed less
    rate = 12.0 / (1 + 1.2 * k) * (1 + 0.35 * k if method == "lattice" else 1.0)
    rate *= 0.3 if method in ("ppo_small", "lattice_sde") else 0.6 if method == "ppo_matched" else 1.0
    rate *= np.exp(rng.normal(0, 0.05))
    t = np.arange(0, 600_001, 20_000)
    solved = 0.15 + 0.81 * (1 - np.exp(-rate * t / 600_000))
    cols = {"solved_fraction": solved, "final_error": 1 - solved, "mean_error": 1 - solved,
            "dense_return": 100 * solved - 10, "effort": np.full_like(t, 0.5, float), "max_streak": 90 * solved,
            "held_10": solved, "held_25": solved, "timesteps": t, "eval_seconds": np.ones_like(t)}
    with open(d / "eval_curve.csv", "w") as f:
        f.write(",".join(cols) + "\n")
        for i in range(len(t)):
            f.write(",".join(str(float(cols[c][i])) for c in cols) + "\n")
    effort = (0.15 if method in ("ppo_small", "lattice_sde") else 0.55) + rng.normal(0, 0.01)
    summary = {"solved_fraction": float(solved[-1]), "final_error": 0.02, "mean_error": 0.05,
               "dense_return": 90.0 + rng.normal(), "effort": effort, "max_streak": 95.0,
               "held_10": 1.0, "held_25": 1.0}
    (d / "final_eval.json").write_text(json.dumps({"summary": summary, "episodes": []}))
    (d / "meta.json").write_text(json.dumps({
        "total_timesteps": 600_000, "git_commit": commit, "git_uncommitted_changes": False,
        "packages": {"myosuite": "3.1.0"}, "total_seconds": 3500.0, "platform": "macOS-test",
        "machine": "arm64", "cpu_count": 12, "python": "3.11"}))
    (d / "config.yaml").write_text(yaml.safe_dump({
        "name": f"{cond}_{method}", "method": method, "seeds": [0, 1, 2, 3, 4], "total_timesteps": 600_000,
        "n_envs": 16, "eval_every": 20000, "eval_episodes": 20, "final_eval_episodes": 50}))
    bins = np.linspace(0, 2.27, 46)
    nb = 30
    np.savez(d / "exploration.npz", angle_bins=bins, timesteps=np.arange(1, nb + 1) * 20_000,
             hist=rng.integers(0, 100, (nb, 45)), frac_reached=np.linspace(0.5, 1, nb),
             mean_first_success_step=np.full(nb, 20.0), frac_hold10=np.ones(nb), frac_hold25=np.ones(nb))
    act = rng.uniform(0, 1, (50, 100, 6))
    np.savez(d / "final_trajectories.npz", target=rng.uniform(0, 2.27, 50),
             angle=rng.uniform(0, 2.27, (50, 100)), act=act)


def make_dataset(tmp: Path, drop=None, followup=False):
    raw, derived = tmp / "raw", tmp / "derived"
    raw.mkdir(); derived.mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for c in CONDS:
        for m in METHODS:
            for s in range(5):
                if drop == (c, m, s):
                    continue
                fake_run(raw, c, m, s, rng)
                rows.append({"run": f"{c}_{m}_s{s}", "condition": c, "method": m, "seed": s,
                             "untrained_noise_sd": 0.03 if "small" in m or "sde" in m else 1.0,
                             "untrained_mean_abs_corr": 0.0 if "ppo" in m else 0.01,
                             "trained_noise_sd": 0.1, "trained_mean_abs_corr": 0.0 if "ppo" in m else 0.02})

    if followup:  # own RNG so the main runs are identical; a later commit, as in reality
        rng_fu = np.random.default_rng(1)
        for c in CONDS:
            for s in range(5):
                fake_run(raw, c, "ppo_matched", s, rng_fu, commit="fff9999aaa")
                rows.append({"run": f"{c}_ppo_matched_s{s}", "condition": c, "method": "ppo_matched", "seed": s,
                             "untrained_noise_sd": 0.143, "untrained_mean_abs_corr": 0.0,
                             "trained_noise_sd": 0.12, "trained_mean_abs_corr": 0.0})
    import csv
    with open(derived / "policy_noise.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    base = {"solved_fraction": 0.15, "final_error": 0.9}
    (derived / "reference_baselines.json").write_text(json.dumps({"random_actions": base, "zero_actions": base}))
    return raw, derived


def build(raw, derived, out, *extra):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "build_paper_assets.py"), "--raw", str(raw),
                           "--derived", str(derived), "--out-root", str(out), *extra],
                          capture_output=True, text=True, timeout=1200)


@pytest.mark.slow
def test_full_build_recovers_planted_effect(tmp_path):
    raw, derived = make_dataset(tmp_path)
    out = tmp_path / "out"
    r = build(raw, derived, out)
    assert r.returncode == 0, r.stdout + r.stderr
    for f in EXPECTED_FIGS:
        assert (out / "figures" / f"{f}.pdf").stat().st_size > 1000, f
    for t in EXPECTED_TABLES:
        assert (out / "results" / "tables" / f"{t}.tex").exists(), t
    integrity = (out / "results" / "summary" / "integrity.md").read_text()
    assert "All checks passed" in integrity
    hyp = (out / "results" / "summary" / "hypotheses.md").read_text()
    assert "**Verdict H1: SUPPORTED**" in hyp
    large = [l for l in hyp.splitlines() if l.startswith("- large noise")][0]
    large_verdict = hyp.splitlines()[hyp.splitlines().index(large) + 1]
    assert "SUPPORTED" in large_verdict and "NOT" not in large_verdict, hyp
    numbers = (out / "results" / "summary" / "numbers.tex").read_text()
    assert r"\newcommand{\PPODenseAUC}" in numbers and r"\newcommand{\HTwoLargeNoiseSlope}" in numbers
    manifest = json.loads((out / "results" / "summary" / "manifest.json").read_text())
    assert manifest["incomplete"] is False and len(manifest["assets"]) >= 30


@pytest.mark.slow
def test_build_refuses_when_a_run_is_missing(tmp_path):
    raw, derived = make_dataset(tmp_path, drop=("hold25", "lattice", 3))
    r = build(raw, derived, tmp_path / "out")
    assert r.returncode != 0
    assert "missing runs: hold25_lattice seeds [3]" in r.stdout
    r2 = build(raw, derived, tmp_path / "out2", "--allow-incomplete")
    assert r2.returncode == 0
    assert "[INCOMPLETE]" in (tmp_path / "out2" / "results" / "tables" / "main_results.tex").read_text()


@pytest.mark.slow
def test_followup_is_separate_and_cannot_change_main_results(tmp_path):
    """Adding the exploratory follow-up runs must leave every pre-registered output unchanged."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    raw_a, der_a = make_dataset(a)
    raw_b, der_b = make_dataset(b, followup=True)
    ra, rb = build(raw_a, der_a, a / "out"), build(raw_b, der_b, b / "out")
    assert ra.returncode == 0, ra.stdout + ra.stderr
    assert rb.returncode == 0, rb.stdout + rb.stderr
    sa, sb = a / "out" / "results", b / "out" / "results"
    # pre-registered outputs identical
    assert (sa / "summary" / "hypotheses.md").read_text() == (sb / "summary" / "hypotheses.md").read_text()
    for t in EXPECTED_TABLES:
        assert (sa / "tables" / f"{t}.csv").read_text() == (sb / "tables" / f"{t}.csv").read_text(), t
    # main integrity still passes although the follow-up comes from another commit
    integ = (sb / "summary" / "integrity.md").read_text()
    assert "All checks passed" in integ and "Exploratory follow-up" in integ
    assert "fff9999" in integ and "abc1234" in integ
    # follow-up outputs exist, with a verdict, and only in the follow-up build
    fu = (sb / "summary" / "followup.md").read_text()
    assert "**Verdict (Addendum A):" in fu and "NO VERDICT" not in fu
    assert (b / "out" / "figures" / "fig_followup.pdf").stat().st_size > 1000
    assert (sb / "tables" / "followup_tabular.tex").exists()
    assert not (sa / "summary" / "followup.md").exists()
    nums = (sb / "summary" / "numbers.tex").read_text()
    assert r"\newcommand{\FUHoldTwentyFiveDiff}" in nums and r"\newcommand{\PPOmatchedNoiseInit}" in nums
    assert r"\newcommand{\NRuns}{80}" in nums  # follow-up runs are not counted as main runs
