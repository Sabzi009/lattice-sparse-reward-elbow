"""Loading runs, computing metrics and the pre-registered statistics.

Every number reported in the paper is computed here from results/raw/. Conventions:
- point estimate across seeds: interquartile mean (IQM, 25% trimmed mean; Agarwal et al., 2021)
- uncertainty: 95% percentile bootstrap confidence interval over seeds (10,000 resamples, fixed RNG)
- cross-check in the module starter's convention: mean, SD and 95% percentile bootstrap CI of the mean
- comparisons between two methods: difference of IQMs with a bootstrap CI that resamples each
  method's seeds independently, plus the probability of improvement P(X > Y) over all seed pairs
"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import stats

RUN_RE = re.compile(r"^(dense|hold\d+)_(.+)_s(\d+)$")
CONDITIONS = ["dense", "hold1", "hold10", "hold25"]
METHODS = ["ppo", "ppo_small", "lattice", "lattice_sde"]
# Exploratory follow-up, added after the main results (docs/PREREGISTRATION.md, Addendum A). Kept apart from
# METHODS so that every pre-registered output is computed from the 80 main runs only.
FOLLOWUP_METHODS = ["ppo_matched"]
MATCHED_NOISE_SD = 0.143  # median trained noise s.d. of the 20 state-dependent Lattice runs (results/derived/policy_noise.csv)
# Files that determine how a run is trained; the follow-up must use the same versions as the main runs.
TRAINING_CODE = ["src/elbow/env.py", "src/elbow/agents.py", "src/elbow/callbacks.py", "src/elbow/evaluation.py",
                 "src/lattice_port", "scripts/train.py"]
PILOT_SEED = 100
BUDGET = 600_000
THRESHOLD = 0.9
N_BOOT = 10_000

# Pairs compared in H2 (structure) and H3 (noise size). Each pair is (independent noise, Lattice).
STRUCTURE_PAIRS = {"large noise": ("ppo", "lattice"), "small noise": ("ppo_small", "lattice_sde")}
NOISE_PAIRS = {"independent": ("ppo", "ppo_small"), "Lattice": ("lattice", "lattice_sde")}


@dataclass
class Run:
    name: str
    condition: str
    method: str
    seed: int
    path: Path
    curve: dict = field(default_factory=dict)
    final: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    config: dict = field(default_factory=dict)

    @property
    def explore(self):
        return dict(np.load(self.path / "exploration.npz"))

    @property
    def traj(self):
        return dict(np.load(self.path / "final_trajectories.npz"))


def load_runs(raw: Path, pilot: bool = False) -> dict[tuple[str, str], list[Run]]:
    import yaml
    runs = defaultdict(list)
    for d in sorted(Path(raw).iterdir()):
        m = RUN_RE.match(d.name)
        if not m or not (d / "final_eval.json").exists():
            continue
        cond, method, seed = m.group(1), m.group(2), int(m.group(3))
        if (seed == PILOT_SEED) != pilot:
            continue
        rows = list(csv.DictReader(open(d / "eval_curve.csv")))
        r = Run(d.name, cond, method, seed, d,
                curve={k: np.array([float(x[k]) for x in rows]) for k in rows[0]},
                final=json.load(open(d / "final_eval.json"))["summary"],
                meta=json.load(open(d / "meta.json")),
                config=yaml.safe_load(open(d / "config.yaml")))
        runs[(cond, method)].append(r)
    for v in runs.values():
        v.sort(key=lambda r: r.seed)
    return dict(runs)


# ---------- per-run metrics ----------

def steps_to_threshold(run: Run, thr: float = THRESHOLD) -> float:
    """First evaluation step at which the solved fraction reached `thr`; the budget if never."""
    sf, t = run.curve["solved_fraction"], run.curve["timesteps"]
    hit = np.where(sf >= thr)[0]
    return float(t[hit[0]]) if len(hit) else float(BUDGET)


def reached_threshold(run: Run, thr: float = THRESHOLD) -> bool:
    return bool(np.any(run.curve["solved_fraction"] >= thr))


def auc(run: Run) -> float:
    """Normalised area under the solved-fraction learning curve (trapezoid over 0..budget)."""
    t, y = run.curve["timesteps"], run.curve["solved_fraction"]
    return float(np.trapezoid(y, t) / (t[-1] - t[0]))


def co_contraction(run: Run) -> float:
    """Mean over evaluation episodes and steps of min(flexor, extensor) activation (after 0.5 s)."""
    act = run.traj["act"]  # episodes x steps x 6; order TRIlong TRIlat TRImed BIClong BICshort BRA
    ext, flex = act[:, 25:, 0:3].mean(-1), act[:, 25:, 3:6].mean(-1)
    return float(np.minimum(ext, flex).mean())


METRICS = {
    "steps_to_90": ("Steps to 90% solved", steps_to_threshold, "lower"),
    "auc": ("Area under learning curve", auc, "higher"),
    "solved": ("Final solved fraction", lambda r: r.final["solved_fraction"], "higher"),
    "held25": ("Final held-25 rate", lambda r: r.final["held_25"], "higher"),
    "effort": ("Final muscle effort", lambda r: r.final["effort"], "lower"),
    "cocontraction": ("Co-contraction", co_contraction, "lower"),
    "final_error_deg": ("Final error (deg)", lambda r: np.degrees(r.final["final_error"]), "lower"),
}


def values(runs, cond, method, metric) -> np.ndarray:
    fn = METRICS[metric][1]
    return np.array([fn(r) for r in runs.get((cond, method), [])], float)


# ---------- aggregate statistics ----------

def iqm(x) -> float:
    x = np.asarray(x, float)
    return float(stats.trim_mean(x, 0.25)) if len(x) else float("nan")


def _boot_iqm(x: np.ndarray, n: int, rng) -> np.ndarray:
    """IQM of `n` bootstrap resamples of the seeds (axis 0), vectorised. x: (seeds,) or (seeds, T)."""
    idx = rng.integers(0, x.shape[0], (n, x.shape[0]))
    return stats.trim_mean(x[idx], 0.25, axis=1)


def bootstrap_ci(x, n=N_BOOT, seed=0):
    """95% percentile bootstrap CI of the IQM over seeds. Works on (seeds,) or (seeds, T) arrays."""
    x = np.asarray(x, float)
    if x.shape[0] < 2:
        v = stats.trim_mean(x, 0.25, axis=0) if x.shape[0] else np.nan
        return (float(v), float(v)) if np.ndim(v) == 0 else (v, v)
    b = _boot_iqm(x, n, np.random.default_rng(seed))
    lo, hi = np.percentile(b, 2.5, axis=0), np.percentile(b, 97.5, axis=0)
    return (float(lo), float(hi)) if np.ndim(lo) == 0 else (lo, hi)


def bootstrap_ci_mean(x, n=N_BOOT, seed=0):
    """95% percentile bootstrap CI of the MEAN over seeds: the module starter repository's method."""
    x = np.asarray(x, float)
    if len(x) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarise(x) -> dict:
    """IQM with bootstrap CI (primary, Agarwal et al. 2021) and mean, SD and bootstrap CI of the mean
    (the module starter repository's convention), so both can be reported."""
    lo, hi = bootstrap_ci(x)
    mlo, mhi = bootstrap_ci_mean(x)
    return {"n": int(len(x)), "iqm": iqm(x), "lo": lo, "hi": hi,
            "mean": float(np.mean(x)) if len(x) else float("nan"),
            "sd": float(np.std(x, ddof=1)) if len(x) > 1 else float("nan"),
            "mean_lo": mlo, "mean_hi": mhi}


def compare(x, y, n=N_BOOT, seed=0) -> dict:
    """Difference IQM(y) - IQM(x), bootstrap CI (independent resampling), and P(y > x)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    b = _boot_iqm(y, n, rng) - _boot_iqm(x, n, rng)
    p_improve = float(np.mean((y[None, :] > x[:, None]) + 0.5 * (y[None, :] == x[:, None]))) if len(x) and len(y) else float("nan")
    return {"diff": iqm(y) - iqm(x), "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5)),
            "p_y_gt_x": p_improve, "excludes_zero": bool(np.percentile(b, 2.5) > 0 or np.percentile(b, 97.5) < 0)}


def trend(runs, pair, metric, conditions=CONDITIONS, n=N_BOOT, seed=0) -> dict:
    """H2 trend: slope of the Lattice-minus-independent difference across increasingly sparse conditions
    (ordinal index 0..3), with a bootstrap CI that resamples seeds within every cell."""
    a, b = pair
    rng = np.random.default_rng(seed)
    cells = [(values(runs, c, a, metric), values(runs, c, b, metric)) for c in conditions]
    if any(len(x) == 0 or len(y) == 0 for x, y in cells):
        return {"slope": float("nan"), "lo": float("nan"), "hi": float("nan"), "excludes_zero": False}
    xs = np.arange(len(conditions), dtype=float)
    xc = xs - xs.mean()
    point = float(np.polyfit(xs, [iqm(y) - iqm(x) for x, y in cells], 1)[0])
    d = np.stack([_boot_iqm(y, n, rng) - _boot_iqm(x, n, rng) for x, y in cells], axis=1)  # (n, conditions)
    boots = (d - d.mean(1, keepdims=True)) @ xc / (xc @ xc)  # least-squares slope per resample
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"slope": point, "lo": float(lo), "hi": float(hi), "excludes_zero": bool(lo > 0 or hi < 0)}


# ---------- integrity checks ----------

def check_integrity(runs, expected_seeds=(0, 1, 2, 3, 4), conditions=CONDITIONS, methods=METHODS) -> list[str]:
    """Problems that would make the reported comparison invalid. Empty list = all good."""
    problems = []
    for c in conditions:
        for m in methods:
            seeds = [r.seed for r in runs.get((c, m), [])]
            missing = sorted(set(expected_seeds) - set(seeds))
            if missing:
                problems.append(f"missing runs: {c}_{m} seeds {missing}")
    all_runs = [r for (c, m), v in runs.items() for r in v if m in methods]
    budgets = {r.meta.get("total_timesteps") for r in all_runs}
    if len(budgets) > 1:
        problems.append(f"unequal training budgets: {budgets}")
    for r in all_runs:
        if r.meta.get("git_uncommitted_changes"):
            problems.append(f"{r.name}: trained with uncommitted code changes")
        if "_test" in r.name:
            problems.append(f"{r.name}: is a shortened test run")
    commits = {r.meta.get("git_commit") for r in all_runs}
    if len(commits) > 1:
        problems.append(f"runs come from {len(commits)} different code commits: {sorted(c[:7] for c in commits if c)}")
    pkgs = {json.dumps(r.meta.get("packages"), sort_keys=True) for r in all_runs}
    if len(pkgs) > 1:
        problems.append("runs used different package versions")
    return problems


def split_runs(runs):
    """(main runs, follow-up runs): the pre-registered design and the exploratory follow-up, kept apart."""
    main = {k: v for k, v in runs.items() if k[1] in METHODS}
    follow = {k: v for k, v in runs.items() if k[1] in FOLLOWUP_METHODS}
    return main, follow


def training_code_identical(repo: Path, commit_a: str, commit_b: str):
    """True if the training code is byte-identical between two commits, False if not, None if git cannot tell."""
    import subprocess
    if not commit_a or not commit_b:
        return None
    if commit_a == commit_b:
        return True
    try:
        r = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", commit_a, commit_b, "--", *TRAINING_CODE],
                           capture_output=True, timeout=30)
    except Exception:
        return None
    return {0: True, 1: False}.get(r.returncode)
