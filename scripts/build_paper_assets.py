"""ONE command that regenerates every figure, table and number used in the paper from raw results.

Usage (after training and `python scripts/analyse_policies.py`):
    python scripts/build_paper_assets.py
    python scripts/build_paper_assets.py --pilot            # pilot runs, for testing the pipeline
    python scripts/build_paper_assets.py --allow-incomplete # build with missing runs (marked as such)

Outputs
- figures/*.pdf|png                  every figure in the paper (vector PDF for LaTeX)
- results/tables/*.tex|csv           every table (LaTeX booktabs + CSV with full precision)
- results/summary/numbers.tex        a LaTeX macro for every number quoted in the text
- results/summary/numbers.json       the same numbers, machine-readable
- results/summary/hypotheses.md      pre-registered hypotheses with verdicts from the decision rules
- results/summary/integrity.md       completeness and validity checks on all runs
- results/summary/manifest.json      which script and inputs produced each asset

The build stops with an error if the integrity checks fail, unless --allow-incomplete is given,
in which case every output is stamped as INCOMPLETE so it cannot be mistaken for final.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from elbow import plotting as P  # noqa: E402
from elbow.agents import AUTHOR_PPO_KWARGS  # noqa: E402
from elbow.analysis import (CONDITIONS, FOLLOWUP_METHODS, MATCHED_NOISE_SD, METHODS, METRICS,  # noqa: E402
                            N_BOOT, NOISE_PAIRS, STRUCTURE_PAIRS, _boot_iqm, check_integrity, compare, iqm, load_runs,
                            split_runs,
                            summarise, training_code_identical, trend, values)

MACRO_METHOD = {"ppo": "PPO", "ppo_small": "PPOsmall", "lattice": "Lat", "lattice_sde": "LatSDE",
                "ppo_matched": "PPOmatched"}
MACRO_COND = {"dense": "Dense", "hold1": "HoldOne", "hold10": "HoldTen", "hold25": "HoldTwentyFive"}
MACRO_METRIC = {"steps_to_90": "StepsNinety", "auc": "AUC", "solved": "Solved", "held25": "HeldTwentyFive",
                "effort": "Effort", "cocontraction": "CoCon", "final_error_deg": "ErrorDeg"}
FMT = {"steps_to_90": lambda v: f"{v / 1000:.0f}k", "auc": "{:.3f}".format, "solved": "{:.3f}".format,
       "held25": "{:.2f}".format, "effort": "{:.3f}".format, "cocontraction": "{:.3f}".format,
       "final_error_deg": "{:.1f}".format}


class Assets:
    def __init__(self, root: Path, incomplete: bool):
        self.root, self.incomplete = root, incomplete
        self.fig_dir = root / "figures"
        self.tab_dir = root / "results" / "tables"
        self.sum_dir = root / "results" / "summary"
        for d in (self.fig_dir, self.tab_dir, self.sum_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.numbers, self.manifest = {}, {}

    def num(self, key: str, value: float, text: str):
        self.numbers[key] = {"value": float(value), "text": text}

    def record(self, files, inputs: str):
        for f in files:
            self.manifest[f] = {"script": "scripts/build_paper_assets.py", "inputs": inputs}

    def table(self, name: str, header: list[str], rows: list[list[str]], caption: str, csv_rows=None, colspec=None,
              wide: bool = False):
        stamp = r"\textbf{[INCOMPLETE]} " if self.incomplete else ""
        colspec = colspec or "l" + "c" * (len(header) - 1)
        env = "table*" if wide else "table"
        lines = [rf"\begin{{{env}}}[t]", r"\centering", r"\scriptsize", rf"\caption{{{stamp}{caption}}}",
                 rf"\label{{tab:{name}}}", rf"\begin{{tabular}}{{{colspec}}}", r"\toprule",
                 " & ".join(header) + r" \\", r"\midrule"]
        lines += [" & ".join(r) + r" \\" for r in rows]
        lines += [r"\bottomrule", r"\end{tabular}", rf"\end{{{env}}}"]
        (self.tab_dir / f"{name}.tex").write_text("\n".join(lines) + "\n")
        tabular = [rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
        tabular += [" & ".join(r) + r" \\" for r in rows] + [r"\bottomrule", r"\end{tabular}"]
        (self.tab_dir / f"{name}_tabular.tex").write_text("\n".join(tabular) + "\n")
        with open(self.tab_dir / f"{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(csv_rows or rows)
        self.record([f"results/tables/{name}.tex", f"results/tables/{name}_tabular.tex", f"results/tables/{name}.csv"],
                    "results/raw, results/derived")


def rp(width: str) -> str:
    """A left-aligned paragraph column of the given width (needs \\usepackage{array})."""
    return rf">{{\raggedright\arraybackslash}}p{{{width}}}"


def ci_text(s, metric):
    f = FMT[metric]
    return f"{f(s['iqm'])} [{f(s['lo'])}, {f(s['hi'])}]"


def tex_escape(s: str) -> str:
    return s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")


# ------------------------------------------------------------------ tables
def table_main(A, runs):
    header = ["Condition", "Method", "Steps to 90\\%", "AUC", "Final solved", "Held 25", "Effort", "Co-contr."]
    paper_cols = [0, 1, 2, 3, 4, 6, 7]  # the paper's table leaves out Held 25 to fit the page width
    rows, csv_rows, mean_rows = [], [], []
    for c in CONDITIONS:
        for m in METHODS:
            if (c, m) not in runs:
                continue
            cells, raw, mcells = [], [], []
            for metric in ("steps_to_90", "auc", "solved", "held25", "effort", "cocontraction"):
                v = values(runs, c, m, metric)
                s = summarise(v)
                cells.append(ci_text(s, metric))
                raw.append(f"IQM {s['iqm']:.6g} [{s['lo']:.6g}, {s['hi']:.6g}]; mean {s['mean']:.6g} "
                           f"(SD {s['sd']:.6g}) [{s['mean_lo']:.6g}, {s['mean_hi']:.6g}]; n={s['n']}")
                f = FMT[metric]
                sd_text = f"{s['sd'] / 1000:.0f}k" if metric == "steps_to_90" else f(s["sd"])
                mcells.append(f"{f(s['mean'])} $\\pm$ {sd_text}")
                base = f"{MACRO_METHOD[m]}{MACRO_COND[c]}{MACRO_METRIC[metric]}"
                A.num(base, s["iqm"], FMT[metric](s["iqm"]))
                A.num(base + "lo", s["lo"], FMT[metric](s["lo"]))
                A.num(base + "hi", s["hi"], FMT[metric](s["hi"]))
            n_reached = sum(int(x < 600_000) for x in values(runs, c, m, "steps_to_90"))
            A.num(f"{MACRO_METHOD[m]}{MACRO_COND[c]}NReached", n_reached, str(n_reached))
            rows.append([P.COND_LABEL[c], tex_escape(P.STYLE[m][0])] + cells)
            csv_rows.append([c, m] + raw)
            mean_rows.append([P.COND_LABEL[c], tex_escape(P.STYLE[m][0])] + mcells)
    A.table("main_results", [header[i] for i in paper_cols], [[r[i] for i in paper_cols] for r in rows],
            "Results for every method and reward condition: IQM over seeds with 95\\% bootstrap CI. "
            "Steps to 90\\% is censored at the 600k budget for runs that never reached it. "
            "Effort is the mean muscle activation of the final policy; co-contraction is the mean of "
            "min(flexor, extensor) activation after 0.5\\,s. Held-25 rates are in main_results.csv.",
            [[r[i] for i in paper_cols] for r in csv_rows], colspec="llccccc", wide=True)
    A.table("main_results_full", header, rows, "All metrics including held-25 rate (supplementary).", csv_rows,
            colspec="llcccccc", wide=True)
    A.table("main_results_mean_sd", header, mean_rows,
            "Supplementary: the same results as mean $\\pm$ SD over seeds (the module starter repository's "
            "convention); 95\\% bootstrap CIs of the mean are in main_results.csv.", colspec="llcccccc", wide=True)


def table_reproduction(A, runs, ref):
    header = ["Method", "Solved (paper)", "Solved (ours)", "Return (paper)", "Return (ours)", "Seeds (paper / ours)"]
    rows, csv_rows = [], []
    for m, key in (("ppo", "PPO"), ("lattice", "Lattice"), ("lattice_sde", "Lattice")):
        if ("dense", m) not in runs or key not in ref["values"]:
            continue
        pv = ref["values"][key]
        sol = summarise(values(runs, "dense", m, "solved"))
        ret = summarise(np.array([r.final["dense_return"] for r in runs[("dense", m)]]))
        rows.append([tex_escape(P.STYLE[m][0]), f"{pv['solved']}", ci_text(sol, "solved"),
                     f"{pv['reward']}", f"{ret['iqm']:.1f} [{ret['lo']:.1f}, {ret['hi']:.1f}]",
                     f"{ref['seeds']} / {sol['n']}"])
        csv_rows.append([m, pv["solved"], sol["iqm"], pv["reward"], ret["iqm"], f"{ref['seeds']}/{sol['n']}"])
        A.num(f"{MACRO_METHOD[m]}DenseReturn", ret["iqm"], f"{ret['iqm']:.1f}")
    note = "" if ref.get("verified") else " \\textbf{[paper values not yet verified against the PDF]}"
    A.table("reproduction", header, rows,
            "Reproduction of the paper's Elbow Pose result (dense reward, 600k steps). Paper values from "
            f"{ref['source']}; ours are IQM [95\\% CI] on our fixed evaluation set.{note}", csv_rows,
            colspec="lccccc")


def table_hyperparameters(A, cfg_example):
    rows = [[tex_escape(k.replace("_", " ")), f"{v}"] for k, v in AUTHOR_PPO_KWARGS.items()]
    rows += [["policy network", "LSTM 256 + MLP [256, 256] (actor and critic)"],
             ["activation", "ReLU"], ["parallel environments", str(cfg_example.get("n_envs", 16))],
             ["training budget", f"{cfg_example['total_timesteps']:,} steps"],
             ["observation / reward normalisation", "VecNormalize (as authors)"],
             ["Lattice: alpha, std clip, expln", "1, (0.001, 10), yes"],
             ["initial log std", "0 (SB3 default; the authors' script uses $-1$), lower for the small-noise PPO controls"],
             ["evaluation", f"{cfg_example.get('eval_episodes', 20)} episodes every "
                            f"{cfg_example.get('eval_every', 20000):,} steps; final: "
                            f"{cfg_example.get('final_eval_episodes', 50)} episodes"],
             ["seeds", ", ".join(map(str, cfg_example["seeds"]))]]
    A.table("hyperparameters", ["Setting", "Value"], rows,
            "Hyperparameters, shared by all methods and conditions (copied from the authors' Elbow Pose "
            "script, Lattice commit 846d02f). Every value is also in configs/.", colspec="l" + rp("4.6cm"))


def table_conditions(A, noise_rows):
    rows = []
    desc = {"ppo": "independent Gaussian, $\\log\\sigma_0=0$ (SB3 default)",
            "ppo_small": "independent Gaussian, $\\sigma_0$ matched to state-dep. Lattice",
            "lattice": "Lattice, not state-dependent (authors' README)",
            "lattice_sde": "Lattice, state-dependent, period 1 (authors' tables)"}
    for m in METHODS:
        rs = [r for r in (noise_rows or []) if r["method"] == m]
        sd = summarise(np.array([float(r["untrained_noise_sd"]) for r in rs])) if rs else None
        rows.append([tex_escape(P.STYLE[m][0]), desc[m], f"{sd['iqm']:.3f}" if sd else "--"])
        if sd:
            A.num(f"{MACRO_METHOD[m]}InitNoise", sd["iqm"], f"{sd['iqm']:.3f}")
    A.table("methods", ["Method", "Exploration noise", "Initial noise s.d. per muscle"], rows,
            "The four exploration methods (a 2x2 design: noise structure x starting noise size). "
            "Initial noise is measured on the untrained policies at the states visited in evaluation.",
            colspec=rp("1.75cm") + rp("3.9cm") + rp("1.2cm"))


def table_baselines(A, runs, ref_baselines):
    rows = []
    for name, key in (("Random actions", "random_actions"), ("Zero actions (do nothing)", "zero_actions")):
        s = ref_baselines[key]
        rows.append([name, f"{s['solved_fraction']:.3f}", f"{np.degrees(s['final_error']):.1f}"])
        A.num(f"Baseline{'Random' if 'random' in key else 'Zero'}Solved", s["solved_fraction"],
              f"{s['solved_fraction']:.3f}")
        # how sparse the hold rewards are for an untrained policy: share of the 50 evaluation episodes in which
        # the elbow stayed in the 10-degree window for at least 10 / 25 consecutive steps
        for kk, tag in (("held_10", "HeldTen"), ("held_25", "HeldTwentyFive")):
            if kk not in s:
                continue
            A.num(f"Baseline{'Random' if 'random' in key else 'Zero'}{tag}Pct", 100 * s[kk], f"{100 * s[kk]:.0f}")
    for m in METHODS:
        if ("dense", m) in runs:
            sol = summarise(values(runs, "dense", m, "solved"))
            err = summarise(values(runs, "dense", m, "final_error_deg"))
            rows.append([tex_escape(P.STYLE[m][0]) + " (dense, trained)", ci_text(sol, "solved"), f"{err['iqm']:.1f}"])
    A.table("baselines", ["Policy", "Solved fraction", "Final error (deg)"], rows,
            "Trained policies against reference policies on the same 50 evaluation targets "
            "(Section 8 of the brief: the scaled agent must exceed a random baseline).", colspec=rp("3.6cm") + "cc")


def table_compute(A, runs):
    all_runs = [r for v in runs.values() for r in v]
    mins = np.array([r.meta["total_seconds"] / 60 for r in all_runs])
    m0 = all_runs[0].meta
    rows = [["Hardware", tex_escape(f"{m0['platform']} ({m0['machine']}, {m0['cpu_count']} CPU threads)")],
            ["Python", m0["python"]]]
    rows += [[tex_escape(k), v] for k, v in m0["packages"].items()]
    rows += [["Runs", str(len(all_runs))], ["Threads per run", "1 (several runs in parallel)"],
             ["Wall time per run", f"{np.median(mins):.0f} min (median; range {mins.min():.0f}--{mins.max():.0f})"],
             ["Total compute", f"{mins.sum() / 60:.1f} CPU-hours"]]
    A.num("ComputeMinutesPerRun", np.median(mins), f"{np.median(mins):.0f}")
    A.num("ComputeTotalHours", mins.sum() / 60, f"{mins.sum() / 60:.1f}")
    A.num("NRuns", len(all_runs), str(len(all_runs)))
    for m in METHODS:   # cost of each exploration method (median wall time per run, training + evaluation)
        mm = [r.meta["total_seconds"] / 60 for c in CONDITIONS for r in runs.get((c, m), [])]
        if mm:
            A.num(f"{MACRO_METHOD[m]}MinutesPerRun", float(np.median(mm)), f"{np.median(mm):.0f}")
    A.table("compute", ["Item", "Value"], rows, "Software, hardware and compute used for all reported runs.",
            colspec="l" + rp("5.6cm"))


def table_literature(A, path: Path):
    if not path.exists():
        return
    rows_in = list(csv.DictReader(open(path)))
    cols = ["Work", "Method", "Environment", "Contribution", "Baseline", "Metrics", "Strengths", "Limitations", "Relevance"]
    rows, unverified = [], 0
    for r in rows_in:
        mark = "" if r.get("verified", "").lower() == "yes" else "$^\\dagger$"
        unverified += mark != ""
        rows.append([tex_escape(r[c]) + (mark if c == "Work" else "") for c in cols])
    note = f" $^\\dagger$ Entry not yet checked against its source ({unverified} rows)." if unverified else ""
    A.table("literature", cols, rows, "Comparison of related work (Section 7 of the brief)." + note,
            colspec=rp("1.55cm") * len(cols), wide=True)


# ------------------------------------------------------------------ hypotheses
MIN_SEEDS_FOR_VERDICT = 3


def _enough(*arrays):
    return all(len(a) >= MIN_SEEDS_FOR_VERDICT for a in arrays)


def hypotheses(A, runs):
    lines = ["# Pre-registered hypotheses: results", "",
             "Decision rules are those in docs/PREREGISTRATION.md. Primary metric: AUC; secondary: steps to 90%.", ""]
    # H1
    lines += ["## H1: hold rewards slow learning for every method", ""]
    h1 = []
    for m in METHODS:
        x, y = values(runs, "dense", m, "auc"), values(runs, "hold25", m, "auc")
        if len(x) and len(y):
            r = compare(x, y)
            h1.append((r["hi"] < 0) if _enough(x, y) else None)
            A.num(f"HOne{MACRO_METHOD[m]}Diff", r["diff"], f"{r['diff']:.3f}")
            A.num(f"HOne{MACRO_METHOD[m]}DiffLo", r["lo"], f"{r['lo']:.3f}")
            A.num(f"HOne{MACRO_METHOD[m]}DiffHi", r["hi"], f"{r['hi']:.3f}")
            lines.append(f"- {m}: AUC(hold25) - AUC(dense) = {r['diff']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}], "
                         f"P(hold25 > dense) = {r['p_y_gt_x']:.2f}")
    if not h1:
        verdict = "NO DATA"
    elif any(v is None for v in h1):
        verdict = f"NO VERDICT (fewer than {MIN_SEEDS_FOR_VERDICT} seeds per cell)"
    else:
        verdict = "SUPPORTED" if all(h1) else "NOT SUPPORTED"
    lines += ["", f"**Verdict H1: {verdict}**", ""]
    # H2
    lines += ["## H2 (main): Lattice's advantage over its noise-matched PPO grows as the reward gets sparser", ""]
    for name, pair in STRUCTURE_PAIRS.items():
        tr = trend(runs, pair, "auc")
        x, y = values(runs, "hold25", pair[0], "auc"), values(runs, "hold25", pair[1], "auc")
        if not (len(x) and len(y)):
            lines.append(f"- {name}: NO DATA"); continue
        adv = compare(x, y)
        tag = "LargeNoise" if name == "large noise" else "SmallNoise"
        A.num(f"HTwo{tag}Slope", tr["slope"], f"{tr['slope']:.3f}")
        A.num(f"HTwo{tag}SlopeLo", tr["lo"], f"{tr['lo']:.3f}")
        A.num(f"HTwo{tag}SlopeHi", tr["hi"], f"{tr['hi']:.3f}")
        A.num(f"HTwo{tag}AdvHoldTwentyFive", adv["diff"], f"{adv['diff']:.3f}")
        A.num(f"HTwo{tag}AdvHoldTwentyFiveLo", adv["lo"], f"{adv['lo']:.3f}")
        A.num(f"HTwo{tag}AdvHoldTwentyFiveHi", adv["hi"], f"{adv['hi']:.3f}")
        A.num(f"HTwo{tag}PImprove", adv["p_y_gt_x"], f"{adv['p_y_gt_x']:.2f}")
        if not _enough(x, y):
            v = f"NO VERDICT (fewer than {MIN_SEEDS_FOR_VERDICT} seeds per cell)"
        elif tr["lo"] > 0 and adv["lo"] > 0:
            v = "SUPPORTED"
        elif tr["hi"] < 0 or adv["hi"] < 0:
            v = "CONTRADICTED (effect in the opposite direction)"
        else:
            v = "INCONCLUSIVE (CIs include zero)"
        lines += [f"- {name} ({pair[1]} vs {pair[0]}): trend slope per sparsity step = {tr['slope']:.3f} "
                  f"[{tr['lo']:.3f}, {tr['hi']:.3f}]; advantage at hold 25 = {adv['diff']:.3f} "
                  f"[{adv['lo']:.3f}, {adv['hi']:.3f}], P(Lattice > PPO) = {adv['p_y_gt_x']:.2f}",
                  f"  - **Verdict: {v}**"]
    # H3
    lines += ["", "## H3: starting-noise size, not noise structure, explains the state-dependent Lattice's behaviour", ""]
    for c in CONDITIONS:
        if not all((c, m) in runs for m in METHODS):
            continue
        noise = compare(values(runs, c, "ppo_small", "auc"), values(runs, c, "ppo", "auc"))
        struct = compare(values(runs, c, "ppo_small", "auc"), values(runs, c, "lattice_sde", "auc"))
        eff = compare(values(runs, c, "ppo_small", "effort"), values(runs, c, "ppo", "effort"))
        for key, r in (("Noise", noise), ("Struct", struct), ("Effort", eff)):
            A.num(f"HThree{key}{MACRO_COND[c]}", r["diff"], f"{r['diff']:.3f}")
            A.num(f"HThree{key}{MACRO_COND[c]}Lo", r["lo"], f"{r['lo']:.3f}")
            A.num(f"HThree{key}{MACRO_COND[c]}Hi", r["hi"], f"{r['hi']:.3f}")
        lines.append(f"- {c}: noise-size effect AUC(PPO large) - AUC(PPO small) = {noise['diff']:.3f} "
                     f"[{noise['lo']:.3f}, {noise['hi']:.3f}]; structure effect at small noise "
                     f"AUC(Lattice sd) - AUC(PPO small) = {struct['diff']:.3f} [{struct['lo']:.3f}, {struct['hi']:.3f}]; "
                     f"effort(PPO large) - effort(PPO small) = {eff['diff']:.3f} [{eff['lo']:.3f}, {eff['hi']:.3f}]")
        lines.append(f"  - |noise effect| > |structure effect|: {abs(noise['diff']) > abs(struct['diff'])}")
    # H3 verdict, as pre-registered: dense condition, (a) noise effect on AUC > 0, (b) noise effect on effort > 0,
    # (c) |structure effect at small noise| < noise effect
    if all(("dense", m) in runs for m in METHODS):
        xs, xl = values(runs, "dense", "ppo_small", "auc"), values(runs, "dense", "ppo", "auc")
        xsd = values(runs, "dense", "lattice_sde", "auc")
        es, el = values(runs, "dense", "ppo_small", "effort"), values(runs, "dense", "ppo", "effort")
        if _enough(xs, xl, xsd, es, el):
            a, b, c = compare(xs, xl), compare(es, el), compare(xs, xsd)
            ok = a["lo"] > 0 and b["lo"] > 0 and abs(c["diff"]) < a["diff"]
            verdict = "SUPPORTED" if ok else "NOT SUPPORTED"
            lines += ["", f"(a) noise effect on AUC CI above 0: {a['lo'] > 0}; (b) noise effect on effort CI above 0: "
                      f"{b['lo'] > 0}; (c) |structure effect| < noise effect: {abs(c['diff']) < a['diff']}"]
            # Not part of the pre-registered rule, which compares the two point estimates in (c): the margin
            # noise effect - |structure effect|, with a bootstrap CI that resamples the shared small-noise PPO
            # cell once per resample.
            mg = _h3_margin(xs, xl, xsd)
            for k, v in (("", mg["diff"]), ("Lo", mg["lo"]), ("Hi", mg["hi"])):
                A.num(f"HThreeMarginDense{k}", v, f"{v:.3f}")
            lines += [f"Extra (not pre-registered): margin of (c), noise effect - |structure effect| = {mg['diff']:.3f} "
                      f"[{mg['lo']:.3f}, {mg['hi']:.3f}]"]
        else:
            verdict = f"NO VERDICT (fewer than {MIN_SEEDS_FOR_VERDICT} seeds per cell)"
        lines += ["", f"**Verdict H3: {verdict}**"]
    (A.sum_dir / "hypotheses.md").write_text("\n".join(lines) + "\n")
    A.record(["results/summary/hypotheses.md"], "results/raw")



def fig1_target(runs) -> float:
    """Target angle (deg) of the episode drawn at the top of Fig. 1 (dense PPO, seed 0, evaluation episode 1)."""
    r0 = next((r for r in runs.get(("dense", "ppo"), []) if r.seed == 0), None)
    try:
        return float(np.degrees(r0.traj["target"][1]))
    except Exception:
        return 70.0


def latsde_noise_by_condition(A, runs, noise_rows):
    """Trained noise of the state-dependent Lattice per reward condition, and its rank correlation with effort."""
    if not noise_rows:
        return
    from scipy.stats import spearmanr
    noise, effort = [], []
    for c in CONDITIONS:
        rows = {int(r["seed"]): float(r["trained_noise_sd"]) for r in noise_rows
                if r["method"] == "lattice_sde" and r["condition"] == c}
        if not rows:
            continue
        v = np.array(list(rows.values()))
        A.num(f"LatSDENoiseTrained{MACRO_COND[c]}", iqm(v), f"{iqm(v):.3f}")
        for r in runs.get((c, "lattice_sde"), []):
            if r.seed in rows:
                noise.append(rows[r.seed]); effort.append(values({(c, "x"): [r]}, c, "x", "effort")[0])
    if len(noise) >= 5:
        rho = float(spearmanr(noise, effort).correlation)
        A.num("LatSDENoiseEffortRho", rho, f"{rho:.2f}")


def _h3_margin(xs, xl, xsd, n=N_BOOT, seed=0) -> dict:
    """(IQM(xl) - IQM(xs)) - |IQM(xsd) - IQM(xs)| with a 95% percentile bootstrap CI over seeds."""
    xs, xl, xsd = (np.asarray(v, float) for v in (xs, xl, xsd))
    rng = np.random.default_rng(seed)
    bs, bl, bsd = (_boot_iqm(v, n, rng) for v in (xs, xl, xsd))
    b = (bl - bs) - np.abs(bsd - bs)
    return {"diff": (iqm(xl) - iqm(xs)) - abs(iqm(xsd) - iqm(xs)),
            "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5))}


# ------------------------------------------------------------------ noise size before and after training
def noise_numbers(A, noise_rows):
    """IQM noise s.d. per muscle, untrained and trained, pooled over conditions and seeds, for every method."""
    if not noise_rows:
        return
    for m in METHODS + FOLLOWUP_METHODS:
        rows = [r for r in noise_rows if r["method"] == m]
        if not rows:
            continue
        for stage, tag in (("untrained", "Init"), ("trained", "Trained")):
            v = np.array([float(r[f"{stage}_noise_sd"]) for r in rows])
            A.num(f"{MACRO_METHOD[m]}Noise{tag}", iqm(v), f"{iqm(v):.3f}")
            A.num(f"{MACRO_METHOD[m]}Noise{tag}Min", v.min(), f"{v.min():.3f}")
            A.num(f"{MACRO_METHOD[m]}Noise{tag}Max", v.max(), f"{v.max():.3f}")
            c = np.array([float(r[f"{stage}_mean_abs_corr"]) for r in rows])
            A.num(f"{MACRO_METHOD[m]}Corr{tag}", iqm(c), f"{iqm(c):.3f}")
            A.num(f"{MACRO_METHOD[m]}Corr{tag}Min", c.min(), f"{c.min():.3f}")
            A.num(f"{MACRO_METHOD[m]}Corr{tag}Max", c.max(), f"{c.max():.3f}")


def latent_share_numbers(A, share_rows, noise_rows):
    """How much of Lattice's noise is the correlated latent part (scripts/analyse_latent_share.py).

    Share = latent variance / total variance per muscle; latent-only correlation = correlation the latent
    term alone would give. Pooled over conditions and seeds, like noise_numbers. Skipped if the file is
    missing (it needs the trained models). Checks that its total correlation equals policy_noise.csv."""
    if not share_rows:
        return
    if noise_rows:
        ref = {r["run"]: r for r in noise_rows}
        for r in share_rows:
            for stage in ("untrained", "trained"):
                d = abs(float(r[f"{stage}_total_corr"]) - float(ref[r["run"]][f"{stage}_mean_abs_corr"]))
                if d > 1e-6:
                    sys.exit(f"latent_share.csv and policy_noise.csv disagree for {r['run']} ({stage}): {d}")
    for m in ("lattice", "lattice_sde"):
        rows = [r for r in share_rows if r["method"] == m]
        if not rows:
            continue
        for stage, tag in (("untrained", "Init"), ("trained", "Trained")):
            for col, name in (("latent_share", "LatentShare"), ("latent_only_corr", "LatentCorr")):
                v = np.array([float(r[f"{stage}_{col}"]) for r in rows])
                A.num(f"{MACRO_METHOD[m]}{name}{tag}", iqm(v), f"{iqm(v):.3f}")
                A.num(f"{MACRO_METHOD[m]}{name}{tag}Min", v.min(), f"{v.min():.3f}")
                A.num(f"{MACRO_METHOD[m]}{name}{tag}Max", v.max(), f"{v.max():.3f}")
    fell = sum(float(r["trained_latent_share"]) < float(r["untrained_latent_share"]) for r in share_rows)
    rose = sum(float(r["trained_latent_only_corr"]) > float(r["untrained_latent_only_corr"]) for r in share_rows)
    A.num("LatentNRuns", len(share_rows), str(len(share_rows)))
    A.num("LatentShareFellN", fell, str(fell))
    A.num("LatentCorrRoseN", rose, str(rose))


# ------------------------------------------------------------------ exploratory follow-up (Addendum A)
FU_PAIR = ("ppo_matched", "lattice_sde")


def followup(A, main_runs, fu_runs, noise_rows, problems):
    """State-dependent Lattice against PPO whose starting noise equals the trained Lattice noise.

    Decision rule fixed before the follow-up runs (docs/PREREGISTRATION.md, Addendum A), applied to
    d = AUC(lattice_sde) - AUC(ppo_matched) in each condition:
      NOISE SIZE SUFFICES  if the 95% CI of d is not above 0 in any condition;
      STRUCTURE ADDS       if the 95% CI of d is above 0 in at least two conditions;
      MIXED                otherwise.
    """
    runs = {**main_runs, **fu_runs}
    lines = ["# Exploratory follow-up (Addendum A): results", "",
             "Added AFTER the main results, to test one explanation they suggested. Not a pre-registered "
             "hypothesis: report it as exploratory.", "",
             f"Method `ppo_matched`: PPO with starting noise s.d. {MATCHED_NOISE_SD} per muscle (median trained noise "
             "of the 20 state-dependent Lattice runs). Comparison: d = AUC(lattice_sde) - AUC(ppo_matched).", ""]
    if problems:
        lines += ["## Integrity", ""] + [f"- PROBLEM: {p}" for p in problems] + [""]
    header = ["Condition", "PPO small", "Lattice state-dep.", "PPO matched", "Lattice state-dep. $-$ PPO matched", "P(Lattice better)"]
    rows, above = [], 0
    for c in CONDITIONS:
        x, y = values(runs, c, FU_PAIR[0], "auc"), values(runs, c, FU_PAIR[1], "auc")
        if not len(x) or not len(y):
            continue
        cells = []
        for m in ("ppo_small", "lattice_sde", "ppo_matched"):
            sm = summarise(values(runs, c, m, "auc"))
            cells.append(f"{sm['iqm']:.3f} [{sm['lo']:.3f}, {sm['hi']:.3f}]")
            A.num(f"FU{MACRO_METHOD[m]}{MACRO_COND[c]}AUC", sm["iqm"], f"{sm['iqm']:.3f}")
        d = compare(x, y)
        above += int(d["lo"] > 0)
        tag = f"FU{MACRO_COND[c]}"
        A.num(f"{tag}Diff", d["diff"], f"{d['diff']:.3f}")
        A.num(f"{tag}DiffLo", d["lo"], f"{d['lo']:.3f}")
        A.num(f"{tag}DiffHi", d["hi"], f"{d['hi']:.3f}")
        A.num(f"{tag}PImprove", d["p_y_gt_x"], f"{d['p_y_gt_x']:.2f}")
        rows.append([P.COND_LABEL[c], *cells, f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]",
                     f"{d['p_y_gt_x']:.2f}"])
        lines.append(f"- {c}: d = {d['diff']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}], P(Lattice sd > PPO matched) = "
                     f"{d['p_y_gt_x']:.2f}; n = {len(y)} vs {len(x)}")
    seeds_ok = all(len(values(runs, c, m, "auc")) >= 3 for c in CONDITIONS for m in FU_PAIR if (c, m) in runs)
    if not rows or not seeds_ok:
        verdict = "NO VERDICT (fewer than 3 seeds or no conditions)"
    elif above >= 2:
        verdict = "STRUCTURE ADDS (CI above 0 in at least two conditions)"
    elif above == 0:
        verdict = "NOISE SIZE SUFFICES (CI not above 0 in any condition)"
    else:
        verdict = "MIXED (CI above 0 in exactly one condition)"
    if problems:
        verdict += " [INCOMPLETE FOLLOW-UP]"
    lines += ["", f"**Verdict (Addendum A): {verdict}**", ""]
    if noise_rows:
        lines += ["## Noise s.d. per muscle (IQM over runs; untrained -> trained)", ""]
        for m in METHODS + FOLLOWUP_METHODS:
            r_ = [r for r in noise_rows if r["method"] == m]
            if r_:
                u = iqm(np.array([float(r["untrained_noise_sd"]) for r in r_]))
                t = iqm(np.array([float(r["trained_noise_sd"]) for r in r_]))
                lines.append(f"- {m}: {u:.3f} -> {t:.3f} (n = {len(r_)})")
    A.num("FUNConditionsAbove", above, str(above))
    A.num("MatchedNoiseTarget", MATCHED_NOISE_SD, f"{MATCHED_NOISE_SD:.3f}")
    all_fu = [r for v in fu_runs.values() for r in v]
    log_stds = {float(r.config.get("log_std_init", 0.0)) for r in all_fu}
    if len(log_stds) == 1:
        v = log_stds.pop()
        A.num("MatchedLogStd", v, f"{v:.2f}")
    sde = [float(r["trained_noise_sd"]) for r in noise_rows or [] if r["method"] == "lattice_sde"]
    if sde:  # record whether the matched value is what Addendum A says it is
        med = float(np.median(sde))
        ok = abs(med - MATCHED_NOISE_SD) <= 5e-4
        lines.append(f"- Check: matched value {MATCHED_NOISE_SD} {'equals' if ok else 'DIFFERS FROM'} the median "
                     f"trained noise of the {len(sde)} state-dependent Lattice runs ({med:.4f}).")
    A.num("FUNRuns", len(all_fu), str(len(all_fu)))
    mins = [r.meta.get("total_seconds", 0) / 60 for r in all_fu]
    if mins:
        A.num("FUComputeHours", sum(mins) / 60, f"{sum(mins) / 60:.1f}")
    A.table("followup", header, rows,
            "Exploratory follow-up (added after the main results). Area under the learning curve, IQM [95\\% "
            "bootstrap CI] over five seeds. PPO matched starts with the noise the state-dependent Lattice reaches "
            "by the end of training.", rows, colspec="l" + "c" * (len(header) - 1), wide=True)
    (A.sum_dir / "followup.md").write_text("\n".join(lines) + "\n")
    A.record(["results/summary/followup.md"], "results/raw/*_ppo_matched_*, *_ppo_small_*, *_lattice_sde_*")
    print("Follow-up:", verdict)


def followup_integrity(main_runs, fu_runs, seeds):
    problems = check_integrity(fu_runs, expected_seeds=seeds, methods=FOLLOWUP_METHODS)
    main_commits = {r.meta.get("git_commit") for v in main_runs.values() for r in v}
    fu_commits = {r.meta.get("git_commit") for v in fu_runs.values() for r in v}
    notes = [f"follow-up runs from commit(s) {sorted(str(c)[:7] for c in fu_commits if c)}; "
             f"main runs from {sorted(str(c)[:7] for c in main_commits if c)}"]
    for a in sorted(c for c in main_commits if c):
        for b in sorted(c for c in fu_commits if c):
            same = training_code_identical(ROOT, a, b)
            if same is False:
                problems.append(f"training code differs between main commit {a[:7]} and follow-up commit {b[:7]}")
            notes.append(f"training code identical between {a[:7]} and {b[:7]}: "
                         f"{'yes' if same else 'NOT VERIFIED (git could not compare)' if same is None else 'NO'}")
    pk_main = {json.dumps(r.meta.get("packages"), sort_keys=True) for v in main_runs.values() for r in v}
    pk_fu = {json.dumps(r.meta.get("packages"), sort_keys=True) for v in fu_runs.values() for r in v}
    if pk_fu - pk_main:
        problems.append("follow-up runs used different package versions from the main runs")
    budgets = {r.meta.get("total_timesteps") for v in {**main_runs, **fu_runs}.values() for r in v}
    if len(budgets) > 1:
        problems.append(f"follow-up budget differs from the main runs: {budgets}")
    return problems, notes


# ------------------------------------------------------------------ paper sync
def sync_paper(out_root: Path):
    """Copy the latest figures, tables and numbers into paper/ (git-ignored), if it exists."""
    import shutil
    paper = ROOT / "paper"
    if not paper.exists() or out_root != ROOT:
        return
    for sub in ("figures", "figures/arm", "tables"):
        (paper / sub).mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "figures").glob("*.pdf"):
        shutil.copy(f, paper / "figures" / f.name)
    for f in (ROOT / "figures" / "arm").glob("*.pdf"):
        shutil.copy(f, paper / "figures" / "arm" / f.name)
    for f in (ROOT / "results" / "tables").glob("*_tabular.tex"):
        shutil.copy(f, paper / "tables" / f.name)
    shutil.copy(ROOT / "results" / "summary" / "numbers.tex", paper / "numbers.tex")
    for f in (ROOT / "docs" / "latex").glob("*.tex"):
        shutil.copy(f, paper / f.name)
    print("Synced figures, tables and numbers into paper/")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--allow-incomplete", action="store_true")
    ap.add_argument("--raw", default=str(ROOT / "results" / "raw"))
    ap.add_argument("--derived", default=None)
    ap.add_argument("--out-root", default=str(ROOT))
    args = ap.parse_args()

    all_runs = load_runs(Path(args.raw), pilot=args.pilot)
    if not all_runs:
        sys.exit("no completed runs found in " + args.raw)
    # Every pre-registered output is computed from the main runs only; the follow-up is handled separately.
    runs, fu_runs = split_runs(all_runs)
    if not runs:
        sys.exit("no completed main runs found in " + args.raw)
    seeds = (100,) if args.pilot else (0, 1, 2, 3, 4)
    problems = check_integrity(runs, expected_seeds=seeds)
    out_root = Path(args.out_root) / ("_pilot_build" if args.pilot else "")
    A = Assets(out_root, incomplete=bool(problems))
    report = ["# Integrity checks", "", f"Built {datetime.now(timezone.utc).isoformat()}", "",
              f"Runs found: {sum(len(v) for v in runs.values())} in {len(runs)} conditions", ""]
    report += [f"- PROBLEM: {p}" for p in problems] or ["- All checks passed: every expected run present, "
                                                        "equal budgets, one clean code commit, identical package versions."]
    fu_problems = []
    if fu_runs:
        fu_problems, fu_notes = followup_integrity(runs, fu_runs, seeds)
        report += ["", "## Exploratory follow-up (Addendum A)", ""] + [f"- {n}" for n in fu_notes]
        report += [f"- PROBLEM: {p}" for p in fu_problems] or ["- All follow-up checks passed."]
    (A.sum_dir / "integrity.md").write_text("\n".join(report) + "\n")
    if problems and not args.allow_incomplete:
        print("\n".join(report))
        sys.exit("Integrity checks failed. Fix the runs, or pass --allow-incomplete to build stamped drafts.")

    derived = Path(args.derived) if args.derived else ROOT / "results" / ("derived_pilot" if args.pilot else "derived")
    noise_rows = list(csv.DictReader(open(derived / "policy_noise.csv"))) if (derived / "policy_noise.csv").exists() else None
    ref_base = json.load(open(derived / "reference_baselines.json")) if (derived / "reference_baselines.json").exists() else None
    ref = yaml.safe_load(open(ROOT / "docs" / "paper_reference_values.yaml"))
    cfg_example = next(iter(runs.values()))[0].config

    # Tables
    table_main(A, runs)
    table_reproduction(A, runs, ref)
    table_hyperparameters(A, cfg_example)
    table_conditions(A, noise_rows)
    if ref_base:
        table_baselines(A, runs, ref_base)
    table_compute(A, runs)
    table_literature(A, ROOT / "docs" / "literature_table.csv")
    hypotheses(A, runs)
    noise_numbers(A, noise_rows)
    latsde_noise_by_condition(A, runs, noise_rows)
    share_rows = list(csv.DictReader(open(derived / "latent_share.csv"))) if (derived / "latent_share.csv").exists() else None
    latent_share_numbers(A, share_rows, noise_rows)
    if fu_runs:
        if fu_problems and not args.allow_incomplete:
            print("Follow-up integrity problems (follow-up assets skipped; main assets built):")
            print("\n".join(f"- {p}" for p in fu_problems))
        else:
            followup(A, runs, fu_runs, noise_rows, fu_problems)
            A.record([f"figures/{f}" for f in P.fig_followup({**runs, **fu_runs}, A.fig_dir, noise_rows,
                                                               MATCHED_NOISE_SD)],
                     "results/raw/*_ppo_matched_*, *_ppo_small_*, *_lattice_sde_*; results/derived/policy_noise.csv")

    # Figures
    fd = A.fig_dir
    paper_lines = {"PPO": (ref["values"]["PPO"]["solved"], P.BLUE), "Lattice": (ref["values"]["Lattice"]["solved"], P.ORANGE)}
    for files, inputs in (
        (P.fig_reward_conditions(fd, target_deg=fig1_target(runs)), "results/raw/dense_ppo_s0 (target only)"),
        (P.fig_method(fd), "none (schematic)"),
        (P.fig_reproduction(runs, fd, paper_lines), "results/raw/dense_*; docs/paper_reference_values.yaml"),
        (P.fig_learning_curves(runs, fd), "results/raw/*/eval_curve.csv"),
        (P.fig_hypothesis(runs, fd, "auc"), "results/raw/*/eval_curve.csv"),
        (P.fig_hypothesis(runs, fd, "steps_to_90"), "results/raw/*/eval_curve.csv"),
        (P.fig_exploration(runs, fd, "hold25"), "results/raw/hold25_*/exploration.npz"),
        (P.fig_exploration(runs, fd, "dense"), "results/raw/dense_*/exploration.npz"),
        (P.fig_effort_noise(runs, fd, noise_rows), "results/raw/*/final_*; results/derived/policy_noise.csv"),
        (P.fig_trajectories(runs, fd, "dense"), "results/raw/dense_*/final_trajectories.npz"),
        (P.fig_trajectories(runs, fd, "hold25"), "results/raw/hold25_*/final_trajectories.npz"),
    ):
        A.record([f"figures/{f}" for f in files], inputs)

    # Numbers for the text
    macros = ["% Generated by scripts/build_paper_assets.py. Do not edit by hand.",
              "% Every number quoted in the paper text should come from one of these macros."]
    if A.incomplete:
        macros.append(r"\newcommand{\DraftWarning}{\textbf{[INCOMPLETE RESULTS]}}")
    for k, v in sorted(A.numbers.items()):
        macros.append(rf"\newcommand{{\{k}}}{{{v['text']}}}")
    (A.sum_dir / "numbers.tex").write_text("\n".join(macros) + "\n")
    (A.sum_dir / "numbers.json").write_text(json.dumps(A.numbers, indent=1))
    A.record(["results/summary/numbers.tex", "results/summary/numbers.json"], "results/raw, results/derived")

    raw_hash = hashlib.sha256("".join(sorted(r.name + str(r.final) for v in runs.values() for r in v)).encode()).hexdigest()[:12]
    (A.sum_dir / "manifest.json").write_text(json.dumps(
        {"built_utc": datetime.now(timezone.utc).isoformat(), "incomplete": A.incomplete,
         "raw_results_fingerprint": raw_hash, "assets": A.manifest}, indent=1))
    sync_paper(out_root)
    print(f"Built {len(A.manifest)} assets into {out_root} ({'INCOMPLETE' if A.incomplete else 'complete'}); "
          f"{len(A.numbers)} numbers; see results/summary/hypotheses.md")


if __name__ == "__main__":
    main()
