"""Every figure in the paper. Each function takes loaded runs and writes a vector PDF + PNG preview.

Encoding everywhere: colour = noise structure (blue = independent Gaussian, orange = Lattice);
line style / marker fill = starting noise size (solid, filled = large; dashed, open = small).
Uncertainty: shaded band / error bar = 95% bootstrap CI of the IQM over seeds.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from elbow.analysis import (BUDGET, CONDITIONS, METHODS, STRUCTURE_PAIRS, THRESHOLD,  # noqa: E402
                            bootstrap_ci, compare, iqm, values)

BLUE, ORANGE, GREY, GRID = "#257de0", "#f47230", "#8a8a8a", "#e6e6e6"
STYLE = {  # label, colour, linestyle, filled marker
    "ppo": ("PPO, large noise", BLUE, "-", True),
    "ppo_small": ("PPO, small noise", BLUE, "--", False),
    "lattice": ("Lattice, large noise", ORANGE, "-", True),
    "lattice_sde": ("Lattice (state-dep.), small noise", ORANGE, "--", False),
    # exploratory follow-up (not in METHODS, so it never enters the pre-registered figures)
    "ppo_matched": ("PPO, noise matched to trained Lattice", BLUE, ":", False),
}
MARKER = {"ppo_matched": "s"}  # every other method uses circles
COND_LABEL = {"dense": "Dense", "hold1": "Hold 1", "hold10": "Hold 10", "hold25": "Hold 25"}
COL, FULL = 3.5, 7.16  # IEEE column widths (inches)

plt.rcParams.update({
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "legend.fontsize": 6,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.edgecolor": "#888888", "axes.linewidth": 0.6,
    "xtick.color": "#555555", "ytick.color": "#555555", "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "lines.linewidth": 1.1,
    "svg.hashsalt": "lattice-sparse-reward-elbow",   # same SVG file on every rebuild
})


def _style(ax, xlabel=None, ylabel=None):
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)


def _save(fig, out: Path, name: str) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.svg", metadata={"Date": None})   # vector copy for the Word version
    fig.savefig(out / f"{name}.png", dpi=220)   # preview, and fallback for viewers without SVG
    plt.close(fig)
    return [f"{name}.pdf", f"{name}.svg", f"{name}.png"]


def _curve_band(runs_list, key="solved_fraction"):
    t = runs_list[0].curve["timesteps"]
    n = min(len(r.curve[key]) for r in runs_list)
    y = np.stack([r.curve[key][:n] for r in runs_list])
    from scipy import stats
    m = stats.trim_mean(y, 0.25, axis=0)
    lo, hi = bootstrap_ci(y, n=2000)
    return t[:n] / 1000, m, lo, hi


def _legend_handles(methods):
    from matplotlib.lines import Line2D
    return [Line2D([], [], color=STYLE[m][1], ls=STYLE[m][2], marker=MARKER.get(m, "o"), ms=3.5,
                   mfc=STYLE[m][1] if STYLE[m][3] else "white", label=STYLE[m][0]) for m in methods]


def _methods_present(runs, conditions):
    return [m for m in METHODS if any((c, m) in runs for c in conditions)]


def median_seed_run(rs):
    """The run with the median final solved fraction (the middle of five seeds): a typical example, so that a
    single-seed panel neither flatters nor penalises a method."""
    order = sorted(rs, key=lambda r: (r.final.get("solved_fraction", 0.0), r.seed))
    return order[len(order) // 2]


# ---------------------------------------------------------------- Figure: task and reward conditions
def fig_reward_conditions(out: Path, window_deg=10.0, target_deg=70.0):
    """Schematic: one illustrative elbow-angle trace and the reward each condition would give it.

    The trace starts at the fixed start pose (0 deg), heads for `target_deg` (the target of the episode in the
    top panel of Fig. 1), overshoots by about 15 deg, leaving the window once, and then settles."""
    t = np.arange(100) * 0.02
    target = float(target_deg)
    tau = 0.3125 / np.log(target / 15.0)          # first peak (t = 0.3125 s) overshoots by 15 deg
    angle = target * (1 - np.exp(-t / tau) * np.cos(2 * np.pi * 1.6 * t))
    dist = np.abs(angle - target)
    inside = dist < window_deg
    streak = np.zeros_like(t, dtype=int)
    for i in range(len(t)):
        streak[i] = (streak[i - 1] + 1 if i else 1) if inside[i] else 0
    fig, axes = plt.subplots(2, 1, figsize=(COL, 2.2), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    ax = axes[0]
    ax.axhspan(target - window_deg, target + window_deg, color="#d8e8fb", lw=0)
    ax.axhline(target, color="#7aa9dd", lw=0.6)
    ax.plot(t, angle, color="#333333", lw=1.0)
    ax.text(t[-1], target - window_deg - 3, "target window (10 deg)", ha="right", va="top", fontsize=6, color="#4a7fbf")
    _style(ax, None, "Elbow angle (deg)")
    ax = axes[1]
    dense = -np.radians(dist) + inside
    ax.plot(t, dense / np.max(np.abs(dense)), color=GREY, lw=1.0, label="Dense (scaled)")
    for k, ls in ((1, "-"), (10, "--"), (25, ":")):
        ax.step(t, (streak >= k).astype(float) + 0.0, where="post", lw=1.0, ls=ls, color="#333333",
                label=f"Hold {k}")
    ax.set_ylim(-1.15, 1.25)
    _style(ax, "Time in episode (s)", "Reward")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.42), fontsize=5.5)
    return _save(fig, out, "fig_reward_conditions")


# ---------------------------------------------------------------- Figure: where the exploration noise enters
def fig_method(out: Path):
    """Schematic: PPO adds independent noise to each muscle's action; Lattice also adds noise to the last hidden
    layer, which reaches the muscles through the output weights W and so arrives correlated."""
    from matplotlib.patches import FancyBboxPatch
    fig, axes = plt.subplots(2, 1, figsize=(COL, 1.9))
    rows = (("PPO", BLUE, False), ("Lattice", ORANGE, True))
    for ax, (name, col, latent) in zip(axes, rows):
        ax.set_xlim(0, 10); ax.set_ylim(0, 2.2); ax.axis("off")
        ax.text(0.0, 2.15, name, fontsize=7, fontweight="bold", color=col, va="top")

        def box(x, w, label, fc="white"):
            ax.add_patch(FancyBboxPatch((x, 0.6), w, 0.75, boxstyle="round,pad=0.02,rounding_size=0.12",
                                        fc=fc, ec="#555555", lw=0.7))
            ax.text(x + w / 2, 0.975, label, ha="center", va="center", fontsize=6, linespacing=1.1)

        def arrow(x0, x1, y=0.975):
            ax.annotate("", xy=(x1, y), xytext=(x0, y),
                        arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#555555", mutation_scale=6))

        def noise(x, label):
            ax.text(x, 1.85, label, ha="center", va="center", fontsize=6.5, color=col)
            ax.annotate("", xy=(x, 1.1), xytext=(x, 1.66),
                        arrowprops=dict(arrowstyle="-|>", lw=0.7, color=col, mutation_scale=6))
            ax.add_patch(plt.Circle((x, 0.975), 0.12, fc="white", ec=col, lw=0.7))
            ax.text(x, 0.975, "+", ha="center", va="center", fontsize=6, color=col)

        box(0.0, 1.3, "hidden\nlayer $z_t$", fc="#f4f4f4")
        if latent:
            arrow(1.3, 1.7); noise(1.82, r"$\alpha\,\xi^z_t$"); arrow(1.94, 2.3)
        else:
            arrow(1.3, 2.3)
        box(2.3, 1.3, "output\nweights $W$")
        arrow(3.6, 3.95)
        box(3.95, 1.3, "mean\naction $\\mu_t$")
        arrow(5.25, 5.63); noise(5.75, r"$\xi^a_t$"); arrow(5.87, 6.2)
        # one sampled perturbation per muscle (three flexors, then three extensors)
        if latent:
            dev = np.array([0.55, 0.62, 0.5, -0.5, -0.6, -0.45])
        else:
            dev = np.array([0.55, -0.6, 0.15, -0.3, 0.6, -0.1])
        xs = 6.45 + np.arange(6) * 0.36
        ax.plot([6.25, 8.4], [0.975, 0.975], color="#999999", lw=0.5)
        for xi, b in zip(xs, dev):
            ax.add_patch(plt.Rectangle((xi - 0.12, 0.975), 0.24, 0.62 * b, fc=col, ec="none", alpha=0.85))
        ax.text(xs[1], 0.1, "flexors", ha="center", fontsize=5.5, color="#555555")
        ax.text(xs[4], 0.1, "extensors", ha="center", fontsize=5.5, color="#555555")
        ax.text(8.6, 0.975, "correlated\nthrough $W$" if latent else "independent", ha="left", va="center",
                fontsize=5.5, color="#555555", linespacing=1.1)
    fig.subplots_adjust(hspace=0.12, left=0.01, right=0.99, top=0.99, bottom=0.01)
    return _save(fig, out, "fig_method")


# ---------------------------------------------------------------- Figure: reproduction
def fig_reproduction(runs, out: Path, paper_values: dict):
    methods = [m for m in ("ppo", "lattice", "lattice_sde") if ("dense", m) in runs]
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    for m in methods:
        t, y, lo, hi = _curve_band(runs[("dense", m)])
        label, colour, ls, _ = STYLE[m]
        ax.plot(t, y, color=colour, ls=ls, label=label)
        ax.fill_between(t, lo, hi, color=colour, alpha=0.15, lw=0)
    for key, (val, colour) in paper_values.items():
        ax.axhline(val, color=colour, lw=0.7, ls=":", label=f"Paper's final value: {key} ({val:.2f})")
    ax.set_ylim(0, 1.02)
    _style(ax, "Environment steps (thousands)", "Solved fraction")
    ax.legend(frameon=False, loc="lower right")
    return _save(fig, out, "fig_reproduction")


# ---------------------------------------------------------------- Figure: learning curves (main)
def fig_learning_curves(runs, out: Path):
    conds = [c for c in CONDITIONS if any(k[0] == c for k in runs)]
    methods = _methods_present(runs, conds)
    fig, axes = plt.subplots(1, len(conds), figsize=(FULL, 1.75), sharey=True, squeeze=False)
    for ax, c in zip(axes[0], conds):
        for m in methods:
            if (c, m) not in runs:
                continue
            t, y, lo, hi = _curve_band(runs[(c, m)])
            label, colour, ls, _ = STYLE[m]
            ax.plot(t, y, color=colour, ls=ls)
            ax.fill_between(t, lo, hi, color=colour, alpha=0.13, lw=0)
        ax.axhline(THRESHOLD, color=GREY, lw=0.5, ls=":")
        ax.set_title(COND_LABEL[c])
        ax.set_ylim(0, 1.02)
        _style(ax, "Steps (thousands)")
    axes[0][0].set_ylabel("Solved fraction")
    fig.legend(handles=_legend_handles(methods), loc="upper center", ncol=len(methods), frameon=False,
               bbox_to_anchor=(0.5, 1.13))
    return _save(fig, out, "fig_learning_curves")


# ---------------------------------------------------------------- Figure: hypothesis test
def _advantage(runs, cond, pair, metric):
    a, b = pair
    x, y = values(runs, cond, a, metric), values(runs, cond, b, metric)
    if not len(x) or not len(y):
        return None
    r = compare(x, y, n=2000)
    if metric == "steps_to_90":  # lower is better: report independent - Lattice in thousands
        return -r["diff"] / 1000, -r["hi"] / 1000, -r["lo"] / 1000
    return r["diff"], r["lo"], r["hi"]


def fig_hypothesis(runs, out: Path, metric="auc"):
    """Left: the metric per method across sparsity. Right: Lattice advantage over its noise-matched PPO."""
    conds = [c for c in CONDITIONS if any(k[0] == c for k in runs)]
    methods = _methods_present(runs, conds)
    x = np.arange(len(conds))
    off = dict(zip(METHODS, np.linspace(-0.2, 0.2, len(METHODS))))
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 1.9))
    fig.subplots_adjust(wspace=0.38)
    scale = 1000 if metric == "steps_to_90" else 1
    for m in methods:
        label, colour, ls, filled = STYLE[m]
        xs, ys, los, his = [], [], [], []
        for i, c in enumerate(conds):
            v = values(runs, c, m, metric) / scale
            if len(v):
                lo, hi = bootstrap_ci(v)
                xs.append(i + off[m]); ys.append(iqm(v)); los.append(lo); his.append(hi)
        if xs:
            axes[0].plot(xs, ys, color=colour, ls=ls, marker="o", ms=3.5, mfc=colour if filled else "white")
            axes[0].vlines(xs, los, his, color=colour, lw=0.9)
    ylab = {"auc": "Area under learning curve", "steps_to_90": "Steps to 90% solved (thousands)"}[metric]
    _style(axes[0], "Reward condition (sparser to the right)", ylab)
    axes[0].set_xticks(x, [COND_LABEL[c] for c in conds])
    if metric == "auc":
        axes[0].set_ylim(0, 1)
    axes[0].legend(handles=_legend_handles(methods), frameon=False, fontsize=5.5, loc="lower left")
    ax = axes[1]
    ax.axhline(0, color="#555555", lw=0.6)
    for k, (name, pair) in enumerate(STRUCTURE_PAIRS.items()):
        pts = [(i, _advantage(runs, c, pair, metric)) for i, c in enumerate(conds)]
        pts = [(i + (k - 0.5) * 0.15, p) for i, p in pts if p]
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys, los, his = zip(*[p[1] for p in pts])
        ls, filled = ("-", True) if name == "large noise" else ("--", False)
        ax.plot(xs, ys, color=ORANGE, ls=ls, marker="o", ms=3.5, mfc=ORANGE if filled else "white",
                label=f"{name}: {STYLE[pair[1]][0].split(',')[0]} vs {STYLE[pair[0]][0].split(',')[0]}")
        ax.vlines(xs, los, his, color=ORANGE, lw=0.9)
    ax.set_xticks(x, [COND_LABEL[c] for c in conds])
    adv = {"auc": "Lattice advantage in AUC", "steps_to_90": "Lattice advantage\n(thousand steps saved)"}[metric]
    _style(ax, "Reward condition (sparser to the right)", adv + "\n(> 0 = Lattice better)")
    ax.legend(frameon=False, fontsize=5.5)
    return _save(fig, out, f"fig_hypothesis_{metric}")


# ---------------------------------------------------------------- Figure: exploration mechanism
def fig_exploration(runs, out: Path, cond="hold25"):
    """Heat maps show each method's median-performing seed (by final solved fraction), named in its title."""
    methods = [m for m in METHODS if (cond, m) in runs]
    if not methods:
        return []
    fig = plt.figure(figsize=(FULL, 1.8))
    gs = fig.add_gridspec(1, len(methods) + 2, width_ratios=[1] * len(methods) + [0.25, 1.35], wspace=0.3,
                          top=0.8)
    for j, m in enumerate(methods):
        ax = fig.add_subplot(gs[0, j])
        r = median_seed_run(runs[(cond, m)])
        e = r.explore
        d = np.diff(np.concatenate([[0], e["timesteps"]]))
        keep = np.ones(len(d), bool)
        if len(d) > 2 and d[-1] < 0.5 * np.median(d):
            keep[-1] = False
        h = e["hist"][keep].astype(float)
        h = h / np.maximum(h.sum(1, keepdims=True), 1)
        b = np.degrees(e["angle_bins"])
        ax.imshow(h.T, origin="lower", aspect="auto", cmap="Blues", vmin=0, vmax=np.percentile(h, 99),
                  extent=[0, e["timesteps"][keep][-1] / 1000, b[0], b[-1]])
        ax.set_title(f"{STYLE[m][0]}\n(median seed: {r.seed})", fontsize=5.5)
        ax.set_xlabel("Steps (k)")
        if j == 0:
            ax.set_ylabel("Elbow angle visited (deg)")
        else:
            ax.set_yticklabels([])
    ax = fig.add_subplot(gs[0, -1])
    for m in methods:
        rs = runs[(cond, m)]
        n = min(len(r.explore["frac_reached"]) for r in rs)
        t = rs[0].explore["timesteps"][:n] / 1000
        y = np.stack([r.explore["frac_reached"][:n] for r in rs])
        label, colour, ls, _ = STYLE[m]
        ax.plot(t, [iqm(y[:, i][~np.isnan(y[:, i])]) if np.any(~np.isnan(y[:, i])) else np.nan for i in range(n)],
                color=colour, ls=ls)
    ax.set_ylim(0, 1.02)
    _style(ax, "Steps (thousands)", "Fraction of training episodes\nreaching the target (IQM)")
    fig.legend(handles=_legend_handles(methods), loc="upper center", ncol=len(methods), frameon=False,
               bbox_to_anchor=(0.5, 1.04), fontsize=6)
    return _save(fig, out, f"fig_exploration_{cond}")


# ---------------------------------------------------------------- Figure: effort, co-contraction, noise structure
def fig_effort_noise(runs, out: Path, noise_rows: list[dict] | None):
    conds = [c for c in CONDITIONS if any(k[0] == c for k in runs)]
    methods = _methods_present(runs, conds)
    n_panels = 3 if noise_rows else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(FULL, 1.8))
    fig.subplots_adjust(wspace=0.5)
    off = dict(zip(METHODS, np.linspace(-0.2, 0.2, len(METHODS))))
    x = np.arange(len(conds))
    for ax, metric, ylab in ((axes[0], "effort", "Mean muscle activation"),
                             (axes[1], "cocontraction", "Co-contraction\n(min of flexor, extensor)")):
        for m in methods:
            label, colour, ls, filled = STYLE[m]
            pts = []
            for i, c in enumerate(conds):
                v = values(runs, c, m, metric)
                if len(v):
                    lo, hi = bootstrap_ci(v)
                    pts.append((i + off[m], iqm(v), lo, hi))
            if pts:
                xs, ys, los, his = zip(*pts)
                ax.plot(xs, ys, color=colour, ls=ls, marker="o", ms=3.5, mfc=colour if filled else "white")
                ax.vlines(xs, los, his, color=colour, lw=0.9)
        ax.set_xticks(x, [COND_LABEL[c] for c in conds])
        ax.set_ylim(0, None)
        _style(ax, None, ylab)
    fig.legend(handles=_legend_handles(methods), loc="upper center", ncol=len(methods), frameon=False,
               bbox_to_anchor=(0.5, 1.12))
    if noise_rows:
        ax = axes[2]
        for j, m in enumerate(methods):
            rows = [r for r in noise_rows if r["method"] == m]
            if not rows:
                continue
            for k, stage in enumerate(("untrained", "trained")):
                v = np.array([float(r[f"{stage}_mean_abs_corr"]) for r in rows])
                xpos = j + (k - 0.5) * 0.3
                ax.bar(xpos, iqm(v), width=0.26, color=STYLE[m][1], alpha=0.35 if stage == "untrained" else 0.9,
                       edgecolor="white", linewidth=1.0)
                if m in ("ppo", "ppo_small") and stage == "trained":
                    ax.text(j, 0, "0*", ha="center", va="bottom", fontsize=6, color="#555555")
        short = {"ppo": "PPO\nlarge", "ppo_small": "PPO\nsmall", "lattice": "Lattice\nlarge",
                 "lattice_sde": "Lattice\nstate-dep."}
        ax.set_xticks(range(len(methods)), [short[m] for m in methods], fontsize=5.5)
        _style(ax, None, "Mean |correlation| of\nexploration noise between muscles")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.4)
        ax.text(0.02, 0.98, "light = untrained, dark = trained\n* exactly 0 (independent noise)",
                transform=ax.transAxes, fontsize=5, va="top")
    return _save(fig, out, "fig_effort_noise")


# ---------------------------------------------------------------- Figure: example trajectories (qualitative)
def fig_trajectories(runs, out: Path, cond="dense", episode=1):
    methods = [m for m in METHODS if (cond, m) in runs]
    if not methods:
        return []
    fig, axes = plt.subplots(2, len(methods), figsize=(FULL, 2.2), sharex=True, squeeze=False)
    for j, m in enumerate(methods):
        r = median_seed_run(runs[(cond, m)])
        tr = r.traj
        t = np.arange(tr["angle"].shape[1]) * 0.02
        target = np.degrees(tr["target"][episode])
        ax = axes[0][j]
        ax.axhspan(target - 10, target + 10, color="#d8e8fb", lw=0)
        ax.axhline(target, color="#7aa9dd", lw=0.6)
        ax.plot(t, np.degrees(tr["angle"][episode]), color=STYLE[m][1], ls=STYLE[m][2])
        ax.set_title(f"{STYLE[m][0]}\n(median seed: {r.seed})", fontsize=5.5)
        _style(ax, None, "Elbow angle (deg)" if j == 0 else None)
        ax = axes[1][j]
        act = tr["act"][episode]
        ax.plot(t, act[:, 3:6].mean(1), color="#333333", lw=0.9, label="Flexors (biceps, brachialis)")
        ax.plot(t, act[:, 0:3].mean(1), color="#9a9a9a", lw=0.9, ls=(0, (2, 1)), label="Extensors (triceps)")
        ax.set_ylim(0, 1)
        _style(ax, "Time (s)", "Activation" if j == 0 else None)
    fig.legend(*axes[1][0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.17))
    return _save(fig, out, f"fig_trajectories_{cond}")


# ---------------------------------------------------------------- Figure: exploratory follow-up
def fig_followup(runs, out: Path, noise_rows: list[dict] | None, matched_sd: float):
    """Left: AUC of the three small/matched-noise methods per condition. Right: noise s.d. before/after training.

    `runs` must hold the main runs and the follow-up runs together.
    """
    methods = ["ppo_small", "lattice_sde", "ppo_matched"]
    conds = [c for c in CONDITIONS if any((c, m) in runs for m in methods)]
    fig, axes = plt.subplots(1, 2 if noise_rows else 1, figsize=(FULL, 1.9), squeeze=False)
    axes = axes[0]
    fig.subplots_adjust(wspace=0.35)
    ax = axes[0]
    off = dict(zip(methods, (-0.15, 0.0, 0.15)))
    for m in methods:
        label, colour, ls, filled = STYLE[m]
        pts = []
        for i, c in enumerate(conds):
            v = values(runs, c, m, "auc")
            if len(v):
                lo, hi = bootstrap_ci(v)
                pts.append((i + off[m], iqm(v), lo, hi))
        if pts:
            xs, ys, los, his = zip(*pts)
            ax.plot(xs, ys, color=colour, ls=ls, marker=MARKER.get(m, "o"), ms=3.5,
                    mfc=colour if filled else "white")
            ax.vlines(xs, los, his, color=colour, lw=0.9)
    ax.set_xticks(range(len(conds)), [COND_LABEL[c] for c in conds])
    ax.set_ylim(0, 1)
    _style(ax, "Reward condition (sparser to the right)", "Area under learning curve")
    ax.legend(handles=_legend_handles(methods), loc="lower left", frameon=False)
    if noise_rows:
        ax = axes[1]
        order = ["ppo", "lattice", "ppo_small", "lattice_sde", "ppo_matched"]
        short = {"ppo": "PPO\nlarge", "lattice": "Lattice\nlarge", "ppo_small": "PPO\nsmall",
                 "lattice_sde": "Lattice\nstate-dep.", "ppo_matched": "PPO\nmatched"}
        shown = [m for m in order if any(r["method"] == m for r in noise_rows)]
        for j, m in enumerate(shown):
            rows = [r for r in noise_rows if r["method"] == m]
            for k, stage in enumerate(("untrained", "trained")):
                v = np.array([float(r[f"{stage}_noise_sd"]) for r in rows])
                ax.bar(j + (k - 0.5) * 0.3, iqm(v), width=0.26, color=STYLE[m][1],
                       alpha=0.35 if stage == "untrained" else 0.9, edgecolor="white", linewidth=1.0)
        ax.axhline(matched_sd, color=GREY, lw=0.6, ls=":")
        ax.text(len(shown) - 0.5, matched_sd * 1.12, f"{matched_sd:.3f}", ha="right", fontsize=5, color="#555555")
        ax.set_yscale("log")
        lo_, hi_ = ax.get_ylim()
        ax.set_ylim(lo_, hi_ * 4)  # room for the note above the tallest bar
        ax.set_xticks(range(len(shown)), [short[m] for m in shown], fontsize=5.5)
        _style(ax, None, "Exploration noise s.d. per muscle\n(IQM over runs, log scale)")
        ax.text(0.02, 0.98, "light = untrained, dark = trained", transform=ax.transAxes, fontsize=5, va="top")
    return _save(fig, out, "fig_followup")
