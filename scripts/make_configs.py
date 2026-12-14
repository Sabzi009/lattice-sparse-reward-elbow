"""Write the 16 main-study configuration files (4 methods x 4 reward conditions) and the 4 follow-up files.

Usage: python scripts/make_configs.py
Each config lists the pre-registered seeds; a run is `python scripts/train.py --config <file> --seed <s>`.
The small starting noise for PPO (log_std_init) is matched to the state-dependent Lattice's measured
initial noise (0.036 per muscle, pilot, results/derived_pilot/policy_noise.csv): ln(0.036) = -3.32.
"""
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SMALL_NOISE_SD = 0.036
METHODS = {
    "ppo": ("PPO, authors' settings (independent Gaussian noise, log_std_init 0)", {"method": "ppo"}),
    "ppo_small": ("PPO with starting noise matched to state-dependent Lattice",
                  {"method": "ppo", "log_std_init": round(math.log(SMALL_NOISE_SD), 2)}),
    "lattice": ("Lattice, not state-dependent (authors' README command)", {"method": "lattice"}),
    "lattice_sde": ("Lattice, state-dependent, noise resampled every step (period 1)",
                    {"method": "lattice_sde", "sde_freq": 1}),
}
CONDITIONS = {"dense": ("the Lattice paper's dense reward", {"reward_mode": "dense"}),
              "hold1": ("reward 1 on every step within 10 deg of the target", {"reward_mode": "hold", "hold_steps": 1}),
              "hold10": ("reward 1 only after 10 consecutive steps within 10 deg", {"reward_mode": "hold", "hold_steps": 10}),
              "hold25": ("reward 1 only after 25 consecutive steps within 10 deg", {"reward_mode": "hold", "hold_steps": 25})}
COMMON = """total_timesteps: 600000      # the authors' Elbow Pose budget (main_pose_elbow.py)
n_envs: 16                   # as in the authors' script
seeds: [0, 1, 2, 3, 4]       # main-study seeds (pre-registered)
pilot_seeds: [100]           # pilot only; never reported as main results
eval_every: 20000
eval_episodes: 20
final_eval_episodes: 50
log_every: 20000
torch_threads: 1
"""

# Exploratory follow-up, added AFTER the main results (docs/PREREGISTRATION.md, Addendum A). Starting noise set to
# the median trained noise of the 20 state-dependent Lattice runs (0.143, results/derived/policy_noise.csv).
MATCHED_NOISE_SD = 0.143
FOLLOWUP = {
    "ppo_matched": ("EXPLORATORY FOLLOW-UP: PPO with starting noise matched to the TRAINED state-dependent Lattice",
                    {"method": "ppo", "log_std_init": round(math.log(MATCHED_NOISE_SD), 2)}),
}

n = 0
for c, (cdesc, ckw) in CONDITIONS.items():
    for m, (mdesc, mkw) in {**METHODS, **FOLLOWUP}.items():
        name = f"{c}_{m}"
        lines = [f"# {mdesc}; {cdesc}", f"name: {name}"]
        lines += [f"{k}: {v}" for k, v in {**mkw, **ckw}.items()]
        (ROOT / "configs" / f"{name}.yaml").write_text("\n".join(lines) + "\n" + COMMON)
        n += 1
print(f"wrote {n} configs to configs/ (16 main + {n - 16} follow-up)")
