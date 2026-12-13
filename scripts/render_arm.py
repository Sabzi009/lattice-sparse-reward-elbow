"""Render a trained policy on the arm: a filmstrip figure for the paper and an optional video.

Usage:
    python scripts/render_arm.py results/raw/dense_ppo_s0 --episode 1
    python scripts/render_arm.py results/raw/dense_ppo_s0 --episode 1 --video

The episode index refers to the fixed evaluation set (same targets as in evaluation.py).
The target pose is drawn as a faint "ghost" forearm. Outputs go to figures/arm/.
On a Mac this uses MuJoCo's default renderer; on a Linux server set MUJOCO_GL=egl.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from sb3_contrib import RecurrentPPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402

from elbow.env import make_elbow_env  # noqa: E402
from elbow.evaluation import EVAL_SEED_BASE  # noqa: E402

FRAME_TIMES = (0.0, 0.1, 0.2, 0.4, 1.0, 1.98)  # seconds; one control step = 0.02 s


def camera(look):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = look
    cam.distance, cam.azimuth, cam.elevation = 1.05, 0.0, -10.0
    return cam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--episode", type=int, default=1)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--size", type=int, default=360)
    args = ap.parse_args()
    run = Path(args.run_dir)

    venv = VecNormalize.load(str(run / "vecnormalize.pkl"), DummyVecEnv([lambda: make_elbow_env("dense")]))
    venv.training, venv.norm_reward = False, False
    model = RecurrentPPO.load(run / "model.zip", device="cpu")
    env = venv.venv.envs[0].unwrapped
    m, d = env.mj_model, env.mj_data

    venv.seed(EVAL_SEED_BASE + args.episode)
    obs = venv.reset()
    forearm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "r_ulna_radius_hand")
    look = d.xpos[forearm].copy() + np.array([0, 0, 0.05])
    cam = camera(look)
    renderer = mujoco.Renderer(m, args.size, args.size)
    target = float(np.squeeze(env.target_jnt_value))

    # Ghost image of the target pose, rendered once
    q_saved = d.qpos.copy()
    d.qpos[0] = target
    mujoco.mj_forward(m, d)
    renderer.update_scene(d, camera=cam)
    ghost = renderer.render().astype(float)
    d.qpos[:] = q_saved
    mujoco.mj_forward(m, d)

    frames, angles = [], []
    state, start = None, np.ones((1,), dtype=bool)
    for _ in range(100):
        renderer.update_scene(d, camera=cam)
        img = renderer.render().astype(float)
        frames.append(np.clip(np.maximum(img, 0.35 * ghost), 0, 255).astype(np.uint8))
        angles.append(float(d.qpos[0]))
        action, state = model.predict(obs, state=state, episode_start=start, deterministic=True)
        obs, _, done, _ = venv.step(action)
        start = done
        if done[0]:
            break

    out = ROOT / "figures" / "arm"
    out.mkdir(parents=True, exist_ok=True)
    name = f"{run.name}_ep{args.episode}"
    idx = [min(int(round(t / 0.02)), len(frames) - 1) for t in FRAME_TIMES]
    fig, axes = plt.subplots(1, len(idx), figsize=(7.16, 1.5))
    for ax, i in zip(axes, idx):
        ax.imshow(frames[i][40:-60, 40:])
        ax.set_axis_off()
        ax.set_title(f"t = {i * 0.02:.2f} s\n{np.degrees(angles[i]):.0f} deg", fontsize=6.5)
    fig.suptitle(f"Target {np.degrees(target):.0f} deg (faint arm)", fontsize=7, y=0.99)
    fig.subplots_adjust(top=0.68, wspace=0.05)
    fig.savefig(out / f"{name}_filmstrip.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(out / f"{name}_filmstrip.png", bbox_inches="tight", dpi=200)
    if args.video:
        import imageio.v2 as imageio
        imageio.mimsave(out / f"{name}.mp4", frames, fps=50)
    print("written:", out / f"{name}_filmstrip.pdf")


if __name__ == "__main__":
    main()
