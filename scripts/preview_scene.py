"""Lesson 2: Test the MuJoCo humanoid scene, verify standing stability, and save a dual-camera preview.

Usage:
  python scripts/preview_scene.py          # Headless test + saves assets/scene_preview.png
  python scripts/preview_scene.py --view   # Opens interactive 3D MuJoCo viewer
"""

import argparse
from pathlib import Path
import sys
import time

import imageio.v2 as imageio
import mujoco
import mujoco.viewer
import numpy as np

# Allow importing from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from env.humanoid_env import HumanoidActionEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--view", action="store_true", help="Open interactive 3D MuJoCo viewer")
    args = parser.parse_args()

    env = HumanoidActionEnv(image_size=256)
    env.reset(seed=0)

    # Step for 2.0 seconds (100 steps at 50 Hz) with zero target angles (standing still)
    action = np.zeros(env.nu, dtype=np.float32)
    for _ in range(100):
        obs = env.step(action)

    metrics = obs["metrics"]
    print("=== Lesson 2: Standing Stability Test (2.0s) ===")
    print(f"Pelvis height z : {metrics['pelvis_z']:.3f} m  (expected ~0.80 - 0.86 m)")
    print(f"Pelvis pos x    : {metrics['pelvis_x']:.3f} m")
    print(f"State vector    : shape {obs['state'].shape}")

    # Render Front, Side, and Top cameras side-by-side and save preview image
    front, side, top = env.render_all()
    combined = np.concatenate([front, side, top], axis=1)
    out_path = Path("assets/scene_preview.png")
    imageio.imwrite(out_path, combined)
    print(f"Saved 3-camera preview (Front | Side | Top) to: {out_path}")

    if args.view:
        print("\nOpening interactive 3D viewer (close the window to exit)...")
        env.reset(seed=0)
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            while viewer.is_running():
                env.step(action)
                viewer.sync()
                time.sleep(0.02)

    env.close()


if __name__ == "__main__":
    main()
