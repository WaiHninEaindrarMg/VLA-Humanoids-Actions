"""Lesson 3: Scripted Expert Controller for 4 Humanoid Actions (sit, fight, fall, eat).

Just like `scripted_expert.py` in the reference repo, this "teacher" script knows
how to perform each action cleanly in MuJoCo physics. Later in Lesson 4, we will
record its trajectories to train our Mini-VLA neural network!

Usage:
  python scripts/scripted_expert.py           # Test all 4 actions + save preview GIF
  python scripts/scripted_expert.py --view    # Watch all 4 actions in 3D MuJoCo viewer
"""

import argparse
from pathlib import Path
import sys
import time

import imageio.v2 as imageio
import mujoco
import mujoco.viewer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from env.humanoid_env import HumanoidActionEnv, JOINT_NAMES

ACTIONS = ["sit", "fight", "fall", "pick_phone"]
EPISODE_STEPS = 160  # 3.2 seconds at 50 Hz (enough for walk->fall & crouch->pickup->handover)


def pose_dict_to_array(pose: dict[str, float]) -> np.ndarray:
    """Convert a readable {joint_name: angle_rad} dict into a 14D action vector."""
    arr = np.zeros(len(JOINT_NAMES), dtype=np.float32)
    for name, val in pose.items():
        idx = JOINT_NAMES.index(name)
        arr[idx] = val
    return arr


def smooth_interp(t: float, keyframes: list[tuple[float, np.ndarray]]) -> np.ndarray:
    """Smoothly interpolate between (time_fraction, pose_array) keyframes using cosine easing."""
    if t <= keyframes[0][0]:
        return keyframes[0][1].copy()
    if t >= keyframes[-1][0]:
        return keyframes[-1][1].copy()

    for i in range(len(keyframes) - 1):
        t0, p0 = keyframes[i]
        t1, p1 = keyframes[i + 1]
        if t0 <= t <= t1:
            alpha = (t - t0) / max(t1 - t0, 1e-6)
            # Cosine easing makes robot motion smooth instead of jerky
            smooth_alpha = 0.5 * (1.0 - np.cos(np.pi * alpha))
            return (1.0 - smooth_alpha) * p0 + smooth_alpha * p1
    return keyframes[-1][1].copy()


# Pre-built keyframe trajectories for each of the 4 actions
STAND = pose_dict_to_array({})

SIT_KEYFRAMES = [
    (0.00, STAND),
    # Bend knees & shift hips cleanly back onto the chair while keeping torso upright
    (0.32, pose_dict_to_array({
        "torso_pitch": 0.12,
        "r_hip_pitch": -1.15, "r_knee": 1.25, "r_ankle": -0.15,
        "l_hip_pitch": -1.15, "l_knee": 1.25, "l_ankle": -0.15,
        "r_shoulder_pitch": -0.40, "r_elbow": -0.60,
        "l_shoulder_pitch": -0.40, "l_elbow": -0.60,
    })),
    # Seated comfortably on chair with straight upright back & head resting against backrest!
    (0.65, pose_dict_to_array({
        "torso_pitch": -0.28,
        "r_hip_pitch": -1.48, "r_knee": 1.48, "r_ankle": 0.0,
        "l_hip_pitch": -1.48, "l_knee": 1.48, "l_ankle": 0.0,
        "r_shoulder_pitch": -0.45, "r_elbow": -0.95,
        "l_shoulder_pitch": -0.45, "l_elbow": -0.95,
    })),
    (1.00, pose_dict_to_array({
        "torso_pitch": -0.28,
        "r_hip_pitch": -1.48, "r_knee": 1.48, "r_ankle": 0.0,
        "l_hip_pitch": -1.48, "l_knee": 1.48, "l_ankle": 0.0,
        "r_shoulder_pitch": -0.45, "r_elbow": -0.95,
        "l_shoulder_pitch": -0.45, "l_elbow": -0.95,
    })),
]

FIGHT_GUARD = pose_dict_to_array({
    "torso_pitch": 0.08,
    "r_shoulder_pitch": -1.05, "r_shoulder_roll": 0.15, "r_elbow": -1.65,
    "l_shoulder_pitch": -1.15, "l_shoulder_roll": -0.15, "l_elbow": -1.55,
    "r_hip_pitch": -0.12, "r_knee": 0.24, "r_ankle": -0.12,
    "l_hip_pitch": -0.12, "l_knee": 0.24, "l_ankle": -0.12,
})

FIGHT_RIGHT_PUNCH = pose_dict_to_array({
    "torso_pitch": 0.12, "torso_yaw": 0.42,
    "r_shoulder_pitch": -1.55, "r_shoulder_roll": 0.15, "r_elbow": -0.10,
    "l_shoulder_pitch": -0.95, "l_shoulder_roll": -0.15, "l_elbow": -1.75,
    "r_hip_pitch": -0.12, "r_knee": 0.24, "r_ankle": -0.12,
    "l_hip_pitch": -0.12, "l_knee": 0.24, "l_ankle": -0.12,
})

FIGHT_LEFT_PUNCH = pose_dict_to_array({
    "torso_pitch": 0.12, "torso_yaw": -0.42,
    "r_shoulder_pitch": -0.95, "r_shoulder_roll": 0.15, "r_elbow": -1.75,
    "l_shoulder_pitch": -1.55, "l_shoulder_roll": -0.15, "l_elbow": -0.10,
    "r_hip_pitch": -0.12, "r_knee": 0.24, "r_ankle": -0.12,
    "l_hip_pitch": -0.12, "l_knee": 0.24, "l_ankle": -0.12,
})

FIGHT_KEYFRAMES = [
    (0.00, STAND),
    (0.14, FIGHT_GUARD),
    (0.30, FIGHT_RIGHT_PUNCH),
    (0.45, FIGHT_GUARD),
    (0.62, FIGHT_LEFT_PUNCH),
    (0.76, FIGHT_GUARD),
    (0.90, FIGHT_RIGHT_PUNCH),
    (1.00, FIGHT_GUARD),
]

# Direct Fall onto the ground (no walking beforehand)
FALL_KEYFRAMES = [
    (0.00, STAND),
    (0.10, pose_dict_to_array({
        "torso_pitch": 0.0, "torso_yaw": -0.45,
        "r_shoulder_pitch": -0.10, "r_shoulder_roll": -1.50, "r_elbow": 0.0,
        "l_shoulder_pitch": -0.10, "l_shoulder_roll": -0.40, "l_elbow": 0.0,
        "r_hip_pitch": -1.65, "r_knee": 2.05, "r_ankle": -0.60,
        "l_hip_pitch": 0.15, "l_knee": 0.25, "l_ankle": 0.85,
    })),
    (0.70, pose_dict_to_array({
        "torso_pitch": 0.15, "torso_yaw": -0.50,
        "r_shoulder_pitch": -0.20, "r_shoulder_roll": -1.50, "r_elbow": -0.20,
        "l_shoulder_pitch": -0.20, "l_shoulder_roll": -0.40, "l_elbow": -0.20,
        "r_hip_pitch": -1.65, "r_knee": 2.05, "r_ankle": -0.60,
        "l_hip_pitch": 0.10, "l_knee": 0.50, "l_ankle": 0.85,
    })),
    (1.00, pose_dict_to_array({
        "torso_pitch": 0.20, "torso_yaw": -0.50,
        "r_shoulder_pitch": -0.20, "r_shoulder_roll": -1.20, "r_elbow": -0.30,
        "l_shoulder_pitch": -0.20, "l_shoulder_roll": -0.40, "l_elbow": -0.30,
        "r_hip_pitch": -1.30, "r_knee": 1.60, "r_ankle": -0.40,
        "l_hip_pitch": 0.0, "l_knee": 0.50, "l_ankle": 0.60,
    })),
]

# Picking phone: Blue stands completely still & upright (no bending!) while
# Green sees the phone on the ground, crouches to pick it up, and hands it to Red!
PICK_PHONE_KEYFRAMES = [
    (0.00, STAND),
    (1.00, STAND),
]

ACTION_KEYFRAMES = {
    "sit": SIT_KEYFRAMES,
    "fight": FIGHT_KEYFRAMES,
    "fall": FALL_KEYFRAMES,
    "pick_phone": PICK_PHONE_KEYFRAMES,
}


class ScriptedExpert:
    """Generates smooth target joint angles for a requested humanoid action."""

    def __init__(self, action_name: str, total_steps: int = EPISODE_STEPS):
        assert action_name in ACTION_KEYFRAMES, f"Unknown action: {action_name}"
        self.action_name = action_name
        self.total_steps = total_steps
        self.keyframes = ACTION_KEYFRAMES[action_name]

    def get_action(self, step_idx: int) -> np.ndarray:
        t = np.clip(step_idx / max(self.total_steps - 1, 1), 0.0, 1.0)
        return smooth_interp(t, self.keyframes)


def check_action_success(action_name: str, history: list[dict]) -> tuple[bool, str]:
    """Verify whether an episode actually succeeded in MuJoCo physics."""
    pelvis_zs = [m["pelvis_z"] for m in history]
    pelvis_xs = [m["pelvis_x"] for m in history]
    max_hand_x = max(max(m["r_hand_x"], m["l_hand_x"]) for m in history)

    final_z = pelvis_zs[-1]
    min_z = min(pelvis_zs)
    final_x = pelvis_xs[-1]

    if action_name == "sit":
        ok = (0.48 <= final_z <= 0.72) and (final_x <= -0.08)
        detail = f"final_z={final_z:.2f}m, final_x={final_x:.2f}m"
    elif action_name == "fight":
        any_fight = any(m["fight_active"] for m in history)
        ok = (min_z >= 0.68) and (max_hand_x >= 0.42) and any_fight
        detail = f"min_z={min_z:.2f}m, max_punch_x={max_hand_x:.2f}m, red_fought_back={any_fight}"
    elif action_name == "fall":
        min_head_z = min(m["mouth_z"] for m in history)
        ok = min_head_z <= 0.75
        detail = f"min_head_z={min_head_z:.2f}m, min_pelvis_z={min_z:.2f}m"
    elif action_name == "pick_phone":
        green_picked = any(m["phone_holder"] == "green" for m in history)
        red_received = any(m["phone_holder"] == "red" for m in history)
        ok = (min_z >= 0.70) and green_picked and red_received
        detail = f"min_z={min_z:.2f}m, green_picked={green_picked}, red_received={red_received}"
    else:
        raise ValueError(action_name)

    return ok, detail


def run_episode(env: HumanoidActionEnv, action_name: str, seed: int = 0, record_frames: bool = False):
    env.reset(seed=seed, noise_scale=0.5)
    expert = ScriptedExpert(action_name, EPISODE_STEPS)
    history = []
    frames = []

    for step in range(EPISODE_STEPS):
        act = expert.get_action(step)
        obs = env.step(act, render=(record_frames and step % 3 == 0))
        history.append(obs["metrics"])
        if record_frames and step % 3 == 0:
            frames.append(np.concatenate([obs["image_front"], obs["image_side"], obs["image_top"]], axis=1))

    ok, detail = check_action_success(action_name, history)
    return ok, detail, frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--view", action="store_true", help="Watch all 4 actions live in 3D viewer")
    args = parser.parse_args()

    env = HumanoidActionEnv(image_size=224)

    if args.view:
        print("Opening interactive 3D viewer to play sit -> fight -> fall -> eat...")
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            for action_name in ACTIONS:
                print(f"Playing action: {action_name}")
                env.reset(seed=0)
                expert = ScriptedExpert(action_name, EPISODE_STEPS)
                for step in range(EPISODE_STEPS):
                    if not viewer.is_running():
                        return
                    env.step(expert.get_action(step))
                    viewer.sync()
                    time.sleep(0.02)
                time.sleep(0.6)
        env.close()
        return

    print("=== Lesson 3: Scripted Expert Verification (5 seeds per action) ===")
    all_gif_frames = []
    peak_snapshots = []
    for action_name in ACTIONS:
        passes = 0
        last_detail = ""
        for seed in range(5):
            ok, detail, frames = run_episode(env, action_name, seed=seed, record_frames=(seed == 0))
            passes += int(ok)
            last_detail = detail
            if seed == 0:
                all_gif_frames.extend(frames)
                all_gif_frames.extend([frames[-1]] * 6)
                # Grab peak action frame (middle for fight/eat, end for sit/fall)
                snap_idx = len(frames) // 2 if action_name in ("fight", "pick_phone") else -1
                peak_snapshots.append(frames[snap_idx])
        print(f"  {action_name:<6}: {passes}/5 passed  ({last_detail})")

    out_gif = Path("assets/expert_actions_preview.gif")
    imageio.mimsave(out_gif, all_gif_frames, fps=16, loop=0)
    print(f"\nSaved 4-action preview GIF to: {out_gif}")

    # Save a 4-row snapshot grid (sit, fight, fall, eat) for quick inspection
    out_png = Path("assets/expert_actions_grid.png")
    imageio.imwrite(out_png, np.concatenate(peak_snapshots, axis=0))
    print(f"Saved 4-action snapshot grid to: {out_png}")
    env.close()


if __name__ == "__main__":
    main()
