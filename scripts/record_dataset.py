"""Lesson 4: Record verified dual-camera demonstration episodes for Mini-VLA training.

Each recorded episode contains 120 timesteps (2.4s at 50 Hz) of:
  - images_front : (N, 96, 96, 3) uint8 RGB from front_cam
  - images_side  : (N, 96, 96, 3) uint8 RGB from side_cam
  - states       : (N, 30) float32 robot proprioception (joint pos, vel, pelvis z/pitch)
  - actions      : (N, 14) float32 target joint angles from ScriptedExpert
  - episode_ids  : (N,) int32 which episode each frame belongs to
  - action_ids   : (N,) int32 class index (0=sit, 1=fight, 2=fall, 3=eat)
  - prompts      : (N,) str paraphrased language instruction for that episode

Usage:
  python scripts/record_dataset.py
  python scripts/record_dataset.py --episodes-per-action 15
"""

import argparse
from pathlib import Path
import sys
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from env.humanoid_env import HumanoidActionEnv
from env.prompts import TRAIN_PROMPTS
from scripts.scripted_expert import (
    ACTIONS,
    EPISODE_STEPS,
    ScriptedExpert,
    check_action_success,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes-per-action", type=int, default=15, help="Verified episodes per action")
    parser.add_argument("--image-size", type=int, default=96, help="Square camera resolution")
    parser.add_argument("--out", type=str, default="data/humanoid_vla_dataset.npz", help="Output dataset path")
    args = parser.parse_args()

    env = HumanoidActionEnv(image_size=args.image_size)
    rng = np.random.default_rng(42)

    all_front = []
    all_side = []
    all_top = []
    all_states = []
    all_actions = []
    all_ep_ids = []
    all_act_ids = []
    all_prompts = []

    ep_counter = 0
    seed_cursor = 100

    total_target = args.episodes_per_action * len(ACTIONS)
    print(f"=== Lesson 4: Recording {total_target} Verified Episodes ({args.image_size}x{args.image_size} dual-cam) ===")

    pbar = tqdm(total=total_target, desc="Recording episodes")
    for act_idx, action_name in enumerate(ACTIONS):
        collected = 0
        prompt_pool = TRAIN_PROMPTS[action_name]

        while collected < args.episodes_per_action:
            seed_cursor += 1
            env.reset(seed=seed_cursor, noise_scale=0.8)
            expert = ScriptedExpert(action_name, EPISODE_STEPS)

            # Pick a paraphrased training prompt for this episode
            prompt = prompt_pool[collected % len(prompt_pool)]

            ep_front, ep_side, ep_top, ep_states, ep_actions, history = [], [], [], [], [], []

            for step in range(EPISODE_STEPS):
                obs = env.get_obs(render=True)
                target_act = expert.get_action(step)
                # Tiny motor noise during demos teaches the VLA to recover from small errors
                noisy_act = target_act + rng.normal(0.0, 0.012, size=target_act.shape).astype(np.float32)

                ep_front.append(obs["image_front"])
                ep_side.append(obs["image_side"])
                ep_top.append(obs["image_top"])
                ep_states.append(obs["state"])
                ep_actions.append(target_act)  # Supervise with clean expert target

                next_obs = env.step(noisy_act, render=False)
                history.append(next_obs["metrics"])

            ok, _ = check_action_success(action_name, history)
            if not ok:
                continue  # Discard failed episodes, just like reference repo!

            all_front.append(np.stack(ep_front, axis=0))
            all_side.append(np.stack(ep_side, axis=0))
            all_top.append(np.stack(ep_top, axis=0))
            all_states.append(np.stack(ep_states, axis=0))
            all_actions.append(np.stack(ep_actions, axis=0))
            all_ep_ids.append(np.full(EPISODE_STEPS, ep_counter, dtype=np.int32))
            all_act_ids.append(np.full(EPISODE_STEPS, act_idx, dtype=np.int32))
            all_prompts.extend([prompt] * EPISODE_STEPS)

            ep_counter += 1
            collected += 1
            pbar.update(1)

    pbar.close()
    env.close()

    images_front = np.concatenate(all_front, axis=0)
    images_side = np.concatenate(all_side, axis=0)
    images_top = np.concatenate(all_top, axis=0)
    states = np.concatenate(all_states, axis=0)
    actions = np.concatenate(all_actions, axis=0)
    episode_ids = np.concatenate(all_ep_ids, axis=0)
    action_ids = np.concatenate(all_act_ids, axis=0)
    prompts = np.array(all_prompts)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        images_front=images_front,
        images_side=images_side,
        images_top=images_top,
        states=states,
        actions=actions,
        episode_ids=episode_ids,
        action_ids=action_ids,
        prompts=prompts,
    )

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print("\n=== Dataset Saved Successfully ===")
    print(f"File          : {out_path} ({size_mb:.1f} MB)")
    print(f"Total frames  : {len(states)} ({ep_counter} verified episodes x {EPISODE_STEPS} steps)")
    print(f"images_front  : {images_front.shape} {images_front.dtype}")
    print(f"images_side   : {images_side.shape} {images_side.dtype}")
    print(f"images_top    : {images_top.shape} {images_top.dtype}")
    print(f"states        : {states.shape} {states.dtype}")
    print(f"actions       : {actions.shape} {actions.dtype}")
    print(f"Unique prompts: {len(set(all_prompts))} training paraphrases across {len(ACTIONS)} actions")


if __name__ == "__main__":
    main()
