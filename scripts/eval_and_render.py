"""Lesson 6: Closed-loop live evaluation of the trained Mini-VLA in MuJoCo.

Tests the trained model on 3 conditions (10 unseen seeds x 4 actions = 40 episodes each):
  1. Clean, canonical prompts
  2. Held-out unseen paraphrases (never seen during training!)
  3. Low-light camera condition (0.60x brightness)

Also renders a dual-camera demo GIF & MP4 of the VLA obeying held-out prompts,
and supports interactive live control with any custom English prompt!

Usage:
  python scripts/eval_and_render.py                                  # Run full eval + render demo
  python scripts/eval_and_render.py --prompt "take a seat" --view    # Live 3D viewer with custom prompt
"""

import argparse
import json
from pathlib import Path
import sys
import time

import imageio.v2 as imageio
import mujoco.viewer
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from env.humanoid_env import HumanoidActionEnv
from env.prompts import TEST_PROMPTS, TRAIN_PROMPTS
from models.mini_vla import CLIPTextEncoder, MiniVLA
from scripts.scripted_expert import ACTIONS, EPISODE_STEPS, check_action_success


def load_vla(checkpoint_path: str, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = MiniVLA(
        state_dim=cfg["state_dim"],
        action_dim=cfg["action_dim"],
        text_dim=cfg["text_dim"],
        d_model=cfg["d_model"],
        chunk_size=cfg["chunk_size"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt["norm_stats"], cfg["chunk_size"]


ACTION_ROLE_NOTES = {
    "sit": "Roles: BLUE (VLA Agent) sits on chair  |  RED & GREEN: Idle",
    "fight": "Roles: BLUE (VLA Agent) & RED (Reactive Partner) fight  |  GREEN: Idle",
    "fall": "Roles: BLUE (VLA Agent) falls onto ground  |  RED & GREEN: Idle",
    "pick_phone": "Roles: BLUE (VLA Agent) stands still  |  GREEN picks phone -> RED receives",
}


def add_banner(frame: np.ndarray, title: str, subtitle: str = "") -> np.ndarray:
    """Add a clean 2-line HD header bar with the prompt, robot roles, and Front/Side/Top labels."""
    h, w, _ = frame.shape
    banner_h = 80  # 480 + 80 = 560 (divisible by 16 for clean H.264 MP4)
    canvas = Image.new("RGB", (w, h + banner_h), (20, 24, 32))
    canvas.paste(Image.fromarray(frame), (0, banner_h))
    draw = ImageDraw.Draw(canvas)
    try:
        font_lg = ImageFont.truetype("arial.ttf", 22)
        font_md = ImageFont.truetype("arial.ttf", 17)
        font_sm = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font_lg = font_md = font_sm = ImageFont.load_default()
    draw.text((16, 10), title, fill=(245, 248, 252), font=font_lg)
    if subtitle:
        draw.text((16, 44), subtitle, fill=(130, 210, 255), font=font_md)

    # Label each of the 3 camera views cleanly in the top-left of each panel
    panel_w = w // 3
    for i, label in enumerate(["Front View", "Side View", "Top View"]):
        x0 = i * panel_w + 10
        y0 = banner_h + 10
        draw.rectangle([x0 - 4, y0 - 2, x0 + 96, y0 + 22], fill=(20, 24, 32))
        draw.text((x0 + 2, y0), label, fill=(255, 255, 255), font=font_sm)
    return np.array(canvas)


@torch.no_grad()
def rollout_vla(
    env: HumanoidActionEnv,
    model: MiniVLA,
    norm_stats: dict,
    text_emb: torch.Tensor,
    seed: int,
    device: torch.device,
    brightness: float = 1.0,
    noise_scale: float = 1.0,
    drop_front_cam: bool = False,
    replan_every: int = 4,
    record_frames: bool = False,
    banner_text: str = "",
    banner_subtitle: str = "",
    hi_res_env: HumanoidActionEnv | None = None,
):
    env.reset(seed=seed, noise_scale=noise_scale)
    if hi_res_env is not None:
        hi_res_env.reset(seed=seed, noise_scale=noise_scale)

    state_mean = norm_stats["state_mean"]
    state_std = norm_stats["state_std"]
    action_mean = norm_stats["action_mean"]
    action_std = norm_stats["action_std"]

    history = []
    frames = []
    action_queue = []
    infer_time = 0.0

    for step in range(EPISODE_STEPS):
        if len(action_queue) == 0:
            obs = env.get_obs(render=True)
            front = obs["image_front"].astype(np.float32) / 255.0
            side = obs["image_side"].astype(np.float32) / 255.0
            top = obs["image_top"].astype(np.float32) / 255.0
            if brightness != 1.0:
                front = np.clip(front * brightness, 0.0, 1.0)
                side = np.clip(side * brightness, 0.0, 1.0)
                top = np.clip(top * brightness, 0.0, 1.0)
            if drop_front_cam:
                front = np.zeros_like(front)

            front_t = torch.from_numpy(front).permute(2, 0, 1).unsqueeze(0).to(device)
            side_t = torch.from_numpy(side).permute(2, 0, 1).unsqueeze(0).to(device)
            top_t = torch.from_numpy(top).permute(2, 0, 1).unsqueeze(0).to(device)
            state_norm = (obs["state"] - state_mean) / state_std
            state_t = torch.from_numpy(state_norm).unsqueeze(0).to(device)

            t0 = time.perf_counter()
            pred_chunk_norm = model(front_t, side_t, top_t, state_t, text_emb)[0].cpu().numpy()
            if device.type == "cuda":
                torch.cuda.synchronize()
            infer_time += time.perf_counter() - t0

            pred_chunk = pred_chunk_norm * action_std + action_mean
            action_queue = list(pred_chunk[:replan_every])

        act = action_queue.pop(0)
        next_obs = env.step(act, render=False)
        history.append(next_obs["metrics"])

        if hi_res_env is not None:
            hi_res_env.step(act, render=False)
            if record_frames and step % 2 == 0:
                f_img, s_img, t_img = hi_res_env.render_all()
                combo = np.concatenate([f_img, s_img, t_img], axis=1)
                frames.append(add_banner(combo, banner_text, banner_subtitle))

    return history, frames, infer_time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="outputs/mini_vla.pt")
    parser.add_argument("--seeds", type=int, default=10, help="Unseen seeds per action per condition")
    parser.add_argument("--prompt", type=str, default=None, help="Run a single custom English prompt")
    parser.add_argument("--view", action="store_true", help="Open interactive 3D MuJoCo viewer")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, norm_stats, _ = load_vla(args.checkpoint, device)
    clip_encoder = CLIPTextEncoder().to(device)

    # Interactive mode: type any English prompt and watch the robot obey live!
    if args.prompt is not None:
        print(f"Live VLA prompt: \"{args.prompt}\"")
        text_emb = clip_encoder.encode([args.prompt], device=device)
        env = HumanoidActionEnv(image_size=96)
        env.reset(seed=2026)
        state_mean, state_std = norm_stats["state_mean"], norm_stats["state_std"]
        action_mean, action_std = norm_stats["action_mean"], norm_stats["action_std"]
        action_queue = []

        if args.view:
            with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
                for _ in range(EPISODE_STEPS):
                    if not viewer.is_running():
                        break
                    if not action_queue:
                        obs = env.get_obs(render=True)
                        f_t = torch.from_numpy(obs["image_front"]).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
                        s_t = torch.from_numpy(obs["image_side"]).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
                        t_t = torch.from_numpy(obs["image_top"]).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
                        st_t = torch.from_numpy((obs["state"] - state_mean) / state_std).unsqueeze(0).to(device)
                        with torch.no_grad():
                            chunk = model(f_t, s_t, t_t, st_t, text_emb)[0].cpu().numpy() * action_std + action_mean
                        action_queue = list(chunk[:4])
                    env.step(action_queue.pop(0))
                    viewer.sync()
                    time.sleep(0.02)
                time.sleep(1.0)
        env.close()
        return

    # Full 5-condition stress-test benchmark (randomized positions, no fixed layout!)
    conditions = [
        ("clean_canonical", "Clean (Randomized Pos)", {a: TRAIN_PROMPTS[a][0] for a in ACTIONS}, 1.0, 1.0, False),
        ("unseen_paraphrase", "Held-Out Unseen Paraphrase", TEST_PROMPTS, 1.0, 1.0, False),
        ("low_light", "Low-Light (0.60x Brightness)", {a: TRAIN_PROMPTS[a][0] for a in ACTIONS}, 0.60, 1.0, False),
        ("cam_dropout", "Front-Cam Blackout", TEST_PROMPTS, 1.0, 1.0, True),
        ("ood_shift", "OOD 2x Position Shift", TEST_PROMPTS, 1.0, 2.0, False),
    ]

    env = HumanoidActionEnv(image_size=96)
    hi_res_env = HumanoidActionEnv(image_size=480)

    results = {}
    demo_frames = []

    print(
        f"=== Lesson 6: Stress-Test Evaluation ({args.seeds} unseen seeds x 4 actions x "
        f"{len(conditions)} conditions = {args.seeds * 4 * len(conditions)} episodes) ==="
    )

    for cond_key, cond_label, prompt_map, brightness, noise_scale, drop_front in conditions:
        per_action = {}
        total_pass = 0
        total_eps = 0
        total_infer_time = 0.0
        total_steps = 0

        for action_name in ACTIONS:
            prompt = prompt_map[action_name]
            text_emb = clip_encoder.encode([prompt], device=device)
            passes = 0

            for i in range(args.seeds):
                seed = 2000 + i
                record = (cond_key == "unseen_paraphrase" and i == 0)
                banner = f'VLA Prompt: "{prompt}"'
                subtitle = ACTION_ROLE_NOTES[action_name]
                history, frames, inf_t = rollout_vla(
                    env,
                    model,
                    norm_stats,
                    text_emb,
                    seed=seed,
                    device=device,
                    brightness=brightness,
                    noise_scale=noise_scale,
                    drop_front_cam=drop_front,
                    record_frames=record,
                    banner_text=banner,
                    banner_subtitle=subtitle,
                    hi_res_env=hi_res_env if record else None,
                )
                ok, _ = check_action_success(action_name, history)
                passes += int(ok)
                total_infer_time += inf_t
                total_steps += EPISODE_STEPS
                if record:
                    demo_frames.extend(frames)
                    demo_frames.extend([frames[-1]] * 12)  # Pause briefly on final pose

            rate = 100.0 * passes / args.seeds
            per_action[action_name] = {"passed": passes, "total": args.seeds, "rate": rate, "prompt": prompt}
            total_pass += passes
            total_eps += args.seeds

        overall_rate = 100.0 * total_pass / total_eps
        hz = total_steps / max(total_infer_time, 1e-6)
        ms_per_step = 1000.0 / hz
        results[cond_key] = {
            "label": cond_label,
            "overall_rate": overall_rate,
            "passed": total_pass,
            "total": total_eps,
            "hz": hz,
            "ms_per_step": ms_per_step,
            "per_action": per_action,
        }
        breakdown = " | ".join(f"{a}: {per_action[a]['passed']}/{args.seeds}" for a in ACTIONS)
        print(f"  {cond_label:<30}: {overall_rate:5.1f}% ({total_pass}/{total_eps}) | {hz:6.1f} Hz | {breakdown}")

    env.close()
    hi_res_env.close()

    # Save results JSON
    res_path = Path("results/eval_results.json")
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved evaluation metrics : {res_path}")

    # Save large, crisp 3-view demo GIF (1080px wide) and full HD MP4 (1440px wide)
    gif_path = Path("assets/demo_vla_preview.gif")
    mp4_path = Path("assets/vla_humanoid_demo.mp4")
    gif_frames = [
        np.array(Image.fromarray(f).resize((1080, int(f.shape[0] * 1080 / f.shape[1])), Image.BILINEAR))
        for f in demo_frames[::2]
    ]
    imageio.mimsave(gif_path, gif_frames, fps=12, loop=0)
    imageio.mimsave(mp4_path, demo_frames, fps=25)
    print(f"Saved GitHub demo GIF    : {gif_path}")
    print(f"Saved full demo MP4      : {mp4_path}")


if __name__ == "__main__":
    main()
