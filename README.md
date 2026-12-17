# Multi-View Mini-VLA: Language-Conditioned Humanoid Control in MuJoCo

A multi-view **Vision-Language-Action (VLA)** policy trained from scratch in PyTorch and MuJoCo (`4.2.0`) for language-conditioned control of a 14-DOF humanoid in an interactive 3-humanoid scene. The policy fuses synchronized `Front`, `Side`, and `Top` RGB observations, 30D proprioception, and frozen CLIP text embeddings (`openai/clip-vit-base-patch32`) through an action-chunking Transformer (`3.07M` trainable parameters) operating at `50 Hz`.

![Multi-View Mini-VLA Humanoid Rollout](assets/demo_vla_preview.gif)

*Closed-loop evaluation rollout on held-out prompts (`Front View | Side View | Top View`). Full `1440×560` MP4: [`assets/vla_humanoid_demo.mp4`](assets/vla_humanoid_demo.mp4).*

---

## Agent & Scene Specification

![3-Camera Scene Overview](assets/scene_preview.png)

- **Simulation:** MuJoCo `0.005 s` physics step (`200 Hz`), `frame_skip=4` (`50 Hz` control), `160` steps (`3.2 s`) per episode, `implicitfast` integrator.
- **Blue Humanoid (VLA Policy, 14-DOF):** Free-floating `<freejoint/>` pelvis + 14 position-actuated joints (`torso_pitch`, `torso_yaw`, `r/l_shoulder_pitch`, `r/l_shoulder_roll`, `r/l_elbow`, `r/l_hip_pitch`, `r/l_knee`, `r/l_ankle`). Controlled end-to-end by the Mini-VLA.
- **Red Humanoid (Reactive Partner, 6-DOF):** Upper-body articulated partner (`red_torso_pitch/yaw`, `red_r/l_shoulder_pitch`, `red_r/l_elbow`). Executes two-handed boxing counter-combos during `fight` and turns to receive the smartphone from Green during `pick_phone`.
- **Green Humanoid (Reactive Helper, 12-DOF):** Articulated helper (`green_crouch_z` slide + leg/knee crouch hinges + torso + arms). Detects the ground smartphone, crouches to pick it up, stands upright, and hands it mid-air to Red when Blue holds a static upright pose during `pick_phone`.
- **Domain Randomization:** On every reset, Blue's initial `(x, y)` pose and joint angles, the chair `(x, y)`, Red's `(x, y)`, and the ground smartphone `(x, y)` are uniformly randomized.

---

## Architecture & Training

- **Vision Encoder:** Shared 4-layer Conv2d-BN-GELU encoder (`3 -> 32 -> 64 -> 128 -> 256`, `AdaptiveAvgPool2d(1)`) processing `96×96×3` RGB inputs from `front_cam`, `side_cam`, and `top_cam` with learned per-camera embeddings.
- **Language Encoder:** Frozen `CLIPTextModel` (`openai/clip-vit-base-patch32`, L2-normalized 512D pooled output) projected to `d_model=256`.
- **Proprioception Encoder:** 2-layer MLP projecting 30D state (`14` joint positions, `14` joint velocities, pelvis `z`, pelvis pitch) to `d_model=256`.
- **Policy Head:** 3-layer pre-norm Transformer encoder (`d_model=256`, `4` heads, `ffn=1024`, `dropout=0.1`) fusing `[V_front, V_side, V_top, Lang, State]` with `K=8` learned action query tokens to output an `8 × 14` (`0.16 s`) action chunk. Executed in receding-horizon closed loop (`replan_every=4`).
- **Dataset & Split:** `80` verified episodes (`20` per skill, `12,800` synchronized 3-view frames) across `24` paraphrased training instructions. Stratified **episode-level 80/20 split** (`64` train episodes / `16` held-out validation episodes); normalization stats computed strictly on training frames.
- **Optimization:** `55` epochs, `batch_size=64`, `AdamW` (`lr=3e-4`, `wd=1e-4`), `CosineAnnealingLR` (`eta_min=1e-5`), `SmoothL1Loss(beta=0.1)`, `bfloat16` AMP, grad clip `1.0`. GPU augmentations: `50%` brightness jitter (`0.60x–1.25x`) + Gaussian noise (`σ=0.015`), `15%` random single-camera cutout.
- **Convergence (RTX 5070 Ti):** `227.5 s` total; Train Loss `0.11597 -> 0.00084`, Best Validation Loss `0.00484` (checkpoint selected by lowest validation loss).

---

## Tasks & Verification Criteria

| Skill | Active Roles | Held-Out Test Prompt | Quantitative Pass Condition |
| :--- | :--- | :--- | :--- |
| `sit` | **Blue (VLA)** sits upright on chair; Red & Green idle | `"blue humanoid sit on the chair"` | `0.48 <= pelvis_z <= 0.72 m` and `pelvis_x <= -0.08 m` |
| `fight` | **Blue (VLA)** & **Red** two-handed boxing; Green idle | `"blue humanoid fight with the red humanoid"` | `min_pelvis_z >= 0.68 m`, `max_hand_x >= 0.42 m`, `fight_active` |
| `fall` | **Blue (VLA)** collapses onto floor; Red & Green idle | `"blue humanoid fall onto the ground"` | `min_head_z <= 0.75 m` |
| `pick_phone` | **Blue (VLA)** holds static upright pose; **Green** picks ground phone → **Red** receives | `"green humanoid pick up the phone on the ground and give it to red humanoid"` | `min_pelvis_z >= 0.70 m`, `phone_holder: ground -> green -> red` |

---

## Evaluation Results

Closed-loop evaluation across **300 unseen episodes** (`15` unseen seeds `2000..2014` × `4` skills × `5` conditions) with per-episode position randomization:

| Condition | Overall | `sit` | `fight` | `fall` | `pick_phone` | Throughput (RTX 5070 Ti) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Clean (randomized positions) | **100.0%** (`60/60`) | `15/15` | `15/15` | `15/15` | `15/15` | `1,835 Hz` (`0.54 ms/step`) |
| Held-out unseen paraphrase | **100.0%** (`60/60`) | `15/15` | `15/15` | `15/15` | `15/15` | `1,815 Hz` (`0.55 ms/step`) |
| Low-light (`0.60x` brightness) | **100.0%** (`60/60`) | `15/15` | `15/15` | `15/15` | `15/15` | `1,889 Hz` (`0.53 ms/step`) |
| Front-camera blackout (Side + Top only) | **100.0%** (`60/60`) | `15/15` | `15/15` | `15/15` | `15/15` | `1,891 Hz` (`0.53 ms/step`) |
| OOD `2×` position shift | **91.7%** (`55/60`) | `13/15` | `14/15` | `14/15` | `14/15` | `1,888 Hz` (`0.53 ms/step`) |

![Train vs Validation Loss and 5-Condition Stress Test](assets/fig1_vla_results.png)

---

## Setup & Reproduction

```bash
git clone https://github.com/WaiHninEaindrarMg/VLA-Humanoids-Actions.git
cd VLA-Humanoids-Actions

conda create -n vla_humanoid python=3.11 -y
conda activate vla_humanoid

# PyTorch CUDA 12.8 (RTX 50-series) — use cu124 for RTX 30/40-series
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python scripts/check_setup.py
```

```bash
# 1. Verify environment & scripted expert
python scripts/preview_scene.py --view
python scripts/scripted_expert.py

# 2. Record 80 verified randomized 3-view episodes (12,800 frames)
python scripts/record_dataset.py --episodes-per-action 20

# 3. Train Mini-VLA (episode-level 80/20 Train/Val split)
python scripts/train_vla.py --epochs 55 --batch-size 64

# 4. Run 300-episode 5-condition evaluation, render HD demo & plots
python scripts/eval_and_render.py --seeds 15
python scripts/generate_visuals.py

# 5. Interactive 3D inference with custom prompt
python scripts/eval_and_render.py --prompt "blue humanoid sit on the chair" --view
```

---

## Repository Layout

```text
VLA-Humanoids-Actions/
├── env/
│   ├── humanoid_actions.xml    # 3-humanoid MuJoCo MJCF scene + 3 cameras
│   ├── humanoid_env.py         # 50 Hz env wrapper, randomization & reactive partners
│   └── prompts.py              # 24 training paraphrases + 4 held-out prompts
├── models/
│   └── mini_vla.py             # Multi-view CNN + frozen CLIP + Action-Chunking Transformer
├── scripts/
│   ├── check_setup.py          # CUDA & MuJoCo renderer verification
│   ├── preview_scene.py        # Stability check & 3-camera preview
│   ├── scripted_expert.py      # Keyframe trajectory generator & physical verifier
│   ├── record_dataset.py       # Verified dataset recorder (.npz)
│   ├── train_vla.py            # AMP training loop with episode-level validation
│   ├── eval_and_render.py      # 5-condition benchmark, HD MP4/GIF & live viewer
│   └── generate_visuals.py     # Loss & benchmark figure generator
├── assets/                     # Demo GIF, HD MP4, scene preview & result figures
├── results/                    # train_history.json & eval_results.json
├── requirements.txt
└── LICENSE
```

## Environment
Windows 11 · NVIDIA GeForce RTX 5070 Ti (16 GB) · Python 3.11 · PyTorch `2.11.0+cu128` · MuJoCo `4.2.0` · Transformers `5.27.1`

## License
[MIT](LICENSE) — WaiHninEaindrarMg
