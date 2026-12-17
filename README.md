# Multi-View Mini-VLA: Language-Conditioned Humanoid Actions in MuJoCo

A clean, end-to-end **Vision-Language-Action (VLA)** robotics project built from scratch in **PyTorch** and **MuJoCo**.  
A 14-DOF humanoid robot operating in an interactive 3-humanoid 3D physics world learns to execute **4 natural-language actions**—**sitting on a chair**, **two-handed fighting**, **falling onto the ground**, and **smartphone ground pickup & handover**—using **3 camera views (`Front`, `Side`, `Top`)**, robot proprioception, and pretrained **CLIP** text embeddings.

![Multi-View Mini-VLA Humanoid Actions Demo](assets/demo_vla_preview.gif)

*Live closed-loop evaluation rollout driven by **explicit robot-named held-out prompts** (`Front View | Side View | Top View`). Full HD `1440×560` MP4 video: [`assets/vla_humanoid_demo.mp4`](assets/vla_humanoid_demo.mp4).*

> [!NOTE]
> **Who Is Controlled by the VLA? (3-Humanoid Role Breakdown)**
> - **Blue Humanoid (Center):** The **14-DOF VLA-controlled agent**. It receives the 3 camera views + English prompt and directly outputs motor actions (`sit`, `fight`, `fall`, or `stand still` during `pick_phone`).
> - **Red Humanoid (Front):** **Reactive sparring partner & phone receiver** (6-DOF). Automatically fights back with both hands when Blue initiates `fight`, and turns to receive the smartphone from Green during `pick_phone`.
> - **Green Humanoid (Back-Side):** **Reactive helper** (12-DOF). Automatically sees the smartphone on the ground, crouches to pick it up, stands back up, and hands it mid-air to Red when Blue stands still on the `pick_phone` prompt.
> - Every demo frame explicitly displays both the **VLA Prompt** and the **exact role of Blue, Red, and Green** in the top banner.

---

## 1. What Is This System & What Is It Intended For?

### What Is a Vision-Language-Action (VLA) System?
A **Vision-Language-Action (VLA)** model is a single neural policy that maps:
- **Vision (V):** Live RGB camera frames of the environment,
- **Language (L):** A free-form natural-language instruction (e.g., `"sit on the chair"` or `"spar with the red opponent"` or `"fall onto the ground"` or `"pick up the phone on the ground and give it to red"`), and
- **Proprioception (State):** The robot's current joint angles, joint velocities, height, and tilt

directly into **continuous motor commands (Actions)** in a closed-loop physics simulator.

### Purpose & Intended Use
Most modern VLA research frameworks (such as OpenVLA, Octo, or SmolVLA) rely on multi-billion-parameter backbones and complex data pipelines that can feel like a black box for newcomers. **This project is intended as:**
1. **A transparent, beginner-friendly educational reference** showing every single component of a working VLA robotics pipeline in readable PyTorch & MuJoCo code—from XML robot modeling to closed-loop GPU evaluation.
2. **A fast, reproducible multi-view VLA sandbox** that records verified demonstrations, trains on a single consumer GPU in **~4 minutes**, and evaluates in real time at **>1,900 Hz**.
3. **A multi-agent interactive humanoid benchmark** demonstrating multi-view visual fusion (`Front + Side + Top`), open-vocabulary language generalization via frozen **CLIP**, **Action Chunking** (predicting `K = 8` future timesteps at once), and **low-light visual robustness**.

---

## 2. System Architecture & Step-by-Step Pipeline Flow

```mermaid
flowchart LR
    A["1. MuJoCo 3-Humanoid World\n(env/humanoid_actions.xml)"] --> B["2. Scripted Teacher\n(scripts/scripted_expert.py)"]
    B --> C["3. Verified Dataset Recorder\n(80 eps / 12,800 3-view frames)"]
    C --> D["4. Multi-View Mini-VLA Training\n(CNN + Frozen CLIP + Transformer)"]
    D --> E["5. Closed-Loop Live Evaluation\n(120 unseen episodes + HD MP4/GIF)"]
    E --> F["6. Result Plots & Benchmarks\n(scripts/generate_visuals.py)"]
```

### How Data Flows During Live Control (50 Hz)
```text
Front Cam (96x96) ──► Shared Vision CNN ──► [V_front] ┐
Side Cam  (96x96) ──► Shared Vision CNN ──► [V_side]  │
Top Cam   (96x96) ──► Shared Vision CNN ──► [V_top]   ├──► 3-Layer Transformer ──► Next 8 Steps
English Prompt    ──► Frozen CLIP Text  ──► [Lang]    │    (+ 8 Action Queries)    of 14D Joint
Robot State (30D) ──► State MLP         ──► [State]   ┘                            Targets (0.16s)
```

### Step-by-Step Pipeline Breakdown
1. **3D Physics Scene (`env/humanoid_actions.xml` & `env/humanoid_env.py`):**
   - Simulates 3 articulated humanoids, a wooden chair, and a movable smartphone on the floor at `200 Hz` physics (`50 Hz` control with `frame_skip=4`).
   - Renders synchronized `Front`, `Side`, and `Top` camera views on demand.
2. **Scripted Teacher & Physics Verification (`scripts/scripted_expert.py`):**
   - Uses smooth cosine-interpolated keyframe trajectories to demonstrate all 4 actions on randomized starting poses, keeping only physically verified episodes.
3. **Dataset Recording (`scripts/record_dataset.py`):**
   - Records **80 verified episodes** (`20` per action × `160` steps = `12,800` synchronized 3-view frames) paired with **24 paraphrased training prompts** (`env/prompts.py`), injecting small motor noise during recording so the learned policy recovers cleanly from drift.
4. **Mini-VLA Architecture & GPU Training (`models/mini_vla.py` & `scripts/train_vla.py`):**
   - **Vision Encoder:** Shared 4-layer CNN with learned per-camera embeddings (`Front`, `Side`, `Top`).
   - **Language Encoder:** Frozen pretrained CLIP (`openai/clip-vit-base-patch32`) so unseen English paraphrases map near semantically similar training prompts.
   - **Action-Chunking Transformer (`3.07M` trainable params):** Predicts `K = 8` future 14-DOF joint targets (`0.16 s` horizon) using Smooth L1 loss, CosineAnnealingLR, bfloat16 mixed precision, and GPU brightness/noise augmentations.
5. **Closed-Loop Evaluation & HD Demo Rendering (`scripts/eval_and_render.py`):**
   - Runs receding-horizon control (re-planning every `4` steps) across **120 unseen episodes** under 3 conditions: Clean Canonical Prompts, Held-Out Unseen Paraphrases, and `0.60x` Low-Light.
6. **Automated Visualization (`scripts/generate_visuals.py`):**
   - Generates the publication-style training convergence & evaluation bar chart (`assets/fig1_vla_results.png`).

---

## 3. The 3-Humanoid MuJoCo Scene

![3-Camera Scene Preview](assets/scene_preview.png)

| Entity | Role & Joints | Behavior |
| :--- | :--- | :--- |
| **Blue Humanoid (Center)** | **14-DOF VLA Agent** (`torso_pitch/yaw`, shoulders, elbows, hips, knees, ankles) | Controlled directly by the trained Mini-VLA from camera views + text prompts. |
| **Red Humanoid (Front)** | **6-DOF Reactive Partner** (waist + both arms) | Actively fights back using **both hands** (jabs, crosses, double-hand counters) during `fight`, and turns to receive the smartphone from Green during `pick_phone`. |
| **Green Humanoid (Back-Side)** | **12-DOF Articulated Helper** (crouch slide, knees/hips, waist, arms) | Sees the smartphone lying **on the ground**, crouches down to pick it up, stands back up, and hands it mid-air directly to Red during `pick_phone`. |
| **Scene Props & Cameras** | Chair + Movable Smartphone on Ground + 3 Cameras | `front_cam` (3/4 view), `side_cam` (profile), and `top_cam` (overhead). |

---

## 4. Actions, Prompts & Physical Verification Criteria

| Action | Description | Held-Out Unseen Test Prompt | Physical Success Check |
| :--- | :--- | :--- | :--- |
| **`sit`** | Blue bends knees & lowers upright onto the wooden chair backrest (Green & Red remain still). | `"blue humanoid sit on the chair"` | `0.48 <= pelvis_z <= 0.72 m` and `pelvis_x <= -0.08 m` |
| **`fight`** | Blue & Red engage in a face-to-face two-handed boxing exchange. | `"blue humanoid fight with the red humanoid"` | `min_pelvis_z >= 0.68 m`, `max_punch_x >= 0.42 m`, and Red fights back |
| **`fall`** | Blue loses balance and collapses flat onto the floor. | `"blue humanoid fall onto the ground"` | `min_head_z <= 0.75 m` |
| **`pick_phone`** | Blue stands still & upright while Green sees the phone on the ground, crouches to pick it up, stands up, and hands it to Red. | `"green humanoid pick up the phone on the ground and give it to red humanoid"` | `min_pelvis_z >= 0.70 m`, Green picks phone off ground, and Red receives it |

---

## 5. Evaluation Results

Trained for **55 epochs** in **227.5 seconds** on an **NVIDIA GeForce RTX 5070 Ti (16 GB)** using an **episode-level 80/20 Train/Validation split** (`64` train episodes / `16` completely unseen validation episodes) with brightness, noise, and single-camera cutout augmentations:
- **Final Train Loss:** `0.00084` | **Best Validation Loss (unseen episodes):** `0.00484` (smooth convergence with no overfitting divergence)

Evaluated in closed-loop MuJoCo across **300 unseen episodes** (`15` unseen seeds `2000..2014` × `4` actions × `5` stress-test conditions) with **randomized Blue, Chair, Red, and Ground-Phone positions every episode**:

| Evaluation Condition | Overall Success | `sit` | `fight` | `fall` | `pick_phone` | Amortized Speed (RTX 5070 Ti) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Clean (randomized positions) | **100.0%** (`60/60`) | `15/15` | `15/15` | `15/15` | `15/15` | `1,822 Hz` (`0.55 ms/step`) |
| Held-out unseen paraphrase | **100.0%** (`60/60`) | `15/15` | `15/15` | `15/15` | `15/15` | `1,842 Hz` (`0.54 ms/step`) |
| Low-light (`0.60x` brightness) | **100.0%** (`60/60`) | `15/15` | `15/15` | `15/15` | `15/15` | `1,893 Hz` (`0.53 ms/step`) |
| Front-camera blackout (Side + Top only) | **100.0%** (`60/60`) | `15/15` | `15/15` | `15/15` | `15/15` | `1,885 Hz` (`0.53 ms/step`) |
| **OOD `2×` Position Shift (stress test)** | **91.7%** (`55/60`) | `13/15` | `14/15` | `14/15` | `14/15` | `1,897 Hz` (`0.53 ms/step`) |

![Mini-VLA Training Convergence and Live Evaluation Results](assets/fig1_vla_results.png)

---

## 6. Step-by-Step Setup & Usage Guide

### Step 1: Clone & Create Environment
```bash
git clone https://github.com/WaiHninEaindrarMg/VLA-Humanoids-Actions.git
cd VLA-Humanoids-Actions

conda create -n vla_humanoid python=3.11 -y
conda activate vla_humanoid
```

### Step 2: Install PyTorch (CUDA) & Project Dependencies
```bash
# For NVIDIA RTX 50-series (Blackwell, CUDA 12.8):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# (For RTX 30/40-series, use cu124 instead: --index-url https://download.pytorch.org/whl/cu124)

# Install MuJoCo, Transformers, ImageIO, Matplotlib, etc.:
pip install -r requirements.txt

# Verify GPU + MuJoCo physics & offscreen rendering:
python scripts/check_setup.py
```

### Step 3: Run the Full Pipeline
```bash
# 1. Preview the 3-humanoid MuJoCo scene (add --view for interactive 3D window)
python scripts/preview_scene.py --view

# 2. Verify the scripted teacher on sit / fight / fall / pick_phone (add --view for 3D)
python scripts/scripted_expert.py

# 3. Record 80 verified 3-camera episodes (12,800 frames -> data/humanoid_vla_dataset.npz)
python scripts/record_dataset.py --episodes-per-action 20

# 4. Train the 3-Camera Mini-VLA on GPU (~4 min on RTX 5070 Ti -> outputs/mini_vla.pt)
python scripts/train_vla.py --epochs 55 --batch-size 64

# 5. Evaluate across 120 unseen episodes & render HD 3-view MP4/GIF + result charts
python scripts/eval_and_render.py
python scripts/generate_visuals.py
```

### Step 4: Try Any Custom English Prompt Live in 3D!
```bash
python scripts/eval_and_render.py --prompt "sit on the chair" --view
python scripts/eval_and_render.py --prompt "spar with the red opponent" --view
python scripts/eval_and_render.py --prompt "fall onto the ground" --view
python scripts/eval_and_render.py --prompt "pick up the phone on the ground and give it to red" --view
```

---

## 7. Repository Structure

```text
vla-humanoid-actions/
├── env/
│   ├── humanoid_actions.xml    # 3-humanoid MuJoCo XML scene (chair, ground phone, 3 cameras)
│   ├── humanoid_env.py         # 50 Hz MuJoCo wrapper + reactive Red & Green partner controllers
│   └── prompts.py              # 24 paraphrased training prompts + 4 held-out test prompts
├── models/
│   └── mini_vla.py             # Shared Vision CNN + Frozen CLIP Text + Action-Chunking Transformer
├── scripts/
│   ├── check_setup.py          # PyTorch CUDA + MuJoCo sanity check
│   ├── preview_scene.py        # Scene stability test & 3-camera preview renderer
│   ├── scripted_expert.py      # Keyframe teacher controller & physics verification
│   ├── record_dataset.py       # Verified 3-view demonstration dataset recorder
│   ├── train_vla.py            # Mixed-precision GPU training loop with augmentations
│   ├── eval_and_render.py      # 120-episode benchmark, HD MP4/GIF renderer & live 3D prompt mode
│   └── generate_visuals.py     # Training loss & evaluation chart generator
├── assets/
│   ├── demo_vla_preview.gif    # Live 3-view VLA rollout GIF (unseen prompts)
│   ├── vla_humanoid_demo.mp4   # Full HD 1440x528 3-view rollout MP4
│   ├── fig1_vla_results.png    # Training convergence & evaluation benchmark chart
│   └── scene_preview.png       # 3-camera (Front | Side | Top) scene overview
├── results/
│   ├── train_history.json      # Epoch-by-epoch training loss & learning rate log
│   └── eval_results.json       # Full 120-episode evaluation metrics
├── requirements.txt            # Detailed Python dependencies
├── .gitignore                  # Excludes large datasets (data/) and weights (outputs/)
├── LICENSE                     # MIT License
└── README.md
```

---

## Hardware & Software Tested
- **OS:** Windows 11
- **GPU:** NVIDIA GeForce RTX 5070 Ti (16 GB VRAM)
- **Python / Libraries:** Python 3.11, PyTorch `2.11.0+cu128`, MuJoCo `4.2.0`, Transformers `5.27.1`

## License & Author
Released under the [MIT License](LICENSE).  
Created by **WaiHninEaindrarMg** ([github.com/WaiHninEaindrarMg](https://github.com/WaiHninEaindrarMg)).
