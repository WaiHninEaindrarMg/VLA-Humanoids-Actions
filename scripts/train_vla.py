"""Lesson 5: Train the Mini-VLA model on your NVIDIA GPU.

Features (inspired by the reference repo):
  - Preloads the entire dataset into RAM once for blazing-fast GPU training
  - Precomputes CLIP text embeddings for all 24 training paraphrases
  - Applies GPU image augmentations (brightness jitter + mild sensor noise)
  - Trains with Action Chunking (predicts next 8 timesteps of 14D joint actions)
  - Saves checkpoint to outputs/mini_vla.pt and loss history to results/train_history.json

Usage:
  python scripts/train_vla.py
  python scripts/train_vla.py --epochs 50 --batch-size 64
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.mini_vla import CLIPTextEncoder, MiniVLA


class HumanoidVLADataset(Dataset):
    """In-RAM dataset that slices (front_img, side_img, state, text_emb) -> action_chunk."""

    def __init__(self, npz_path: str, chunk_size: int = 8, text_cache: dict[str, np.ndarray] = None):
        data = np.load(npz_path, allow_pickle=False)
        self.images_front = data["images_front"]          # (N, H, W, 3) uint8
        self.images_side = data["images_side"]            # (N, H, W, 3) uint8
        self.images_top = data["images_top"]              # (N, H, W, 3) uint8
        self.states = data["states"].astype(np.float32)   # (N, 30)
        self.actions = data["actions"].astype(np.float32) # (N, 14)
        self.episode_ids = data["episode_ids"]            # (N,)
        self.prompts = data["prompts"]                    # (N,) str
        self.chunk_size = chunk_size

        # Compute normalization statistics
        self.state_mean = self.states.mean(axis=0)
        self.state_std = np.maximum(self.states.std(axis=0), 1e-4)
        self.action_mean = self.actions.mean(axis=0)
        self.action_std = np.maximum(self.actions.std(axis=0), 1e-4)

        self.norm_states = (self.states - self.state_mean) / self.state_std
        self.norm_actions = (self.actions - self.action_mean) / self.action_std

        # Map each frame to its precomputed CLIP text embedding
        unique_prompts = sorted(set(self.prompts.tolist()))
        self.unique_prompts = unique_prompts
        self.prompt_to_idx = {p: i for i, p in enumerate(unique_prompts)}
        self.prompt_indices = np.array([self.prompt_to_idx[p] for p in self.prompts], dtype=np.int64)
        self.text_embs = None  # Filled after CLIP encodes unique_prompts

        # Build action chunk lookup table (clamped to end of each episode)
        n = len(self.states)
        self.chunk_indices = np.zeros((n, chunk_size), dtype=np.int64)
        for i in range(n):
            ep = self.episode_ids[i]
            for k in range(chunk_size):
                j = min(i + k, n - 1)
                if self.episode_ids[j] != ep:
                    j = self.chunk_indices[i, k - 1]
                self.chunk_indices[i, k] = j

    def set_text_embeddings(self, emb_table: np.ndarray):
        self.text_embs = emb_table.astype(np.float32)

    def __len__(self):
        return len(self.states)

    def __getitem__(self, idx):
        front = torch.from_numpy(self.images_front[idx]).permute(2, 0, 1).float() / 255.0
        side = torch.from_numpy(self.images_side[idx]).permute(2, 0, 1).float() / 255.0
        top = torch.from_numpy(self.images_top[idx]).permute(2, 0, 1).float() / 255.0
        state = torch.from_numpy(self.norm_states[idx])
        text_emb = torch.from_numpy(self.text_embs[self.prompt_indices[idx]])
        action_chunk = torch.from_numpy(self.norm_actions[self.chunk_indices[idx]])
        return front, side, top, state, text_emb, action_chunk


def augment_images(img: torch.Tensor) -> torch.Tensor:
    """Fast GPU augmentation: random brightness jitter + slight sensor noise (50% of batches)."""
    if torch.rand(1).item() < 0.5:
        # Per-sample brightness scale in [0.65, 1.25] (improves low-light robustness!)
        scale = torch.empty((img.shape[0], 1, 1, 1), device=img.device).uniform_(0.65, 1.25)
        noise = torch.randn_like(img) * 0.015
        img = (img * scale + noise).clamp(0.0, 1.0)
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="data/humanoid_vla_dataset.npz")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--out", type=str, default="outputs/mini_vla.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Lesson 5: Training Mini-VLA on {device} ===")

    dataset = HumanoidVLADataset(args.dataset, chunk_size=args.chunk_size)
    print(f"Loaded {len(dataset)} frames, {len(dataset.unique_prompts)} unique training prompts.")

    # Precompute CLIP text embeddings once
    print("Loading pretrained CLIP text encoder (openai/clip-vit-base-patch32)...")
    clip_encoder = CLIPTextEncoder().to(device)
    with torch.no_grad():
        emb_table = clip_encoder.encode(dataset.unique_prompts, device=device).cpu().numpy()
    dataset.set_text_embeddings(emb_table)
    del clip_encoder
    torch.cuda.empty_cache()

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)

    model = MiniVLA(
        state_dim=dataset.states.shape[1],
        action_dim=dataset.actions.shape[1],
        text_dim=emb_table.shape[1],
        d_model=256,
        chunk_size=args.chunk_size,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Mini-VLA trainable parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    criterion = nn.SmoothL1Loss(beta=0.1)

    history = {"epoch": [], "loss": [], "lr": []}
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0

        for front, side, top, state, text_emb, target_chunk in loader:
            front = augment_images(front.to(device, non_blocking=True))
            side = augment_images(side.to(device, non_blocking=True))
            top = augment_images(top.to(device, non_blocking=True))
            state = state.to(device, non_blocking=True)
            text_emb = text_emb.to(device, non_blocking=True)
            target_chunk = target_chunk.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred_chunk = model(front, side, top, state, text_emb)
                loss = criterion(pred_chunk, target_chunk)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = running_loss / max(n_batches, 1)
        cur_lr = scheduler.get_last_lr()[0]
        history["epoch"].append(epoch)
        history["loss"].append(avg_loss)
        history["lr"].append(cur_lr)

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            elapsed = time.time() - start_time
            print(f"Epoch {epoch:02d}/{args.epochs} | Loss: {avg_loss:.5f} | LR: {cur_lr:.2e} | Time: {elapsed:.1f}s")

    # Save checkpoint with normalization stats and model config
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "state_dim": int(dataset.states.shape[1]),
                "action_dim": int(dataset.actions.shape[1]),
                "text_dim": int(emb_table.shape[1]),
                "d_model": 256,
                "chunk_size": args.chunk_size,
            },
            "norm_stats": {
                "state_mean": dataset.state_mean,
                "state_std": dataset.state_std,
                "action_mean": dataset.action_mean,
                "action_std": dataset.action_std,
            },
        },
        out_path,
    )

    hist_path = Path("results/train_history.json")
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    hist_path.write_text(json.dumps(history, indent=2))

    total_time = time.time() - start_time
    print(f"\nTraining complete in {total_time:.1f}s! Final loss: {history['loss'][-1]:.5f}")
    print(f"Saved model checkpoint : {out_path}")
    print(f"Saved training history : {hist_path}")


if __name__ == "__main__":
    main()
