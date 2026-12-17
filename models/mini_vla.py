"""Lesson 5: Mini-VLA (Vision-Language-Action) Architecture in PyTorch.

Architecture overview:
  1. Vision Encoder (V)   : Shared CNN encodes front_cam & side_cam RGB images -> two 256D tokens
  2. Language Encoder (L) : Frozen pretrained CLIP text encoder -> 512D text vector -> 256D token
  3. State Encoder (S)    : MLP encodes 30D robot proprioception -> 256D token
  4. Action Head (A)      : 3-layer Transformer fuses [V_front, V_side, L, S] with K=8 learnable
                            action queries -> outputs next K=8 steps of 14D joint targets!
"""

import torch
import torch.nn as nn
from transformers import CLIPTextModel, CLIPTokenizer


class CLIPTextEncoder(nn.Module):
    """Frozen pretrained CLIP text encoder for open-vocabulary language understanding."""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        super().__init__()
        self.model_name = model_name
        self.tokenizer = CLIPTokenizer.from_pretrained(model_name)
        self.text_model = CLIPTextModel.from_pretrained(model_name)
        # Freeze CLIP weights so it preserves general English understanding
        for p in self.text_model.parameters():
            p.requires_grad = False
        self.text_model.eval()
        self.embed_dim = self.text_model.config.hidden_size  # 512

    @torch.no_grad()
    def encode(self, prompts: list[str], device: torch.device) -> torch.Tensor:
        """Convert a list of English strings into L2-normalized 512D embeddings."""
        inputs = self.tokenizer(
            prompts, padding=True, truncation=True, max_length=32, return_tensors="pt"
        ).to(device)
        outputs = self.text_model(**inputs)
        emb = outputs.pooler_output  # (B, 512)
        return nn.functional.normalize(emb, dim=-1)


class VisionCNN(nn.Module):
    """Lightweight CNN that turns a (B, 3, 96, 96) RGB camera image into a 256D token."""

    def __init__(self, d_model: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),   # 96 -> 48
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 48 -> 24
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), # 24 -> 12
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, d_model, kernel_size=3, stride=2, padding=1),  # 12 -> 6
            nn.BatchNorm2d(d_model),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        return self.net(img)


class MiniVLA(nn.Module):
    """Dual-camera Vision-Language-Action model with Action Chunking."""

    def __init__(
        self,
        state_dim: int = 30,
        action_dim: int = 14,
        text_dim: int = 512,
        d_model: int = 256,
        chunk_size: int = 8,
        num_layers: int = 3,
        num_heads: int = 4,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.d_model = d_model

        # 1. Vision encoder (shared weights for Front, Side, and Top cameras)
        self.vision_encoder = VisionCNN(d_model=d_model)
        self.cam_front_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cam_side_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cam_top_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # 2. Language projection (512D CLIP -> 256D)
        self.lang_proj = nn.Sequential(
            nn.Linear(text_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # 3. Robot proprioception projection (30D state -> 256D)
        self.state_proj = nn.Sequential(
            nn.Linear(state_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # 4. Learnable Action Chunk query tokens (K = 8 future steps)
        self.action_queries = nn.Parameter(torch.randn(1, chunk_size, d_model) * 0.02)

        # 5. Transformer Encoder to fuse [V_front, V_side, L, S, Action_Queries...]
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 6. Action Head: maps each of the K query tokens -> 14D joint target
        self.action_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, action_dim),
        )

    def forward(
        self,
        img_front: torch.Tensor,
        img_side: torch.Tensor,
        img_top: torch.Tensor,
        state: torch.Tensor,
        text_emb: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
          img_front : (B, 3, H, W) float32 in [0, 1]
          img_side  : (B, 3, H, W) float32 in [0, 1]
          img_top   : (B, 3, H, W) float32 in [0, 1]
          state     : (B, 30) normalized robot state
          text_emb  : (B, 512) CLIP language embedding
        Returns:
          pred_chunk: (B, chunk_size, 14) predicted normalized joint actions
        """
        bsz = state.shape[0]

        v_front = self.vision_encoder(img_front).unsqueeze(1) + self.cam_front_emb
        v_side = self.vision_encoder(img_side).unsqueeze(1) + self.cam_side_emb
        v_top = self.vision_encoder(img_top).unsqueeze(1) + self.cam_top_emb
        lang_tok = self.lang_proj(text_emb).unsqueeze(1)
        state_tok = self.state_proj(state).unsqueeze(1)
        queries = self.action_queries.expand(bsz, -1, -1)

        # Sequence length = 5 context tokens + K action query tokens
        tokens = torch.cat([v_front, v_side, v_top, lang_tok, state_tok, queries], dim=1)
        out = self.transformer(tokens)

        action_tokens = out[:, 5:, :]  # Take the K action query outputs
        return self.action_head(action_tokens)
