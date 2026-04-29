"""
face_model.py — Face Expression Stream (Method A)

Components:
    DepthwiseSeparableConv  – DW conv building block
    EmoNetBlock             – Bottleneck block used by EmoNet
    EmoNet                  – Streamlined facial-expression CNN (112×112 input)
    NVPF                    – Non-Volume Preserving Fusion: N faces → 1 frame vector
    FacePath                – Full face stream wiring all components together

Data flow:
    (B, T, F, 3, 112, 112)  face crops
        └─ EmoNet (per face)        → (B·T·F, 512)
        └─ NVPF  (per frame)        → (B·T, 512)   multi-face → single frame vec
        └─ GRU   (over time)        → (B, 512)     video-level embedding
        └─ Linear head              → (B, 3)       logits  /  softmax probs
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Shared constants (re-exported so fusion_model can import them) ────────────
NUM_CLASSES = 3      # Positive / Neutral / Negative
FACE_DIM    = 512    # EmoNet output feature dimension


# ═════════════════════════════════════════════════════════════════════════════
# Building blocks
# ═════════════════════════════════════════════════════════════════════════════

class DepthwiseSeparableConv(nn.Module):
    """
    Depthwise 3×3 followed by pointwise 1×1 convolution.
    Optionally uses a linear (no-ReLU) output activation for use inside
    EmoNetBlock's projection step.
    """
    def __init__(self, in_c: int, out_c: int,
                 stride: int = 1, linear: bool = False):
        super().__init__()
        self.dw  = nn.Conv2d(in_c, in_c, 3, stride=stride,
                             padding=1, groups=in_c, bias=False)
        self.bn1 = nn.BatchNorm2d(in_c)
        self.pw  = nn.Conv2d(in_c, out_c, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.act = nn.Identity() if linear else nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.dw(x)), inplace=True)
        return self.act(self.bn2(self.pw(x)))


class EmoNetBlock(nn.Module):
    """
    EmoNet inverted-residual bottleneck:
        Conv 1×1 (expand)  →  DWConv 3×3  →  Conv 1×1 (project, linear)

    A skip connection is added only when in_c == out_c and stride == 1.
    """
    def __init__(self, in_c: int, mid_c: int, out_c: int,
                 stride: int = 1, residual: bool = True):
        super().__init__()
        self.use_residual = residual and (in_c == out_c) and (stride == 1)
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_c, mid_c, 1, bias=False),
            nn.BatchNorm2d(mid_c),
            nn.ReLU(inplace=True),
        )
        self.dw    = DepthwiseSeparableConv(mid_c, mid_c, stride=stride)
        self.conv2 = nn.Sequential(
            nn.Conv2d(mid_c, out_c, 1, bias=False),
            nn.BatchNorm2d(out_c),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.dw(out)
        out = self.conv2(out)
        return out + x if self.use_residual else out


# ═════════════════════════════════════════════════════════════════════════════
# EmoNet — facial-expression backbone
# ═════════════════════════════════════════════════════════════════════════════

class EmoNet(nn.Module):
    """
    Streamlined MobileNet-V1-style backbone specialised for 112×112 aligned
    face crops.  Produces a compact feature vector (default 512-d) that
    encodes the key emotional traits of a single face.

    Input  : (B, 3, 112, 112)   — aligned, normalised face crop
    Output : (B, feat_dim)      — feature vector  (return_features=True)
           | (B, num_classes)   — class logits    (return_features=False)
    """

    def __init__(self, num_classes: int = NUM_CLASSES,
                 feat_dim: int = FACE_DIM):
        super().__init__()

        # Stage 1 – initial stride-2 conv  → 56×56
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        # Stage 2 – depth-wise refinement  → 56×56
        self.stage2 = nn.Sequential(
            DepthwiseSeparableConv(64, 64),
        )
        # Stage 3 – first down-sample      → 28×28
        self.stage3 = nn.Sequential(
            EmoNetBlock(64,  128, 128, stride=2, residual=False),
            EmoNetBlock(128, 128,  64),
        )
        # Stage 4 – second down-sample     → 14×14
        self.stage4 = nn.Sequential(
            EmoNetBlock(64,  128, 128, stride=2, residual=False),
            EmoNetBlock(128, 128, 128, residual=False),
            EmoNetBlock(128, 128, 128, residual=False),
            EmoNetBlock(128, 128, 128, residual=False),
        )
        # Stage 5 – channel expansion      → 14×14
        self.stage5 = nn.Sequential(
            EmoNetBlock(128, 256, 256, residual=False),
            EmoNetBlock(256, 256, 128, residual=False),
        )
        # Stage 6 – third down-sample      → 7×7
        self.stage6 = nn.Sequential(
            EmoNetBlock(128, 256, 256, stride=2, residual=False),
            EmoNetBlock(256, 256, 128, residual=False),
        )
        # Stage 7 – pointwise expansion    → 7×7, 512ch
        self.stage7 = nn.Sequential(
            nn.Conv2d(128, 512, 1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        self.gap     = nn.AdaptiveAvgPool2d(1)
        self.fc_feat = nn.Linear(512, feat_dim)
        self.fc_cls  = nn.Linear(feat_dim, num_classes)

    def forward(self, x: torch.Tensor,
                return_features: bool = True) -> torch.Tensor:
        x    = self.stem(x)
        x    = self.stage2(x)
        x    = self.stage3(x)
        x    = self.stage4(x)
        x    = self.stage5(x)
        x    = self.stage6(x)
        x    = self.stage7(x)
        x    = self.gap(x).flatten(1)    # (B, 512)
        feat = self.fc_feat(x)           # (B, feat_dim)
        if return_features:
            return feat
        return self.fc_cls(feat)         # (B, num_classes)


# ═════════════════════════════════════════════════════════════════════════════
# NVPF — Non-Volume Preserving Fusion (multi-face → single frame vector)
# ═════════════════════════════════════════════════════════════════════════════

class NVPF(nn.Module):
    """
    Fuses up to F face feature vectors per frame into a single frame-level
    descriptor using learned attention weights.

    Invalid (padding) faces are masked to -inf before softmax so they
    contribute zero weight to the fused output.
    """

    def __init__(self, feat_dim: int = FACE_DIM):
        super().__init__()
        self.norm       = nn.LayerNorm(feat_dim)
        self.transform  = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.GELU(),
            nn.Linear(feat_dim, feat_dim),
        )
        self.attn_score = nn.Linear(feat_dim, 1)

    def forward(self, face_feats: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            face_feats : (B*T, F, D)  — per-face feature vectors
            mask       : (B*T, F)     — True = valid detection
        Returns:
            fused      : (B*T, D)     — single frame descriptor
        """
        x      = self.transform(self.norm(face_feats))           # (BT, F, D)
        scores = self.attn_score(x).squeeze(-1)            # (BT, F)

        # Suppress padding positions
        scores = scores.masked_fill(~mask, float("-inf"))

        # Edge case: all faces invalid → treat every slot equally
        all_invalid = (~mask).all(dim=-1, keepdim=True)   # (BT, 1)
        scores      = scores.masked_fill(
            all_invalid.expand_as(scores), 0.0)

        weights = F.softmax(scores, dim=-1).unsqueeze(-1)  # (BT, F, 1)
        fused   = (x * weights).sum(dim=1)                 # (BT, D)
        return fused


# ═════════════════════════════════════════════════════════════════════════════
# TNVPF — kept for loading old checkpoints only, not used in new training
# ═════════════════════════════════════════════════════════════════════════════

class TNVPF(nn.Module):
    """Legacy Transformer temporal module. Kept so old checkpoints can be
    loaded without error. New training uses GRU inside FacePath instead."""

    def __init__(self, feat_dim: int = FACE_DIM,
                 nhead: int = 4, num_layers: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feat_dim, nhead=nhead,
            dim_feedforward=feat_dim, dropout=dropout, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pool    = nn.AdaptiveAvgPool1d(1)

    def forward(self, seq, lengths=None):
        out = self.encoder(seq)
        return self.pool(out.transpose(1, 2)).squeeze(-1)


# ═════════════════════════════════════════════════════════════════════════════
# FacePath — full face expression stream
# ═════════════════════════════════════════════════════════════════════════════

class FacePath(nn.Module):
    """
    Complete facial expression stream:

        EmoNet (per face)  →  NVPF (per frame)  →  GRU (over time)
        →  Linear head  →  logits + softmax probabilities

    GRU replaces the Transformer (TNVPF) — same sequence modelling capability,
    O(T) memory instead of O(T²), and fully supported on MPS without fallback.
    """

    def __init__(self, feat_dim: int = FACE_DIM,
                 num_classes: int = NUM_CLASSES,
                 dropout: float = 0.4):
        super().__init__()
        self.emonet = EmoNet(num_classes=num_classes, feat_dim=feat_dim)
        self.nvpf   = NVPF(feat_dim)
        self.gru    = nn.GRU(feat_dim, feat_dim, num_layers=2,
                             batch_first=True, dropout=dropout)
        self.norm   = nn.LayerNorm(feat_dim)   # stabilises GRU output
        self.drop   = nn.Dropout(dropout)
        self.head   = nn.Linear(feat_dim, num_classes)
        self._init_weights()

    def _init_weights(self):
        # Head: small init → starts near uniform predictions, avoids early collapse
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)
        # GRU: orthogonal recurrent weights → better gradient flow
        for name, p in self.gru.named_parameters():
            if "weight_hh" in name:
                nn.init.orthogonal_(p)
            elif "weight_ih" in name:
                nn.init.xavier_uniform_(p)
            elif "bias" in name:
                nn.init.zeros_(p)

    def forward(self,
                face_crops: torch.Tensor,
                face_mask:  torch.Tensor,
                lengths:    torch.Tensor | None = None
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            face_crops : (B, T, F, 3, 112, 112)
            face_mask  : (B, T, F)   bool — True = valid face detection
            lengths    : (B,)        valid frame count per video
        Returns:
            logits : (B, num_classes)
            probs  : (B, num_classes)  softmax probabilities
        """
        B, T, Nf, C, H, W = face_crops.shape
        D = self.emonet.fc_feat.out_features

        # ── 1. EmoNet: one video at a time to keep peak memory low ───────────
        flat_feats = torch.zeros(B * T, Nf, D,
                                 device=face_crops.device,
                                 dtype=face_crops.dtype)
        for b in range(B):
            faces_b = face_crops[b].reshape(T * Nf, C, H, W)
            feats_b = self.emonet(faces_b)                     # (T*Nf, D)
            flat_feats[b * T : (b + 1) * T] = feats_b.reshape(T, Nf, D)
            del faces_b, feats_b

        flat_mask = face_mask.reshape(B * T, Nf)               # (BT, Nf)

        # ── 2. NVPF: N faces → 1 frame vector ────────────────────────────────
        frame_feats = self.nvpf(flat_feats, flat_mask)         # (BT, D)
        frame_feats = frame_feats.view(B, T, -1)               # (B, T, D)

        # ── 3. GRU: temporal aggregation ─────────────────────────────────────
        if lengths is not None:
            packed    = nn.utils.rnn.pack_padded_sequence(
                frame_feats, lengths.cpu(), batch_first=True, enforce_sorted=False)
            _, hidden = self.gru(packed)                       # (1, B, D)
        else:
            _, hidden = self.gru(frame_feats)

        video_feat = self.norm(self.drop(hidden[-1]))          # (B, D)

        # ── 4. Classification head ────────────────────────────────────────────
        logits = self.head(video_feat)
        probs  = F.softmax(logits, dim=-1)
        return logits, probs