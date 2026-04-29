"""
body_model.py — Body Gesture Stream (Method B)

Changes vs. original
─────────────────────
  • BodyPath.dropout : 0.3 → 0.4 (default); now accepted as constructor arg
    so fusion_model.py can propagate the global dropout setting.

Components:
    ContInBlock     – Context Infusion block (PERI framework)
    PASResNet18     – Modified ResNet-18 with three Cont-In stages
    BodyPath        – Full body stream: PASResNet18 per frame → GRU → logits
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights

NUM_CLASSES = 3
BODY_DIM    = 512


# ═════════════════════════════════════════════════════════════════════════════
# ContInBlock — Context Infusion Block
# ═════════════════════════════════════════════════════════════════════════════

class ContInBlock(nn.Module):
    """
    Fuses PAS-derived landmark features into ResNet appearance features.
    Placed after ResNet-18 layers 1, 2, and 3 (PERI framework).
    """

    def __init__(self, app_channels: int, lm_channels: int, out_channels: int):
        super().__init__()
        self.lm_refine = nn.Sequential(
            nn.Conv2d(lm_channels, lm_channels, 1, bias=False),
            nn.BatchNorm2d(lm_channels),
            nn.ReLU(inplace=True),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(app_channels + lm_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, app_feat: torch.Tensor, lm_feat: torch.Tensor) -> torch.Tensor:
        if lm_feat.shape[-2:] != app_feat.shape[-2:]:
            lm_feat = F.interpolate(lm_feat, size=app_feat.shape[-2:],
                                    mode="bilinear", align_corners=False)
        lm_feat = self.lm_refine(lm_feat)
        return self.fusion(torch.cat([app_feat, lm_feat], dim=1))


# ═════════════════════════════════════════════════════════════════════════════
# PASResNet18 — Context-guided Body Feature Extractor
# ═════════════════════════════════════════════════════════════════════════════

class PASResNet18(nn.Module):
    """
    ResNet-18 with PAS landmark context injected at three depths (PERI).

    Input:
        body_crop : (B, 3, 224, 224)
        pas_image : (B, 1, 224, 224)
    Output:
        feature   : (B, feat_dim)
    """

    def __init__(self, feat_dim: int = BODY_DIM):
        super().__init__()
        # ImageNet pretrained — same transfer learning benefit as EmoNet+FER2013
        base = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)

        self.stem   = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1   # 64ch,  56×56
        self.layer2 = base.layer2   # 128ch, 28×28
        self.layer3 = base.layer3   # 256ch, 14×14
        self.layer4 = base.layer4   # 512ch,  7×7
        self.gap    = nn.AdaptiveAvgPool2d(1)

        self.pas_encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        self.cin1 = ContInBlock(64,  32, 64)
        self.cin2 = ContInBlock(128, 32, 128)
        self.cin3 = ContInBlock(256, 32, 256)

        self.fc_feat = nn.Linear(512, feat_dim)

    def forward(self, body_crop: torch.Tensor, pas_image: torch.Tensor) -> torch.Tensor:
        lm_feat = self.pas_encoder(pas_image)   # (B, 32, 56, 56)

        x = self.stem(body_crop)                # (B, 64, 56, 56)
        x = self.cin1(self.layer1(x), lm_feat) # (B, 64, 56, 56)
        x = self.cin2(self.layer2(x), lm_feat) # (B, 128, 28, 28)
        x = self.cin3(self.layer3(x), lm_feat) # (B, 256, 14, 14)
        x = self.gap(self.layer4(x)).flatten(1) # (B, 512)
        return self.fc_feat(x)                  # (B, feat_dim)


# ═════════════════════════════════════════════════════════════════════════════
# BodyPath — full body gesture stream
# ═════════════════════════════════════════════════════════════════════════════

class BodyPath(nn.Module):
    """
    PASResNet18 (per frame) → 2-layer GRU (temporal) → Linear head.

    dropout default raised from 0.3 → 0.4 for the 300-video regime;
    accepted as a constructor argument so fusion_model can pass it in.
    """

    def __init__(self,
                 feat_dim   : int   = BODY_DIM,
                 gru_hidden : int   = 256,
                 num_classes: int   = NUM_CLASSES,
                 dropout    : float = 0.4):       # FIX: was hardcoded 0.3
        super().__init__()
        self.pas_resnet = PASResNet18(feat_dim=feat_dim)
        self.gru        = nn.GRU(
            input_size  = feat_dim,
            hidden_size = gru_hidden,
            num_layers  = 2,
            batch_first = True,
            dropout     = dropout,   # FIX: 0.3 → 0.4
            bidirectional = False,
        )
        self.head        = nn.Linear(gru_hidden, num_classes)
        self._gru_hidden = gru_hidden

    def forward(self,
                body_crops: torch.Tensor,
                pas_images: torch.Tensor,
                lengths:    torch.Tensor | None = None
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            body_crops : (B, T, 3, 224, 224)
            pas_images : (B, T, 1, 224, 224)
            lengths    : (B,) valid frame count per video (optional)
        Returns:
            logits : (B, num_classes)
            probs  : (B, num_classes)
        """
        B, T, C, H, W = body_crops.shape

        flat_feat = self.pas_resnet(
            body_crops.view(B * T, C, H, W),
            pas_images.view(B * T, 1, H, W),
        )
        seq = flat_feat.view(B, T, -1)   # (B, T, feat_dim)

        if lengths is not None:
            packed       = nn.utils.rnn.pack_padded_sequence(
                seq, lengths.cpu(), batch_first=True, enforce_sorted=False)
            _, h_n = self.gru(packed)
        else:
            _, h_n = self.gru(seq)

        logits = self.head(h_n[-1])      # (B, num_classes)
        return logits, F.softmax(logits, dim=-1)