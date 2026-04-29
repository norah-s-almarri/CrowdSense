"""
fusion_model.py — Late Fusion Model (Method A + B)

Fusion strategy: learned gating network (replaces fixed λ weighted average).

Instead of:
    p_fusion = λ · p_face + (1−λ) · p_body   (fixed scalar, same for all samples)

We use:
    gate     = sigmoid(MLP([p_face; p_body]))  (per-sample, per-class weights)
    p_fusion = gate · p_face + (1−gate) · p_body

The gate MLP is small (6→16→3) so it can't overfit, but it can learn:
  - when face is more reliable (e.g. close-up, clear expression → trust face more)
  - when body is more reliable (e.g. no clear face → ignore face signal)
  - class-specific weighting (e.g. face better at Positive, body better at Negative)

A global bias term (sigmoid of a learnable scalar per class) is added so the
gate has a meaningful starting point even before the MLP learns.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from face_model import FacePath, FACE_DIM, NUM_CLASSES
from body_model import BodyPath, BODY_DIM


class FusionGate(nn.Module):
    """
    Learns per-sample, per-class fusion weights from face+body probabilities.

    Input  : [p_face; p_body]  — (B, 2*num_classes)
    Output : gate              — (B, num_classes)  in (0, 1)

    gate=0 → trust body only
    gate=1 → trust face only
    Initialised near 0.1 (body-dominant) via bias init.
    """
    def __init__(self, num_classes: int = NUM_CLASSES, hidden: int = 16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * num_classes, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_classes),
        )
        # Initialise output bias to logit(0.1) so gate starts body-dominant
        import math
        nn.init.zeros_(self.mlp[0].weight)
        nn.init.zeros_(self.mlp[0].bias)
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.constant_(self.mlp[2].bias,
                          math.log(0.1 / 0.9))  # sigmoid → 0.1

    def forward(self, p_face: torch.Tensor,
                p_body: torch.Tensor) -> torch.Tensor:
        x    = torch.cat([p_face.detach(), p_body.detach()], dim=-1)
        gate = torch.sigmoid(self.mlp(x))          # (B, num_classes)
        return gate


class CrowdEmotionModel(nn.Module):
    """
    Full multimodal crowd-emotion classifier (face + body, learned gate fusion).

    Fusion formula:
        gate     = FusionGate(p_face, p_body)      per-sample, per-class
        p_fusion = gate * p_face + (1 - gate) * p_body
        ŷ        = argmax_c  p_fusion(c)
    """

    def __init__(self,
                 face_feat_dim : int   = FACE_DIM,
                 body_feat_dim : int   = BODY_DIM,
                 gru_hidden    : int   = 256,
                 num_classes   : int   = NUM_CLASSES,
                 lambda_init   : float = 0.1,    # kept for checkpoint compat
                 dropout       : float = 0.4):
        super().__init__()

        self.face_path = FacePath(
            feat_dim    = face_feat_dim,
            num_classes = num_classes,
            dropout     = dropout,
        )
        self.body_path = BodyPath(
            feat_dim    = body_feat_dim,
            gru_hidden  = gru_hidden,
            num_classes = num_classes,
            dropout     = dropout,
        )
        self.gate = FusionGate(num_classes=num_classes)

        # Keep lambda_val property for evaluate.py compatibility
        import math
        raw_init = math.log(lambda_init / (1.0 - lambda_init))
        self._lambda_raw = nn.Parameter(
            torch.tensor([raw_init], dtype=torch.float32),
            requires_grad=False)   # frozen — gate replaces it

    @property
    def lambda_val(self) -> torch.Tensor:
        """Mean gate value across classes — shown in evaluate.py output."""
        return torch.sigmoid(self._lambda_raw)

    def forward(self, batch: dict, return_intermediate: bool = False) -> dict:
        lengths = batch.get("lengths", None)
        logits_face, probs_face = self.face_path(
            batch["face_crops"], batch["face_mask"], lengths=lengths)
        logits_body, probs_body = self.body_path(
            batch["body_crops"], batch["pas_images"], lengths=lengths)

        gate         = self.gate(probs_face, probs_body)   # (B, C)
        probs_fused  = gate * probs_face  + (1 - gate) * probs_body
        logits_fused = gate * logits_face + (1 - gate) * logits_body
        pred         = probs_fused.argmax(dim=-1)

        out = {"logits_fused": logits_fused, "probs_fused": probs_fused, "pred": pred}
        if return_intermediate:
            out.update({
                "logits_face": logits_face, "probs_face":  probs_face,
                "logits_body": logits_body, "probs_body":  probs_body,
                "gate":        gate.detach(),
            })
        return out

    def forward_face_only(self, batch: dict) -> dict:
        lengths = batch.get("lengths", None)
        logits_face, probs_face = self.face_path(
            batch["face_crops"], batch["face_mask"], lengths=lengths)
        return {"logits_fused": logits_face, "probs_fused": probs_face,
                "pred": probs_face.argmax(dim=-1)}

    def forward_body_only(self, batch: dict) -> dict:
        lengths = batch.get("lengths", None)
        logits_body, probs_body = self.body_path(
            batch["body_crops"], batch["pas_images"], lengths=lengths)
        return {"logits_fused": logits_body, "probs_fused": probs_body,
                "pred": probs_body.argmax(dim=-1)}