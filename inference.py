from pathlib import Path
import sys
import torch

# Make local model_code imports work
PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_CODE_DIR = PROJECT_ROOT / "model_code"
if str(MODEL_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_CODE_DIR))

from fusion_model import CrowdEmotionModel
from preprocess import Preprocessor

# Emotion labels based on your project structure
EMOTION_LABELS = ["Positive", "Negative", "Neutral"]

# Paths
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints_local" / "best_fusion.pt"

# Globals so we do not reload every request
_model = None
_preprocessor = None
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model_once():
    global _model

    if _model is not None:
        return _model

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    sargs = ckpt.get("args", {})
    state = ckpt["model_state"]

    model = CrowdEmotionModel(
        face_feat_dim=sargs.get("face_dim", 512),
        body_feat_dim=sargs.get("body_dim", 512),
        gru_hidden=sargs.get("gru_hidden", 256),
        num_classes=3,
        lambda_init=sargs.get("lambda_init", 0.3),
        dropout=sargs.get("dropout", 0.4),
    )

    model.load_state_dict(state)
    model.to(_device)
    model.eval()

    _model = model
    return _model


def load_preprocessor_once():
    global _preprocessor

    if _preprocessor is not None:
        return _preprocessor

    _preprocessor = Preprocessor()
    return _preprocessor


def build_single_video_batch(processed: dict) -> dict:
    """
    Convert one processed video dict into a batch of size 1.
    Apply the same basic dtype conversion needed for inference.
    """

    face_crops = processed["face_crops"].float() / 255.0
    body_crops = processed["body_crops"].float() / 255.0
    pas_images = processed["pas_images"].float()
    face_mask = processed["face_mask"]

    batch = {
        "face_crops": face_crops.unsqueeze(0).to(_device),
        "face_mask": face_mask.unsqueeze(0).to(_device),
        "body_crops": body_crops.unsqueeze(0).to(_device),
        "pas_images": pas_images.unsqueeze(0).to(_device),
        "lengths": torch.tensor([processed["face_crops"].shape[0]], dtype=torch.long, device=_device),
    }
    return batch


@torch.no_grad()
def run_model_on_video(video_path: str) -> dict:
    model = load_model_once()
    preprocessor = load_preprocessor_once()

    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    # Label is not used for inference meaningfully here, so set dummy 0
    processed = preprocessor.process_video(video_path, label=0)
    batch = build_single_video_batch(processed)

    output = model(batch, return_intermediate=True)

    probs = output["probs_fused"][0].detach().cpu().tolist()
    pred_index = int(output["pred"][0].item())
    dominant_emotion = EMOTION_LABELS[pred_index]

    result = {
        "status": "success",
        "filename": video_path.name,
        "dominant_emotion": dominant_emotion,
        "emotion_probabilities": {
            EMOTION_LABELS[0]: round(float(probs[0]), 4),
            EMOTION_LABELS[1]: round(float(probs[1]), 4),
            EMOTION_LABELS[2]: round(float(probs[2]), 4),
        },
        "message": "Real model inference completed"
    }

    return result