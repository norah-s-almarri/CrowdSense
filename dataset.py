"""
dataset.py — Dataset classes for Crowd Emotion Recognition.

Flat dataset layout (no pre-existing train/test split):
    root/
        Positive/   *.mp4 | *.avi | *.mov …   (100 videos)
        Negative/                              (100 videos)
        Neutral/                               (100 videos)

All splitting (K-fold CV, held-out test) is handled entirely in train.py
using StratifiedKFold on the full 300-video index list.

Classes
───────
  FlatCrowdEmotionDataset       — live preprocessing (YOLO + InsightFace)
  FlatCachedCrowdEmotionDataset — loads .pt cache files written by preprocess.py
  collate_fn                    — pads temporal dim to longest clip in batch

Landmark / alignment backends (MediaPipe-free):
  • Face landmarks  →  InsightFace  (buffalo_sc, 5-point kps)
  • Pose landmarks  →  YOLOv8-pose  (17 COCO keypoints)
  • Person detect   →  YOLOv8-n     (class 0 = person)
"""

import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
from torchvision import transforms
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# Optional heavy imports — graceful fallback for import-time safety
# ─────────────────────────────────────────────────────────────────────────────
try:
    from ultralytics import YOLO as _YOLO
    _YOLO_AVAILABLE = True
except ImportError:
    _YOLO_AVAILABLE = False
    print("[WARN] ultralytics not installed – YOLO detection will be skipped.")

try:
    import insightface
    from insightface.app import FaceAnalysis
    _INSIGHTFACE_AVAILABLE = True
except ImportError:
    _INSIGHTFACE_AVAILABLE = False
    print("[WARN] insightface not installed – face landmark extraction will be skipped.")


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
EMOTION_CLASSES = ["Positive", "Negative", "Neutral"]
CLASS_TO_IDX    = {c: i for i, c in enumerate(EMOTION_CLASSES)}

FACE_SIZE      = 112    # EmoNet input resolution
BODY_SIZE      = 224    # ResNet-18 input resolution
FPS_SAMPLE     = 2      # CHANGED 1→2: sample 2 fps for richer temporal signal
MAX_FRAMES     = 30     # CHANGED 10→16: more frames per video (covers ~8s at 2fps)
MAX_FACES      = 10     # Max faces fused per frame
NUM_KEYPOINTS  = 17     # COCO pose keypoints (YOLOv8-pose)
GAUSSIAN_SIGMA = 8      # CHANGED 10→8: tighter PAS Gaussians → sharper keypoint signal

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

# Reference 5-point landmarks for face alignment (112×112 target space).
# Order: left-eye, right-eye, nose-tip, mouth-left, mouth-right
REF_PTS = np.array([
    [30.2946, 51.6963],
    [65.5318, 51.5014],
    [48.0252, 71.7366],
    [33.5493, 92.3655],
    [61.7299, 92.2041],
], dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Transforms
# ─────────────────────────────────────────────────────────────────────────────
face_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

body_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# Normalisation used by the cached dataset (stored as uint8)
_face_normalise = transforms.Normalize(mean=[0.5, 0.5, 0.5],
                                        std=[0.5, 0.5, 0.5])
_body_normalise = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                        std=[0.229, 0.224, 0.225])

# Train-time augmentation applied per face crop (after float conversion)
# All ops work on tensors (C, H, W) — no PIL needed.
_face_aug = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomApply([
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2)  # CHANGED: stronger jitter
    ], p=0.7),                                                                  # CHANGED: 0.6→0.7
    transforms.RandomApply([
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))               # CHANGED: wider sigma range
    ], p=0.3),                                                                  # CHANGED: 0.2→0.3
    transforms.RandomErasing(p=0.3, scale=(0.02, 0.12), value=0),             # CHANGED: 0.2→0.3, larger erase
])

_body_aug = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomApply([
        transforms.ColorJitter(brightness=0.4, contrast=0.4)                   # CHANGED: 0.3→0.4
    ], p=0.6),                                                                  # CHANGED: 0.5→0.6
    transforms.RandomErasing(p=0.3, scale=(0.02, 0.12), value=0),             # CHANGED: 0.2→0.3
])


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def align_face_5pt(image_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
    """Align a face crop to FACE_SIZE×FACE_SIZE using 5-point landmarks."""
    M, _ = cv2.estimateAffinePartial2D(kps, REF_PTS, method=cv2.LMEDS)
    if M is None:
        return cv2.resize(image_bgr, (FACE_SIZE, FACE_SIZE))
    return cv2.warpAffine(image_bgr, M, (FACE_SIZE, FACE_SIZE),
                          flags=cv2.INTER_LINEAR)


def build_pas_image(keypoints: list[tuple[float, float]],
                    h: int, w: int,
                    out_size: int = BODY_SIZE,
                    sigma: float = GAUSSIAN_SIGMA) -> np.ndarray:
    """
    Render a Pose Attention Signal (PAS) heatmap as a float32 array in [0,1].
    Each keypoint gets a 2-D Gaussian blob; blobs are summed then normalised.
    """
    heatmap = np.zeros((h, w), dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)
    xs = np.arange(w, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)

    for (x, y) in keypoints:
        blob = np.exp(-((grid_x - x) ** 2 + (grid_y - y) ** 2)
                      / (2 * sigma ** 2))
        heatmap += blob

    if heatmap.max() > 0:
        heatmap /= heatmap.max()

    return cv2.resize(heatmap, (out_size, out_size))


def collect_flat_samples(root: str | Path) -> list[tuple[Path, int]]:
    """
    Scan a flat data root for video files.

    Expected layout:
        root/
            Positive/  *.mp4 …
            Negative/  *.mp4 …
            Neutral/   *.mp4 …

    Returns:
        List of (video_path, label_int) sorted deterministically.
    """
    root    = Path(root)
    samples = []
    for cls_name in EMOTION_CLASSES:
        cls_dir = root / cls_name
        if not cls_dir.exists():
            raise RuntimeError(
                f"Expected class directory not found: {cls_dir}\n"
                f"root must contain: {EMOTION_CLASSES}"
            )
        label = CLASS_TO_IDX[cls_name]
        vids  = sorted(p for p in cls_dir.iterdir()
                       if p.suffix.lower() in VIDEO_EXTS)
        if not vids:
            raise RuntimeError(
                f"No video files found in {cls_dir}. "
                f"Supported extensions: {VIDEO_EXTS}"
            )
        samples.extend((v, label) for v in vids)

    return samples


# ─────────────────────────────────────────────────────────────────────────────
# FlatCrowdEmotionDataset — live preprocessing, flat layout
# ─────────────────────────────────────────────────────────────────────────────
class FlatCrowdEmotionDataset(Dataset):
    """
    Full 300-video dataset with live YOLO + InsightFace preprocessing.

    Reads directly from the flat layout:
        root/Positive/*.mp4
        root/Negative/*.mp4
        root/Neutral/*.mp4

    No train/test split is applied here — use StratifiedKFold in train.py
    with torch.utils.data.Subset to form train/val splits.

    __getitem__ returns:
        {
          "face_crops" : FloatTensor (T, MAX_FACES, 3, 112, 112)
          "face_mask"  : BoolTensor  (T, MAX_FACES)
          "body_crops" : FloatTensor (T, 3, 224, 224)
          "pas_images" : FloatTensor (T, 1, 224, 224)
          "label"      : LongTensor  scalar
          "video_path" : str
        }
    """

    def __init__(self,
                 root:     str,
                 fps:           int  = FPS_SAMPLE,
                 max_frames:    int  = MAX_FRAMES,
                 max_faces:     int  = MAX_FACES,
                 det_model:     str  = "yolov8n.pt",
                 pose_model:    str  = "yolov8n-pose.pt",
                 use_detectors: bool = True):
        super().__init__()
        self.fps           = fps
        self.max_frames    = max_frames
        self.max_faces     = max_faces
        self.det_model     = det_model
        self.pose_model    = pose_model
        self.use_detectors = (use_detectors
                              and _YOLO_AVAILABLE
                              and _INSIGHTFACE_AVAILABLE)

        self.samples: list[tuple[Path, int]] = collect_flat_samples(root)

        # Lazy-init — detectors created inside workers to avoid pickle issues
        self._det_yolo  = None
        self._pose_yolo = None
        self._face_app  = None

    # ── Lazy detector init (safe for DataLoader multiprocessing) ─────────────
    def _init_detectors(self):
        if not self.use_detectors:
            return
        if self._det_yolo is None:
            self._det_yolo = _YOLO(self.det_model)
        if self._pose_yolo is None:
            self._pose_yolo = _YOLO(self.pose_model)
        if self._face_app is None:
            app = FaceAnalysis(
                name="buffalo_sc",
                allowed_modules=["detection"],
                providers=["CPUExecutionProvider"],
            )
            app.prepare(ctx_id=-1, det_size=(640, 640))
            self._face_app = app

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        video_path, label = self.samples[idx]
        self._init_detectors()

        frames = self._sample_frames(video_path)
        T      = len(frames)

        face_crops = torch.zeros(T, self.max_faces, 3, FACE_SIZE, FACE_SIZE)
        face_mask  = torch.zeros(T, self.max_faces, dtype=torch.bool)
        body_crops = torch.zeros(T, 3, BODY_SIZE, BODY_SIZE)
        pas_images = torch.zeros(T, 1, BODY_SIZE, BODY_SIZE)

        for t, frame_bgr in enumerate(frames):
            fc, fm = self._process_faces(frame_bgr)
            bc, pi = self._process_body(frame_bgr)
            n = min(fc.shape[0], self.max_faces)
            face_crops[t, :n] = fc[:n]
            face_mask[t,  :n] = fm[:n]
            body_crops[t]     = bc
            pas_images[t]     = pi

        return {
            "face_crops" : face_crops,
            "face_mask"  : face_mask,
            "body_crops" : body_crops,
            "pas_images" : pas_images,
            "label"      : torch.tensor(label, dtype=torch.long),
            "video_path" : str(video_path),
        }

    # ── Frame sampling ────────────────────────────────────────────────────────
    def _sample_frames(self, video_path: Path) -> list[np.ndarray]:
        cap        = cv2.VideoCapture(str(video_path))
        native_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step       = max(1, int(round(native_fps / self.fps)))

        frames, fid = [], 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if fid % step == 0:
                frames.append(frame)
            fid += 1
        cap.release()

        if not frames:
            return [np.zeros((224, 224, 3), dtype=np.uint8)]
        if len(frames) > self.max_frames:
            idxs   = np.linspace(0, len(frames) - 1,
                                 self.max_frames, dtype=int)
            frames = [frames[i] for i in idxs]
        return frames

    # ── Face processing (InsightFace) ─────────────────────────────────────────
    def _process_faces(self, frame_bgr: np.ndarray
                       ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.use_detectors:
            return (torch.zeros(1, 3, FACE_SIZE, FACE_SIZE),
                    torch.zeros(1, dtype=torch.bool))

        faces        = self._face_app.get(frame_bgr)
        crops, masks = [], []
        for face in faces[:self.max_faces]:
            kps = face.kps
            if kps is None:
                continue
            aligned_bgr = align_face_5pt(frame_bgr, kps)
            aligned_rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
            crops.append(face_transform(aligned_rgb))
            masks.append(True)

        if not crops:
            resized = cv2.resize(
                cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB),
                (FACE_SIZE, FACE_SIZE))
            crops.append(face_transform(resized))
            masks.append(False)

        return torch.stack(crops), torch.tensor(masks, dtype=torch.bool)

    # ── Body processing (YOLOv8-pose) ─────────────────────────────────────────
    def _process_body(self, frame_bgr: np.ndarray
                      ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.use_detectors:
            return (torch.zeros(3, BODY_SIZE, BODY_SIZE),
                    torch.zeros(1, BODY_SIZE, BODY_SIZE))

        h, w = frame_bgr.shape[:2]
        rgb  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        det_results = self._det_yolo.predict(
            frame_bgr, classes=[0], verbose=False, conf=0.4)
        boxes = (det_results[0].boxes.xyxy.cpu().numpy()
                 if len(det_results) > 0 else [])

        if len(boxes) == 0:
            body_arr = cv2.resize(rgb, (BODY_SIZE, BODY_SIZE))
            pas_arr  = np.zeros((BODY_SIZE, BODY_SIZE), dtype=np.float32)
            return (body_transform(body_arr),
                    torch.from_numpy(pas_arr).unsqueeze(0))

        areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
        box   = boxes[int(np.argmax(areas))]
        x1    = max(0, int(box[0])); y1 = max(0, int(box[1]))
        x2    = min(w, int(box[2])); y2 = min(h, int(box[3]))
        cw, ch = x2 - x1, y2 - y1

        if cw < 4 or ch < 4:
            x1, y1, x2, y2 = 0, 0, w, h
            cw, ch          = w, h

        crop_rgb = rgb[y1:y2, x1:x2]
        body_arr = cv2.resize(crop_rgb, (BODY_SIZE, BODY_SIZE))

        pose_results = self._pose_yolo.predict(
            cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR),
            verbose=False, conf=0.3)

        kps = []
        if (len(pose_results) > 0
                and pose_results[0].keypoints is not None
                and pose_results[0].keypoints.xy.numel() > 0):
            kp_xy = pose_results[0].keypoints.xy[0].cpu().numpy()
            kps   = [(float(pt[0]), float(pt[1]))
                     for pt in kp_xy if pt[0] > 0 and pt[1] > 0]

        pas_arr = build_pas_image(kps, ch, cw, out_size=BODY_SIZE)
        return (body_transform(body_arr),
                torch.from_numpy(pas_arr).unsqueeze(0))


# ─────────────────────────────────────────────────────────────────────────────
# FlatCachedCrowdEmotionDataset — loads .pt files, flat layout
# ─────────────────────────────────────────────────────────────────────────────
class FlatCachedCrowdEmotionDataset(Dataset):
    """
    Fast dataset that reads .pt cache files written by preprocess.py.

    No YOLO / InsightFace / OpenCV at __getitem__ time — just
    torch.load() + normalisation (~50–100× faster than live).

    Cache layout (flat, written by preprocess.py):
        cache_dir/
            Positive/   video_name.pt  …
            Negative/   …
            Neutral/    …

    Each .pt file contains:
        face_crops : uint8   (T, MAX_FACES, 3, 112, 112)
        face_mask  : bool    (T, MAX_FACES)
        body_crops : uint8   (T, 3, 224, 224)
        pas_images : float32 (T, 1, 224, 224)   already in [0,1]
        label      : int
        video_path : str

    Splitting is done externally (StratifiedKFold + Subset in train.py).
    """

    def __init__(self, cache_dir: str, augment: bool = False):
        """
        Args:
            cache_dir : root of the flat cache tree
                        (same value passed to preprocess.py --cache_dir)
            augment   : if True, apply random augmentation to face/body crops
                        (set True for training, False for val/test)
        """
        super().__init__()
        self.cache_root = Path(cache_dir)
        self.augment    = augment
        self.samples: list[tuple[Path, int]] = []

        for cls_name in EMOTION_CLASSES:
            cls_dir = self.cache_root / cls_name
            if not cls_dir.exists():
                raise RuntimeError(
                    f"Expected cache directory not found: {cls_dir}\n"
                    f"Run preprocess.py --root <...> --cache_dir {cache_dir} first."
                )
            label = CLASS_TO_IDX[cls_name]
            pts   = sorted(cls_dir.glob("*.pt"))
            if not pts:
                raise RuntimeError(
                    f"No .pt files found in {cls_dir}. "
                    "Re-run preprocess.py to populate the cache."
                )
            self.samples.extend((p, label) for p in pts)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        pt_path, label = self.samples[idx]
        data = torch.load(pt_path, map_location="cpu", weights_only=False)

        # face_crops: uint8 → float32 normalised
        face_u8 = data["face_crops"]           # (T, F, 3, 112, 112) uint8
        T, F, C, H, W = face_u8.shape
        face_f  = _face_normalise(
            face_u8.float().div(255.0).view(T * F, C, H, W)
        ).view(T, F, C, H, W)

        # body_crops: uint8 → float32 normalised
        body_u8 = data["body_crops"]           # (T, 3, 224, 224) uint8
        body_f  = _body_normalise(body_u8.float().div(255.0))

        # pas_images: already float32 [0,1]
        pas_f   = data["pas_images"]           # (T, 1, 224, 224)

        # Train-time augmentation — applied consistently per-video
        if self.augment:
            # Apply same horizontal flip decision to all face+body+pas crops
            # so temporal and spatial consistency is maintained.
            if torch.rand(1).item() < 0.5:
                face_f = torch.flip(face_f, dims=[-1])   # flip W dim
                body_f = torch.flip(body_f, dims=[-1])
                pas_f  = torch.flip(pas_f,  dims=[-1])

            # Per-crop colour jitter / erasing on faces (each face independently)
            face_f = face_f.view(T * F, C, H, W)
            face_f = torch.stack([_face_aug(fc) for fc in face_f])
            face_f = face_f.view(T, F, C, H, W)

            # Body augmentation (each frame independently)
            body_f = torch.stack([_body_aug(bf) for bf in body_f])

        return {
            "face_crops" : face_f,
            "face_mask"  : data["face_mask"],
            "body_crops" : body_f,
            "pas_images" : pas_f,
            "label"      : torch.tensor(label, dtype=torch.long),
            "video_path" : data.get("video_path", str(pt_path)),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Collate function — pads temporal dimension to the longest clip in the batch
# ─────────────────────────────────────────────────────────────────────────────
def collate_fn(batch: list[dict]) -> dict:
    """
    Pads all sequences in the batch to the length of the longest clip.
    Adds a 'lengths' key recording each clip's true frame count (needed
    by packed GRU and Transformer padding masks).
    """
    max_T = max(b["face_crops"].shape[0] for b in batch)

    face_crops_list, face_mask_list  = [], []
    body_crops_list, pas_images_list = [], []
    labels, video_paths, lengths     = [], [], []

    for b in batch:
        T   = b["face_crops"].shape[0]
        pad = max_T - T

        def _pad(t: torch.Tensor) -> torch.Tensor:
            if pad == 0:
                return t
            return torch.cat(
                [t, torch.zeros((pad,) + t.shape[1:], dtype=t.dtype)], dim=0)

        face_crops_list.append(_pad(b["face_crops"]))
        face_mask_list.append(_pad(b["face_mask"].float()))
        body_crops_list.append(_pad(b["body_crops"]))
        pas_images_list.append(_pad(b["pas_images"]))
        labels.append(b["label"])
        video_paths.append(b["video_path"])
        lengths.append(T)

    return {
        "face_crops" : torch.stack(face_crops_list),          # (B,T,F,3,112,112)
        "face_mask"  : torch.stack(face_mask_list).bool(),    # (B,T,F)
        "body_crops" : torch.stack(body_crops_list),          # (B,T,3,224,224)
        "pas_images" : torch.stack(pas_images_list),          # (B,T,1,224,224)
        "label"      : torch.stack(labels),                   # (B,)
        "video_path" : video_paths,
        "lengths"    : torch.tensor(lengths),                 # (B,)
    }


# ─────────────────────────────────────────────────────────────────────────────
# Backward-compat aliases  (so evaluate.py / old scripts still import cleanly)
# ─────────────────────────────────────────────────────────────────────────────
CrowdEmotionDataset       = FlatCrowdEmotionDataset
CachedCrowdEmotionDataset = FlatCachedCrowdEmotionDataset