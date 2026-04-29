"""
preprocess.py — Run once to cache all preprocessing to disk.

Flat dataset layout (no pre-existing train/test split):
    root/
        Positive/   *.mp4 | *.avi | *.mov …
        Negative/
        Neutral/

What gets saved:
    cache_dir/
        Positive/
            video_name.pt   ← dict with face_crops, face_mask,
        Negative/                body_crops, pas_images, label
        Neutral/

Each .pt file contains:
    {
      "face_crops" : uint8 tensor  (T, MAX_FACES, 3, 112, 112)
      "face_mask"  : bool  tensor  (T, MAX_FACES)
      "body_crops" : uint8 tensor  (T, 3, 224, 224)
      "pas_images" : float32 tensor(T, 1, 224, 224)   ← already in [0,1]
      "label"      : int
      "video_path" : str
    }

Normalisation (mean/std) is applied at training time by FlatCachedCrowdEmotionDataset,
so augmentations can still be added later without re-running this script.

Usage:
    python preprocess.py --root /path/to/dataset --cache_dir /path/to/cache
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from dataset import (
    FlatCrowdEmotionDataset,
    EMOTION_CLASSES, CLASS_TO_IDX,
    FACE_SIZE, BODY_SIZE, MAX_FRAMES, MAX_FACES, FPS_SAMPLE,
    VIDEO_EXTS,
    align_face_5pt, build_pas_image,
    _YOLO_AVAILABLE, _INSIGHTFACE_AVAILABLE,
)

try:
    from ultralytics import YOLO as _YOLO
    _YOLO_AVAILABLE = True
except ImportError:
    _YOLO = None
    _YOLO_AVAILABLE = False

try:
    from insightface.app import FaceAnalysis
    _INSIGHTFACE_AVAILABLE = True
except ImportError:
    FaceAnalysis = None
    _INSIGHTFACE_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────────────────
# Preprocessor — loads detectors once, processes one video at a time
# ─────────────────────────────────────────────────────────────────────────────
class Preprocessor:
    """
    Holds all three detectors and exposes process_video().
    Created once per process so models are loaded only once.
    """

    def __init__(self,
                 det_model:  str = "yolov8n.pt",
                 pose_model: str = "yolov8n-pose.pt",
                 fps:        int = FPS_SAMPLE,
                 max_frames: int = MAX_FRAMES,
                 max_faces:  int = MAX_FACES):

        self.fps        = fps
        self.max_frames = max_frames
        self.max_faces  = max_faces

        if not _YOLO_AVAILABLE or _YOLO is None:
            raise RuntimeError("ultralytics is not installed. Run: pip install ultralytics")

        if not _INSIGHTFACE_AVAILABLE or FaceAnalysis is None:
            raise RuntimeError("insightface is not installed. Run: pip install insightface onnxruntime")

        print("  Loading YOLOv8 detector …")
        self.det_yolo = _YOLO(det_model)

        print("  Loading YOLOv8-pose …")
        self.pose_yolo = _YOLO(pose_model)

        print("  Loading InsightFace …")
        app = FaceAnalysis(
            name="buffalo_sc",
            allowed_modules=["detection"],
            providers=["CPUExecutionProvider"],
        )
        app.prepare(ctx_id=-1, det_size=(640, 640))
        self.face_app = app
        print("  All detectors ready.\n")

    # ── Public API ────────────────────────────────────────────────────────────
    def process_video(self, video_path: Path, label: int) -> dict:
        """
        Full preprocessing pipeline for one video.

        face_crops and body_crops are stored as uint8 (~4× smaller than
        float32). FlatCachedCrowdEmotionDataset converts + normalises on load.
        """
        frames = self._sample_frames(video_path)
        T      = len(frames)

        face_crops = torch.zeros(T, self.max_faces, 3,
                                 FACE_SIZE, FACE_SIZE, dtype=torch.uint8)
        face_mask  = torch.zeros(T, self.max_faces, dtype=torch.bool)
        body_crops = torch.zeros(T, 3, BODY_SIZE, BODY_SIZE, dtype=torch.uint8)
        pas_images = torch.zeros(T, 1, BODY_SIZE, BODY_SIZE, dtype=torch.float32)

        for t, frame_bgr in enumerate(frames):
            fc, fm = self._process_faces(frame_bgr)
            bc, pi = self._process_body(frame_bgr)

            n = min(fc.shape[0], self.max_faces)
            face_crops[t, :n] = fc[:n]
            face_mask[t,  :n] = fm[:n]
            body_crops[t]     = bc
            pas_images[t]     = pi

        return {
            "face_crops" : face_crops,   # uint8  (T, F, 3, 112, 112)
            "face_mask"  : face_mask,    # bool   (T, F)
            "body_crops" : body_crops,   # uint8  (T, 3, 224, 224)
            "pas_images" : pas_images,   # float32(T, 1, 224, 224)
            "label"      : label,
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

    # ── Face processing ───────────────────────────────────────────────────────
    def _process_faces(self, frame_bgr: np.ndarray
                       ) -> tuple[torch.Tensor, torch.Tensor]:
        faces        = self.face_app.get(frame_bgr)
        crops, masks = [], []

        for face in faces[:self.max_faces]:
            kps = face.kps
            if kps is None:
                continue
            aligned_bgr = align_face_5pt(frame_bgr, kps)
            aligned_rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
            crops.append(torch.from_numpy(aligned_rgb).permute(2, 0, 1))
            masks.append(True)

        if not crops:
            resized = cv2.resize(
                cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB),
                (FACE_SIZE, FACE_SIZE))
            crops.append(torch.from_numpy(resized).permute(2, 0, 1))
            masks.append(False)

        return torch.stack(crops), torch.tensor(masks, dtype=torch.bool)

    # ── Body processing ───────────────────────────────────────────────────────
    def _process_body(self, frame_bgr: np.ndarray
                      ) -> tuple[torch.Tensor, torch.Tensor]:
        h, w = frame_bgr.shape[:2]
        rgb  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        det_results = self.det_yolo.predict(
            frame_bgr, classes=[0], verbose=False, conf=0.4)
        boxes = (det_results[0].boxes.xyxy.cpu().numpy()
                 if len(det_results) > 0 else [])

        if len(boxes) == 0:
            body_arr = cv2.resize(rgb, (BODY_SIZE, BODY_SIZE))
            pas_arr  = np.zeros((BODY_SIZE, BODY_SIZE), dtype=np.float32)
            body_t   = torch.from_numpy(body_arr).permute(2, 0, 1)
            pas_t    = torch.from_numpy(pas_arr).unsqueeze(0)
            return body_t, pas_t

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

        pose_results = self.pose_yolo.predict(
            cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR),
            verbose=False, conf=0.3)

        kps = []
        if (len(pose_results) > 0
                and pose_results[0].keypoints is not None
                and pose_results[0].keypoints.xy.numel() > 0):
            kp_xy = pose_results[0].keypoints.xy[0].cpu().numpy()
            kps   = [(float(p[0]), float(p[1]))
                     for p in kp_xy if p[0] > 0 and p[1] > 0]

        pas_arr = build_pas_image(kps, ch, cw, out_size=BODY_SIZE)
        body_t  = torch.from_numpy(body_arr).permute(2, 0, 1)   # uint8
        pas_t   = torch.from_numpy(pas_arr).unsqueeze(0)         # float32
        return body_t, pas_t


# ─────────────────────────────────────────────────────────────────────────────
# Main — iterate class folders, save one .pt per video
# ─────────────────────────────────────────────────────────────────────────────
def run(args: argparse.Namespace):
    if not (_YOLO_AVAILABLE and _INSIGHTFACE_AVAILABLE):
        raise RuntimeError(
            "ultralytics and insightface must both be installed to run preprocessing.")

    root = Path(args.root)
    cache_dir = Path(args.cache_dir)

    # Validate source layout up-front
    for cls_name in EMOTION_CLASSES:
        src = root / cls_name
        if not src.exists():
            raise RuntimeError(
                f"Expected class folder not found: {src}\n"
                f"root must contain: {EMOTION_CLASSES}"
            )

    preprocessor = Preprocessor(
        det_model  = args.det_model,
        pose_model = args.pose_model,
        fps        = args.fps,
        max_frames = args.max_frames,
        max_faces  = args.max_faces,
    )

    total_saved   = 0
    total_skipped = 0
    t_start       = time.time()

    print(f"\n{'='*55}")
    print(f"  Preprocessing: {root}")
    print(f"  Cache target : {cache_dir}")
    print(f"{'='*55}")

    for cls_name in EMOTION_CLASSES:
        src_dir = root / cls_name
        dst_dir = cache_dir / cls_name
        dst_dir.mkdir(parents=True, exist_ok=True)

        label     = CLASS_TO_IDX[cls_name]
        vid_paths = sorted(p for p in src_dir.iterdir()
                           if p.suffix.lower() in VIDEO_EXTS)

        print(f"\n  {cls_name}  ({len(vid_paths)} videos)")

        for vp in tqdm(vid_paths, desc=f"    {cls_name}", unit="video"):
            out_path = dst_dir / (vp.stem + ".pt")

            if out_path.exists() and not args.overwrite:
                total_skipped += 1
                continue

            try:
                data = preprocessor.process_video(vp, label)
                torch.save(data, out_path)
                total_saved += 1
            except Exception as e:
                print(f"\n  [ERROR] {vp.name}: {e}")

    elapsed = time.time() - t_start
    print(f"\n{'='*55}")
    print(f"  Preprocessing complete in {elapsed/60:.1f} min")
    print(f"  Saved   : {total_saved} files")
    print(f"  Skipped : {total_skipped} (already cached)")
    print(f"  Cache   : {cache_dir}")
    print(f"{'='*55}\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Preprocess flat video dataset and save to disk cache.")
    p.add_argument("--root",  type=str, required=True,
                   help="Root folder containing Positive/, Negative/, Neutral/")
    p.add_argument("--cache_dir",  type=str, required=True,
                   help="Where to write .pt cache files (same flat layout).")
    p.add_argument("--det_model",  type=str, default="yolov8n.pt")
    p.add_argument("--pose_model", type=str, default="yolov8n-pose.pt")
    p.add_argument("--fps",        type=int, default=FPS_SAMPLE)
    p.add_argument("--max_frames", type=int, default=MAX_FRAMES)
    p.add_argument("--max_faces",  type=int, default=MAX_FACES)
    p.add_argument("--overwrite",  action="store_true",
                   help="Re-process and overwrite existing cache files.")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())