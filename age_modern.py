import argparse
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


BBox = Tuple[int, int, int, int]


@dataclass
class Track:
    bbox: BBox
    age_ema: float
    last_seen: int
    hits: int


def to_bucket(age_value: float, bucket_size: int) -> str:
    if age_value < 0:
        return "Unknown"
    if bucket_size <= 0:
        bucket_size = 5
    start = int(age_value // bucket_size) * bucket_size
    start = max(0, start)
    end = start + bucket_size
    if start >= 100:
        return "100+"
    return f"{start}-{end}"


def clip_bbox(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> BBox:
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w - 1))
    y2 = max(0, min(y2, h - 1))
    return (x1, y1, x2, y2)


def bbox_iou(a: BBox, b: BBox) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter

    if union <= 0:
        return 0.0
    return inter / union


def choose_providers(prefer_cuda: bool) -> List[str]:
    if prefer_cuda:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def load_face_app(model_name: str, prefer_cuda: bool, det_size: int):
    try:
        from insightface.app import FaceAnalysis
    except Exception as exc:
        raise RuntimeError(
            "InsightFace is not installed. Install with: pip install insightface onnxruntime"
        ) from exc

    providers = choose_providers(prefer_cuda)
    app = FaceAnalysis(name=model_name, providers=providers)

    # ctx_id=0 uses GPU when CUDA provider is available, otherwise CPU.
    app.prepare(ctx_id=0, det_size=(det_size, det_size))
    return app


def detect_faces_with_age(app, frame: np.ndarray, det_conf: float) -> List[Tuple[BBox, float]]:
    h, w = frame.shape[:2]
    faces = app.get(frame)

    out: List[Tuple[BBox, float]] = []
    for face in faces:
        score = float(getattr(face, "det_score", 1.0))
        if score < det_conf:
            continue

        if not hasattr(face, "bbox") or not hasattr(face, "age"):
            continue

        bx1, by1, bx2, by2 = face.bbox.astype(int).tolist()
        x1, y1, x2, y2 = clip_bbox(bx1, by1, bx2, by2, w, h)
        if x2 <= x1 or y2 <= y1:
            continue

        age_value = float(face.age)
        if age_value <= 0:
            continue

        out.append(((x1, y1, x2, y2), age_value))

    return out


def match_tracks(
    tracks: Dict[int, Track],
    detections: List[Tuple[BBox, float]],
    frame_index: int,
    smooth_alpha: float,
    max_age_jump: float,
    iou_thresh: float,
    max_missed: int,
) -> Dict[int, Tuple[BBox, float]]:
    assigned: Dict[int, Tuple[BBox, float]] = {}

    active_ids = [tid for tid, tr in tracks.items() if frame_index - tr.last_seen <= max_missed]

    used_det = set()

    for tid in active_ids:
        tr = tracks[tid]
        best_iou = 0.0
        best_j = -1
        for j, (bbox, _age) in enumerate(detections):
            if j in used_det:
                continue
            iou = bbox_iou(tr.bbox, bbox)
            if iou > best_iou:
                best_iou = iou
                best_j = j

        if best_j >= 0 and best_iou >= iou_thresh:
            bbox, raw_age = detections[best_j]
            used_det.add(best_j)

            # Damp sudden jumps before EMA update to reduce flicker.
            limited_age = raw_age
            if abs(limited_age - tr.age_ema) > max_age_jump:
                if limited_age > tr.age_ema:
                    limited_age = tr.age_ema + max_age_jump
                else:
                    limited_age = tr.age_ema - max_age_jump

            new_age = (smooth_alpha * tr.age_ema) + ((1.0 - smooth_alpha) * limited_age)
            tr.bbox = bbox
            tr.age_ema = new_age
            tr.last_seen = frame_index
            tr.hits += 1
            assigned[tid] = (bbox, new_age)

    next_id = (max(tracks.keys()) + 1) if tracks else 1
    for j, (bbox, raw_age) in enumerate(detections):
        if j in used_det:
            continue
        tracks[next_id] = Track(
            bbox=bbox,
            age_ema=raw_age,
            last_seen=frame_index,
            hits=1,
        )
        assigned[next_id] = (bbox, raw_age)
        next_id += 1

    stale = [tid for tid, tr in tracks.items() if frame_index - tr.last_seen > max_missed]
    for tid in stale:
        del tracks[tid]

    return assigned


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Modern age bucketing with InsightFace + temporal smoothing"
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--width", type=int, default=0, help="Capture width (0 keeps default)")
    parser.add_argument("--height", type=int, default=0, help="Capture height (0 keeps default)")
    parser.add_argument(
        "--cuda",
        action="store_true",
        help="Prefer CUDAExecutionProvider for ONNXRuntime",
    )
    parser.add_argument(
        "--model-name",
        default="buffalo_l",
        help="InsightFace model pack (default: buffalo_l)",
    )
    parser.add_argument(
        "--det-size",
        type=int,
        default=640,
        help="Detection input size for InsightFace (default: 640)",
    )
    parser.add_argument(
        "--det-conf",
        type=float,
        default=0.55,
        help="Face detection confidence threshold (default: 0.55)",
    )
    parser.add_argument(
        "--bucket-size",
        type=int,
        default=5,
        help="Age bucket width in years (default: 5)",
    )
    parser.add_argument(
        "--age-offset",
        type=float,
        default=0.0,
        help="Manual correction offset in years (default: 0.0)",
    )
    parser.add_argument(
        "--smooth-alpha",
        type=float,
        default=0.85,
        help="EMA smoothing alpha in [0,1), higher is smoother (default: 0.85)",
    )
    parser.add_argument(
        "--max-age-jump",
        type=float,
        default=4.0,
        help="Maximum raw age jump allowed per frame before smoothing (default: 4.0)",
    )
    parser.add_argument(
        "--iou-thresh",
        type=float,
        default=0.3,
        help="IoU threshold for track matching (default: 0.3)",
    )
    parser.add_argument(
        "--max-missed",
        type=int,
        default=10,
        help="Keep tracks this many missed frames (default: 10)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.bucket_size <= 0:
        print("bucket-size must be > 0", file=sys.stderr)
        return 2
    if not (0.0 <= args.smooth_alpha < 1.0):
        print("smooth-alpha must be in [0, 1)", file=sys.stderr)
        return 2
    if args.det_size < 160:
        print("det-size should be >= 160", file=sys.stderr)
        return 2

    try:
        app = load_face_app(args.model_name, args.cuda, args.det_size)
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 3

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(
            f"Could not open camera index {args.camera}. Try --camera 1 (or another index).",
            file=sys.stderr,
        )
        return 4

    if args.width > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    tracks: Dict[int, Track] = {}
    frame_index = 0
    prev_time = time.time()
    fps = 0.0

    win = "Age Detection Modern (press Q to quit)"

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        frame_index += 1
        detections = detect_faces_with_age(app, frame, args.det_conf)

        assigned = match_tracks(
            tracks=tracks,
            detections=detections,
            frame_index=frame_index,
            smooth_alpha=args.smooth_alpha,
            max_age_jump=args.max_age_jump,
            iou_thresh=args.iou_thresh,
            max_missed=args.max_missed,
        )

        for _tid, (bbox, age_value) in assigned.items():
            x1, y1, x2, y2 = bbox
            age_corr = max(0.0, age_value + args.age_offset)
            bucket = to_bucket(age_corr, args.bucket_size)
            label = f"Age: {bucket}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 230, 40), 2)
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            ty = max(0, y1 - th - baseline - 6)
            cv2.rectangle(frame, (x1, ty), (x1 + tw + 8, ty + th + baseline + 6), (40, 230, 40), -1)
            cv2.putText(
                frame,
                label,
                (x1 + 4, ty + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )

        now = time.time()
        dt = now - prev_time
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)
        prev_time = now

        cv2.putText(
            frame,
            f"FPS: {fps:.1f} Faces: {len(assigned)}",
            (10, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow(win, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
