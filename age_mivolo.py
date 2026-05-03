import argparse
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Deque, Dict, Optional, Tuple

import cv2


AgeGender = Tuple[Optional[float], Optional[str]]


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MiVOLO webcam age bucketing with temporal stabilization"
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--width", type=int, default=0, help="Capture width (0 keeps default)")
    parser.add_argument("--height", type=int, default=0, help="Capture height (0 keeps default)")

    parser.add_argument(
        "--detector-weights",
        type=str,
        required=True,
        help="Path to MiVOLO detector weights (e.g., yolov8x_person_face.pt)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to MiVOLO checkpoint (.pth.tar)",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="",
        help='Inference device, e.g. "cuda:0" or "cpu" (default: auto)',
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
        help="Manual age correction in years (default: 0.0)",
    )
    parser.add_argument(
        "--history-size",
        type=int,
        default=30,
        help="Tracked history length per object (default: 30)",
    )
    parser.add_argument(
        "--track-min-samples",
        type=int,
        default=8,
        help="Minimum samples for robust tracked aggregation (default: 8)",
    )
    parser.add_argument(
        "--with-persons",
        action="store_true",
        help="Use person+face mode if supported by checkpoint",
    )
    parser.add_argument(
        "--disable-faces",
        action="store_true",
        help="Use only person crops if supported by checkpoint",
    )
    parser.add_argument(
        "--det-conf",
        type=float,
        default=0.4,
        help="Detector confidence threshold (default: 0.4)",
    )
    parser.add_argument(
        "--det-iou",
        type=float,
        default=0.7,
        help="Detector NMS IoU threshold (default: 0.7)",
    )
    return parser.parse_args()


def load_models(args: argparse.Namespace):
    try:
        import torch  # type: ignore[import-not-found]
        from mivolo.model.mi_volo import MiVOLO  # type: ignore[import-not-found]
        from mivolo.model.yolo_detector import Detector  # type: ignore[import-not-found]
        # Torch 2.6+ defaults to weights_only=True, which can break Ultralytics .pt loading.
        # We trust the provided model files and restore legacy behavior for compatibility.
        try:
            from ultralytics.nn.tasks import DetectionModel  # type: ignore[import-not-found]
            torch.serialization.add_safe_globals([DetectionModel])
        except Exception:
            pass

        _orig_torch_load = torch.load

        def _torch_load_compat(*load_args, **load_kwargs):
            load_kwargs.setdefault("weights_only", False)
            return _orig_torch_load(*load_args, **load_kwargs)

        torch.load = _torch_load_compat
    except Exception as exc:
        raise RuntimeError(
            "MiVOLO dependencies are missing. Use Python 3.10 or 3.11 and install MiVOLO from source:\n"
            "  pip install torch torchvision ultralytics timm\n"
            "  pip install git+https://github.com/WildChlamydia/MiVOLO.git"
        ) from exc

    detector_weights = Path(args.detector_weights)
    checkpoint = Path(args.checkpoint)
    if not detector_weights.is_file():
        raise FileNotFoundError(f"Missing detector weights: {detector_weights}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing MiVOLO checkpoint: {checkpoint}")

    if args.device:
        device = args.device
    else:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    if str(device).lower().startswith("cuda") and not torch.cuda.is_available():
        print("Requested CUDA, but CUDA is unavailable in this PyTorch build. Falling back to CPU.")
        device = "cpu"

    detector = Detector(
        weights=str(detector_weights),
        device=device,
        half=True,
        verbose=False,
        conf_thresh=args.det_conf,
        iou_thresh=args.det_iou,
    )

    age_gender_model = MiVOLO(
        ckpt_path=str(checkpoint),
        device=device,
        half=True,
        use_persons=args.with_persons,
        disable_faces=args.disable_faces,
        verbose=False,
    )

    return detector, age_gender_model


def main() -> int:
    args = parse_args()

    if args.bucket_size <= 0:
        print("--bucket-size must be > 0", file=sys.stderr)
        return 2
    if args.history_size <= 0:
        print("--history-size must be > 0", file=sys.stderr)
        return 2

    try:
        detector, age_gender_model = load_models(args)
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

    tracked_history: Dict[int, Deque[AgeGender]] = defaultdict(lambda: deque(maxlen=args.history_size))

    window_name = "MiVOLO Age Buckets (press Q to quit)"
    prev_time = time.time()
    fps = 0.0

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        detected = detector.track(frame)
        age_gender_model.predict(frame, detected)

        cur_persons, cur_faces = detected.get_results_for_tracking()
        for guid, data in cur_persons.items():
            if None not in data:
                tracked_history[guid].append(data)
        for guid, data in cur_faces.items():
            if None not in data:
                tracked_history[guid].append(data)

        # Let MiVOLO aggregate age/gender from track history to reduce flicker.
        detected.set_tracked_age_gender(tracked_history)

        names = detected.yolo_results.names
        boxes = detected.yolo_results.boxes

        for ind, det in enumerate(boxes):
            cls_name = names[int(det.cls)]
            if cls_name != "face":
                continue

            age = detected.ages[ind]
            if age is None:
                continue

            age = max(0.0, float(age) + args.age_offset)
            bucket = to_bucket(age, args.bucket_size)

            x1, y1, x2, y2 = [int(v) for v in det.xyxy.squeeze().tolist()]
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = max(0, x2)
            y2 = max(0, y2)

            gender = detected.genders[ind]
            gender_short = "" if gender is None else (" F" if gender == "female" else " M")
            label = f"Age: {bucket}{gender_short}"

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
            f"FPS: {fps:.1f}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow(window_name, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
