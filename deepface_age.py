import argparse
import math
import os
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2

def _import_deepface():
	"""Import DeepFace lazily.

	DeepFace triggers heavy ML imports (TensorFlow) and model downloads; we keep it
	out of module import time so `--help` stays fast and quiet.
	"""
	try:
		from deepface import DeepFace  # type: ignore
		return DeepFace, None
	except Exception as e:  # pragma: no cover
		return None, e


@dataclass
class FaceAge:
	box: Tuple[int, int, int, int]  # x1, y1, x2, y2
	age: float


def _clamp(v: int, lo: int, hi: int) -> int:
	return max(lo, min(v, hi))


def _normalize_results(raw: Any) -> List[Dict[str, Any]]:
	if raw is None:
		return []
	if isinstance(raw, dict):
		return [raw]
	if isinstance(raw, list):
		return [r for r in raw if isinstance(r, dict)]
	return []


def _extract_face_ages(results: List[Dict[str, Any]], frame_shape) -> List[FaceAge]:
	h, w = frame_shape[:2]
	faces: List[FaceAge] = []
	for r in results:
		region = r.get("region") or {}
		x = int(region.get("x", 0) or 0)
		y = int(region.get("y", 0) or 0)
		rw = int(region.get("w", 0) or 0)
		rh = int(region.get("h", 0) or 0)
		age = r.get("age")
		if age is None:
			continue

		x1 = _clamp(x, 0, w - 1)
		y1 = _clamp(y, 0, h - 1)
		x2 = _clamp(x + max(0, rw), 0, w - 1)
		y2 = _clamp(y + max(0, rh), 0, h - 1)
		if x2 <= x1 or y2 <= y1:
			continue
		faces.append(FaceAge(box=(x1, y1, x2, y2), age=float(age)))
	return faces


class Analyzer:
	def __init__(self, deepface, detector_backend: str, enforce_detection: bool):
		self._deepface = deepface
		self._detector_backend = detector_backend
		self._enforce_detection = enforce_detection
		self._lock = threading.Lock()
		self._busy = False
		self._last_error: Optional[str] = None
		self._faces: List[FaceAge] = []

	@property
	def deepface(self):
		return self._deepface

	@property
	def detector_backend(self) -> str:
		return self._detector_backend

	def snapshot(self) -> Tuple[List[FaceAge], Optional[str], bool]:
		with self._lock:
			return list(self._faces), self._last_error, self._busy

	def submit(self, frame_bgr) -> bool:
		with self._lock:
			if self._busy:
				return False
			self._busy = True

		thread = threading.Thread(target=self._run, args=(frame_bgr.copy(),), daemon=True)
		thread.start()
		return True

	def _run(self, frame_bgr) -> None:
		try:
			raw = self._deepface.analyze(
				img_path=frame_bgr,
				actions=["age"],
				detector_backend=self._detector_backend,
				enforce_detection=self._enforce_detection,
			)
			results = _normalize_results(raw)
			faces = _extract_face_ages(results, frame_bgr.shape)
			with self._lock:
				self._faces = faces
				self._last_error = None
		except Exception as e:
			msg = str(e)
			# DeepFace caches weights under ~/.deepface/weights. If a download is
			# interrupted, the h5 file can become corrupt and raise h5py signature
			# errors. Provide a targeted fix hint.
			if "age_model_weights.h5" in msg and (
				"file signature not found" in msg
				or "interruption during the download" in msg
				or "allow DeepFace to download it again" in msg
			):
				weights_path = os.path.join(os.path.expanduser("~"), ".deepface", "weights", "age_model_weights.h5")
				msg = (
					"Age weights look corrupted. Delete cached file and rerun: "
					+ weights_path
				)
			with self._lock:
				self._last_error = msg
		finally:
			with self._lock:
				self._busy = False


def _pick_largest_face(faces: List[FaceAge]) -> Optional[FaceAge]:
	if not faces:
		return None
	return max(faces, key=lambda f: (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]))


def calibrate_age_offset(
	deepface,
	calibrate_dir: str,
	known_age: float,
	max_images: int,
	detector_backend: str,
) -> Tuple[float, int]:
	"""Estimate an additive offset so calibration photos average to known_age."""
	if known_age < 0:
		return 0.0, 0
	if not calibrate_dir or not os.path.isdir(calibrate_dir):
		return 0.0, 0

	extensions = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
	image_files = [
		os.path.join(calibrate_dir, name)
		for name in sorted(os.listdir(calibrate_dir))
		if name.lower().endswith(extensions)
	]
	if max_images > 0:
		image_files = image_files[:max_images]

	ages: List[float] = []
	for path in image_files:
		img = cv2.imread(path)
		if img is None:
			continue
		try:
			raw = deepface.analyze(
				img_path=img,
				actions=["age"],
				detector_backend=detector_backend,
				enforce_detection=False,
			)
			results = _normalize_results(raw)
			faces = _extract_face_ages(results, img.shape)
			largest = _pick_largest_face(faces)
			if largest is None:
				continue
			ages.append(float(largest.age))
		except Exception:
			continue

	if not ages:
		return 0.0, 0

	avg = sum(ages) / len(ages)
	return float(known_age - avg), len(ages)


def warp_age_sigmoid(
	age: float,
	*,
	pivot: float,
	steepness: float,
	low_strength: float,
	high_strength: float,
) -> float:
	"""Smoothly warp age around a pivot using a sigmoid.

	- If age < pivot: multiplies age by a factor down to (1 - low_strength)
	- If age > pivot: multiplies age by a factor up to (1 + high_strength)

	The transition is smooth (sigmoid-shaped) around the pivot.
	"""
	if age <= 0:
		return 0.0
	if steepness <= 0:
		steepness = 0.15
	low_strength = max(0.0, min(float(low_strength), 0.95))
	high_strength = max(0.0, min(float(high_strength), 0.95))

	delta = float(age) - float(pivot)
	x = steepness * delta
	# Numerically-stable sigmoid-ish clamp to avoid overflow.
	if x > 60:
		sig = 1.0
	elif x < -60:
		sig = 0.0
	else:
		sig = 1.0 / (1.0 + math.exp(-x))

	# Map sigmoid output from [0, 1] -> [-1, 1]
	t = 2.0 * sig - 1.0
	if t < 0:
		factor = 1.0 + t * low_strength
	else:
		factor = 1.0 + t * high_strength
	return max(0.0, float(age) * factor)


def main() -> int:
	parser = argparse.ArgumentParser(description="Live age estimation using DeepFace")
	parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
	parser.add_argument("--width", type=int, default=0, help="Optional capture width (0 = default)")
	parser.add_argument("--height", type=int, default=0, help="Optional capture height (0 = default)")
	parser.add_argument(
		"--detector",
		type=str,
		default="opencv",
		help="DeepFace detector backend (default: opencv)",
	)
	parser.add_argument(
		"--enforce-detection",
		action="store_true",
		help="Fail if no face is detected (default: off)",
	)
	parser.add_argument(
		"--interval",
		type=float,
		default=0.7,
		help="Seconds between DeepFace analyses (default: 0.7)",
	)
	parser.add_argument(
		"--calibrate-dir",
		type=str,
		default="ng",
		help="Folder of calibration photos (default: ng)",
	)
	parser.add_argument(
		"--calibrate-age",
		type=float,
		default=55.0,
		help="Known age for calibration photos (default: 55)",
	)
	parser.add_argument(
		"--calibrate-max-images",
		type=int,
		default=20,
		help="Max images to use for calibration (default: 20)",
	)
	parser.add_argument(
		"--age-offset",
		type=float,
		default=0.0,
		help="Manual additive age offset in years (default: 0)",
	)
	parser.add_argument(
		"--warp",
		action="store_true",
		help="Enable sigmoid-style age warping around a pivot (default: off)",
	)
	parser.add_argument(
		"--warp-pivot",
		type=float,
		default=49.0,
		help="Pivot age for warping (default: 49)",
	)
	parser.add_argument(
		"--warp-steepness",
		type=float,
		default=0.18,
		help="Sigmoid steepness (higher = sharper transition) (default: 0.18)",
	)
	parser.add_argument(
		"--warp-low",
		type=float,
		default=0.35,
		help="Max reduction strength below pivot (0..0.95) (default: 0.35)",
	)
	parser.add_argument(
		"--warp-high",
		type=float,
		default=0.12,
		help="Max increase strength above pivot (0..0.95) (default: 0.12)",
	)
	args = parser.parse_args()

	DeepFace, deepface_err = _import_deepface()
	if DeepFace is None:
		print(
			"DeepFace is not installed (or failed to import).\n"
			"Install dependencies with:\n\n"
			"  pip install deepface opencv-python\n\n"
			f"Import error: {deepface_err}",
			file=sys.stderr,
		)
		return 2

	# Reduce noisy TF logs if TensorFlow is used by DeepFace.
	os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

	auto_offset, used = calibrate_age_offset(
		deepface=DeepFace,
		calibrate_dir=args.calibrate_dir,
		known_age=args.calibrate_age,
		max_images=args.calibrate_max_images,
		detector_backend=args.detector,
	)
	if used > 0:
		args.age_offset += auto_offset
		print(
			f"Calibration applied using {used} image(s): auto_offset={auto_offset:+.2f} | total_offset={args.age_offset:+.2f}"
		)

	cap = cv2.VideoCapture(args.camera)
	if not cap.isOpened():
		print(
			f"Could not open camera index {args.camera}. Try --camera 1 (or another index).",
			file=sys.stderr,
		)
		return 3

	if args.width > 0:
		cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
	if args.height > 0:
		cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

	analyzer = Analyzer(DeepFace, detector_backend=args.detector, enforce_detection=args.enforce_detection)
	window_name = "DeepFace Age (press Q to quit)"

	last_submit = 0.0
	prev_time = time.time()
	fps = 0.0

	while True:
		ok, frame = cap.read()
		if not ok or frame is None:
			break

		now = time.time()
		if args.interval <= 0:
			args.interval = 0.7
		if now - last_submit >= args.interval:
			if analyzer.submit(frame):
				last_submit = now

		faces, last_error, busy = analyzer.snapshot()
		h, w = frame.shape[:2]

		for item in faces:
			x1, y1, x2, y2 = item.box
			x1 = _clamp(x1, 0, w - 1)
			y1 = _clamp(y1, 0, h - 1)
			x2 = _clamp(x2, 0, w - 1)
			y2 = _clamp(y2, 0, h - 1)
			if x2 <= x1 or y2 <= y1:
				continue

			age_adj = max(0.0, float(item.age) + float(args.age_offset))
			age_final = (
				warp_age_sigmoid(
					age_adj,
					pivot=float(args.warp_pivot),
					steepness=float(args.warp_steepness),
					low_strength=float(args.warp_low),
					high_strength=float(args.warp_high),
				)
				if args.warp
				else age_adj
			)
			label = f"Age: {age_final:.0f}"
			cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
			(tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
			ty = max(0, y1 - th - baseline - 6)
			cv2.rectangle(frame, (x1, ty), (x1 + tw + 8, ty + th + baseline + 6), (0, 255, 0), -1)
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

		dt = now - prev_time
		if dt > 0:
			fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)
		prev_time = now

		status = "Analyzing..." if busy else "Idle"
		warp_tag = "Warp:on" if args.warp else "Warp:off"
		top = f"FPS: {fps:.1f}  Faces: {len(faces)}  {status}  Offset: {args.age_offset:+.1f}  {warp_tag}"
		cv2.putText(
			frame,
			top,
			(10, 25),
			cv2.FONT_HERSHEY_SIMPLEX,
			0.7,
			(255, 255, 255),
			2,
			cv2.LINE_AA,
		)
		if last_error:
			cv2.putText(
				frame,
				f"DeepFace error: {last_error[:60]}",
				(10, 50),
				cv2.FONT_HERSHEY_SIMPLEX,
				0.55,
				(0, 0, 255),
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
