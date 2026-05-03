import argparse
import os
import sys
import time
from typing import Optional

import cv2


MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
AGE_BUCKETS = [
	(0, 2),
	(4, 6),
	(8, 12),
	(15, 20),
	(25, 32),
	(38, 43),
	(48, 53),
	(60, 100),
]
AGE_REPRESENTATIVE = [1.0, 5.0, 10.0, 18.0, 28.0, 40.0, 50.0, 70.0]


def _abs_model_path(script_dir: str, filename: str) -> str:
	return os.path.abspath(os.path.join(script_dir, filename))


def _require_file(path: str, friendly_name: str) -> None:
	if not os.path.isfile(path):
		raise FileNotFoundError(
			f"Missing {friendly_name}: {path}\n"
			"Place the model files next to age.py, or pass custom paths via CLI arguments."
		)


def load_nets(
	face_prototxt: str,
	face_model: str,
	age_prototxt: str,
	age_model: str,
	prefer_cuda: bool,
):
	_require_file(face_prototxt, "face detector prototxt")
	_require_file(face_model, "face detector caffemodel")
	_require_file(age_prototxt, "age predictor prototxt")
	_require_file(age_model, "age predictor caffemodel")

	face_net = cv2.dnn.readNetFromCaffe(face_prototxt, face_model)
	age_net = cv2.dnn.readNetFromCaffe(age_prototxt, age_model)

	if prefer_cuda:
		try:
			face_net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
			face_net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
			age_net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
			age_net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
		except Exception:
			# Fallback to CPU if CUDA is not available.
			pass

	return face_net, age_net


def detect_faces_bboxes(face_net, frame, conf_threshold: float):
	h, w = frame.shape[:2]
	blob = cv2.dnn.blobFromImage(
		frame,
		scalefactor=1.0,
		size=(300, 300),
		mean=(104.0, 177.0, 123.0),
		swapRB=False,
		crop=False,
	)
	face_net.setInput(blob)
	detections = face_net.forward()

	boxes = []
	for i in range(detections.shape[2]):
		confidence = float(detections[0, 0, i, 2])
		if confidence < conf_threshold:
			continue

		box = detections[0, 0, i, 3:7] * [w, h, w, h]
		x1, y1, x2, y2 = box.astype(int)
		x1 = max(0, min(x1, w - 1))
		y1 = max(0, min(y1, h - 1))
		x2 = max(0, min(x2, w - 1))
		y2 = max(0, min(y2, h - 1))
		if x2 <= x1 or y2 <= y1:
			continue
		boxes.append((x1, y1, x2, y2, confidence))

	return boxes


def _to_bucket(age: float, bucket_size: int) -> str:
	if age < 0:
		return "Unknown"
	if bucket_size <= 0:
		bucket_size = 5
	start = int(age // bucket_size) * bucket_size
	start = max(0, start)
	end = start + bucket_size
	if start >= 100:
		return "100+"
	return f"{start}-{end}"


def predict_age_value(age_net, face_roi_bgr) -> Optional[float]:
	try:
		blob = cv2.dnn.blobFromImage(
			face_roi_bgr,
			scalefactor=1.0,
			size=(227, 227),
			mean=MODEL_MEAN_VALUES,
			swapRB=False,
			crop=False,
		)
		age_net.setInput(blob)
		preds = age_net.forward().flatten()
		if preds.size != len(AGE_REPRESENTATIVE):
			idx = int(preds.argmax())
			low, high = AGE_BUCKETS[idx]
			return float((low + high) / 2.0)

		estimated_age = float(sum(p * a for p, a in zip(preds, AGE_REPRESENTATIVE)))
		return estimated_age
	except Exception:
		return None


def predict_age_bucket(age_net, face_roi_bgr, bucket_size: int, age_offset: float) -> str:
	age_value = predict_age_value(age_net, face_roi_bgr)
	if age_value is None:
		return "Unknown"
	age_value = max(0.0, age_value + age_offset)
	return _to_bucket(age_value, bucket_size)


def _get_largest_face_roi(frame, boxes, padding: float):
	h, w = frame.shape[:2]
	x1, y1, x2, y2, _ = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
	pad_x = int((x2 - x1) * padding)
	pad_y = int((y2 - y1) * padding)
	rx1 = max(0, x1 - pad_x)
	ry1 = max(0, y1 - pad_y)
	rx2 = min(w - 1, x2 + pad_x)
	ry2 = min(h - 1, y2 + pad_y)
	return frame[ry1:ry2, rx1:rx2]


def calibrate_age_offset(
	face_net,
	age_net,
	calibrate_dir: str,
	known_age: float,
	conf_threshold: float,
	padding: float,
	max_images: int,
) -> float:
	if known_age < 0:
		return 0.0
	if not os.path.isdir(calibrate_dir):
		return 0.0

	extensions = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
	image_files = [
		os.path.join(calibrate_dir, name)
		for name in sorted(os.listdir(calibrate_dir))
		if name.lower().endswith(extensions)
	]
	if max_images > 0:
		image_files = image_files[:max_images]

	preds = []
	for path in image_files:
		img = cv2.imread(path)
		if img is None:
			continue
		boxes = detect_faces_bboxes(face_net, img, conf_threshold)
		if not boxes:
			continue
		roi = _get_largest_face_roi(img, boxes, padding)
		if roi.size == 0:
			continue
		age_value = predict_age_value(age_net, roi)
		if age_value is not None:
			preds.append(age_value)

	if not preds:
		return 0.0

	avg_pred = sum(preds) / len(preds)
	return known_age - avg_pred


def main() -> int:
	script_dir = os.path.dirname(os.path.abspath(__file__))

	parser = argparse.ArgumentParser(description="Live age detection (OpenCV DNN + Caffe)")
	parser.add_argument(
		"--camera",
		type=int,
		default=0,
		help="Webcam device index (default: 0)",
	)
	parser.add_argument(
		"--width",
		type=int,
		default=0,
		help="Optional capture width (0 = keep default)",
	)
	parser.add_argument(
		"--height",
		type=int,
		default=0,
		help="Optional capture height (0 = keep default)",
	)
	parser.add_argument(
		"--conf",
		type=float,
		default=0.6,
		help="Face detector confidence threshold (default: 0.6)",
	)
	parser.add_argument(
		"--padding",
		type=float,
		default=0.25,
		help="Face ROI padding ratio (default: 0.25)",
	)
	parser.add_argument(
		"--cuda",
		action="store_true",
		help="Try to use CUDA (falls back to CPU if unavailable)",
	)
	parser.add_argument(
		"--bucket-size",
		type=int,
		default=5,
		help="Age bucket size in years (default: 5)",
	)
	parser.add_argument(
		"--age-offset",
		type=float,
		default=0.0,
		help="Manual age correction offset in years (default: 0.0)",
	)
	parser.add_argument(
		"--calibrate-dir",
		default="",
		help="Folder of calibration photos for one known person",
	)
	parser.add_argument(
		"--calibrate-age",
		type=float,
		default=-1.0,
		help="Known age of the calibration person (enables auto-offset)",
	)
	parser.add_argument(
		"--calibrate-max-images",
		type=int,
		default=20,
		help="Max images to use for calibration (default: 20)",
	)

	# Default to the model filenames you specified.
	parser.add_argument(
		"--face-prototxt",
		default=_abs_model_path(script_dir, "deploy.prototxt"),
		help="Path to deploy.prototxt",
	)
	parser.add_argument(
		"--face-model",
		default=_abs_model_path(script_dir, "res10_300x300_ssd_iter_140000.caffemodel"),
		help="Path to res10_300x300_ssd_iter_140000.caffemodel",
	)
	parser.add_argument(
		"--age-prototxt",
		default=_abs_model_path(script_dir, "age_deploy.prototxt"),
		help="Path to age_deploy.prototxt",
	)
	parser.add_argument(
		"--age-model",
		default=_abs_model_path(script_dir, "age_net.caffemodel"),
		help="Path to age_net.caffemodel",
	)

	args = parser.parse_args()

	try:
		face_net, age_net = load_nets(
			face_prototxt=args.face_prototxt,
			face_model=args.face_model,
			age_prototxt=args.age_prototxt,
			age_model=args.age_model,
			prefer_cuda=args.cuda,
		)
	except FileNotFoundError as e:
		print(str(e), file=sys.stderr)
		return 2

	if args.calibrate_dir and args.calibrate_age >= 0:
		auto_offset = calibrate_age_offset(
			face_net=face_net,
			age_net=age_net,
			calibrate_dir=args.calibrate_dir,
			known_age=args.calibrate_age,
			conf_threshold=args.conf,
			padding=args.padding,
			max_images=args.calibrate_max_images,
		)
		args.age_offset += auto_offset
		print(
			f"Calibration offset applied: {auto_offset:+.2f} years | total offset: {args.age_offset:+.2f}"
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

	window_name = "Age Detection (press Q to quit)"

	prev_time = time.time()
	fps = 0.0

	while True:
		ok, frame = cap.read()
		if not ok or frame is None:
			break

		boxes = detect_faces_bboxes(face_net, frame, args.conf)
		h, w = frame.shape[:2]

		for (x1, y1, x2, y2, confidence) in boxes:
			# Expand ROI a bit for better age estimation.
			pad_x = int((x2 - x1) * args.padding)
			pad_y = int((y2 - y1) * args.padding)
			rx1 = max(0, x1 - pad_x)
			ry1 = max(0, y1 - pad_y)
			rx2 = min(w - 1, x2 + pad_x)
			ry2 = min(h - 1, y2 + pad_y)

			face_roi = frame[ry1:ry2, rx1:rx2]
			if face_roi.size == 0:
				continue

			age_label = predict_age_bucket(
				age_net=age_net,
				face_roi_bgr=face_roi,
				bucket_size=args.bucket_size,
				age_offset=args.age_offset,
			)
			label = f"Age: {age_label}"

			cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
			# Label background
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

		# FPS overlay
		now = time.time()
		dt = now - prev_time
		if dt > 0:
			fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)
		prev_time = now
		cv2.putText(
			frame,
			f"FPS: {fps:.1f}  Faces: {len(boxes)}",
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

# capture mage -> detect face -> crop face -> agenet detect age -> display
