import argparse
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2

import deepface_age as impl


# Reduce noisy TF logs if TensorFlow is used by DeepFace.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


@dataclass(frozen=True)
class Sample:
	path: str
	age_true: float
	group: str
	age_pred: float


def _parse_grid_values(text: str) -> List[float]:
	"""Parse a grid spec.

	Accepts:
	- Comma list: "0.1,0.2,0.3"
	- Range: "start:stop:step" (inclusive stop if it lands on step)
	"""
	text = (text or "").strip()
	if not text:
		return []
	if ":" in text:
		parts = [p.strip() for p in text.split(":")]
		if len(parts) != 3:
			raise ValueError(f"Invalid range spec: {text!r} (expected start:stop:step)")
		start, stop, step = (float(parts[0]), float(parts[1]), float(parts[2]))
		if step == 0:
			raise ValueError("step must be non-zero")
		values: List[float] = []
		x = start
		# Protect against float drift
		for _ in range(100000):
			if step > 0 and x > stop + 1e-12:
				break
			if step < 0 and x < stop - 1e-12:
				break
			values.append(round(x, 10))
			x += step
		if not values:
			raise ValueError(f"Empty range: {text!r}")
		return values
	return [float(x.strip()) for x in text.split(",") if x.strip()]


def _extract_label_and_group(filename: str) -> Tuple[float, str]:
	"""Parse filenames like '55_ng (1).jpeg' or '22_ankit2.jpeg'.

	Returns (age_true, group_id).
	"""
	stem = os.path.splitext(os.path.basename(filename))[0]
	m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*[_\-\s]+(.+?)\s*$", stem)
	if not m:
		raise ValueError(
			f"Filename does not match 'age_person name': {filename!r} (expected e.g. '55_ng.jpg')"
		)
	age_true = float(m.group(1))
	rest = m.group(2)
	rest = re.sub(r"\(.*?\)", "", rest)
	# Take first token to group similar images (ankit1/ankit2 -> ankit)
	token = re.split(r"[_\s]+", rest.strip())[0]
	token = re.sub(r"\d+$", "", token)
	group = re.sub(r"[^a-zA-Z]+", "", token).lower() or "unknown"
	return age_true, group


def _list_images(sample_dir: str) -> List[str]:
	extensions = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
	files: List[str] = []
	for name in sorted(os.listdir(sample_dir)):
		if name.lower().endswith(extensions):
			files.append(os.path.join(sample_dir, name))
	return files


def _load_cache(cache_path: str) -> Dict:
	if not os.path.isfile(cache_path):
		return {"version": 1, "by_detector": {}}
	try:
		with open(cache_path, "r", encoding="utf-8") as f:
			data = json.load(f)
		if not isinstance(data, dict):
			return {"version": 1, "by_detector": {}}
		data.setdefault("version", 1)
		data.setdefault("by_detector", {})
		return data
	except Exception:
		return {"version": 1, "by_detector": {}}


def _save_cache(cache_path: str, data: Dict) -> None:
	os.makedirs(os.path.dirname(cache_path), exist_ok=True)
	with open(cache_path, "w", encoding="utf-8") as f:
		json.dump(data, f, indent=2, sort_keys=True)


def _deepface_predict_age(deepface, img_bgr, detector_backend: str) -> Optional[float]:
	try:
		raw = deepface.analyze(
			img_path=img_bgr,
			actions=["age"],
			detector_backend=detector_backend,
			enforce_detection=False,
		)
		results = impl._normalize_results(raw)
		faces = impl._extract_face_ages(results, img_bgr.shape)
		largest = impl._pick_largest_face(faces)
		if largest is None:
			return None
		return float(largest.age)
	except Exception:
		return None


def build_dataset(
	sample_dir: str,
	*,
	deepface,
	detector_backend: str,
	cache_path: str,
	rebuild_cache: bool,
) -> List[Sample]:
	cache = _load_cache(cache_path)
	by_detector: Dict[str, Dict] = cache.setdefault("by_detector", {})
	det_cache: Dict[str, Dict] = by_detector.setdefault(detector_backend, {})

	samples: List[Sample] = []
	paths = _list_images(sample_dir)
	if not paths:
		raise RuntimeError(f"No images found under: {sample_dir}")

	updated = False
	for path in paths:
		rel = os.path.relpath(path, sample_dir).replace("\\", "/")
		age_true, group = _extract_label_and_group(os.path.basename(path))

		if not rebuild_cache and rel in det_cache and isinstance(det_cache[rel], dict):
			pred = det_cache[rel].get("age_pred")
			if isinstance(pred, (int, float)):
				samples.append(Sample(path=path, age_true=age_true, group=group, age_pred=float(pred)))
				continue

		img = cv2.imread(path)
		if img is None:
			continue
		pred = _deepface_predict_age(deepface, img, detector_backend=detector_backend)
		if pred is None:
			continue
		samples.append(Sample(path=path, age_true=age_true, group=group, age_pred=float(pred)))
		det_cache[rel] = {"age_pred": float(pred), "ts": time.time()}
		updated = True

	if updated:
		_save_cache(cache_path, cache)

	if not samples:
		raise RuntimeError("DeepFace produced no usable predictions (no faces detected?)")
	return samples


def _make_group_folds(groups: Sequence[str], k: int, seed: int) -> List[set]:
	uniq = sorted(set(groups))
	if k <= 1:
		k = 2
	k = min(k, len(uniq))
	if k < 2:
		return [set(uniq)]
	rng = random.Random(seed)
	rng.shuffle(uniq)
	folds = [set() for _ in range(k)]
	for i, g in enumerate(uniq):
		folds[i % k].add(g)
	return folds


def _mae(errors: Iterable[float]) -> float:
	err = list(errors)
	if not err:
		return float("inf")
	return sum(abs(e) for e in err) / len(err)


def evaluate_cv(
	samples: Sequence[Sample],
	*,
	kfold: int,
	seed: int,
	base_offset: float,
	pivot: float,
	steepness: float,
	low: float,
	high: float,
	warp: bool,
) -> float:
	groups = [s.group for s in samples]
	fold_groups = _make_group_folds(groups, kfold, seed)
	if len(fold_groups) < 2:
		# Not enough groups for CV
		fold_groups = [set(), set()]  # train all, validate all

	fold_mae: List[float] = []
	for val_groups in fold_groups:
		train = [s for s in samples if s.group not in val_groups]
		val = [s for s in samples if s.group in val_groups]
		if not train or not val:
			continue

		# Tuning step: learn additive offset on training fold
		fold_offset = sum((s.age_true - s.age_pred) for s in train) / len(train)
		offset = float(base_offset) + float(fold_offset)

		errors: List[float] = []
		for s in val:
			age = float(s.age_pred) + float(offset)
			age = max(0.0, age)
			if warp:
				age = impl.warp_age_sigmoid(
					age,
					pivot=pivot,
					steepness=steepness,
					low_strength=low,
					high_strength=high,
				)
			errors.append(age - float(s.age_true))
		fold_mae.append(_mae(errors))

	if not fold_mae:
		return float("inf")
	return sum(fold_mae) / len(fold_mae)


def main() -> int:
	parser = argparse.ArgumentParser(description="Grid-search sigmoid warp params for DeepFace age")
	parser.add_argument("--sample-dir", default="sample", help="Folder of labeled images (default: sample)")
	parser.add_argument("--detector", default="opencv", help="DeepFace detector backend (default: opencv)")
	parser.add_argument("--kfold", type=int, default=5, help="Group K-fold count (default: 5)")
	parser.add_argument("--seed", type=int, default=42, help="Shuffle seed (default: 42)")
	parser.add_argument("--cache", default="", help="Cache file path (default: sample/.age_cache.json)")
	parser.add_argument("--rebuild-cache", action="store_true", help="Ignore cache and recompute DeepFace ages")
	parser.add_argument("--no-warp", action="store_true", help="Evaluate only offset tuning (no sigmoid warp)")

	parser.add_argument(
		"--calibrate-dir",
		default="ng",
		help="Folder of calibration photos (default: ng). Set to '' to disable.",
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

	parser.add_argument("--pivot", default="45,49,52,55", help="Pivot grid, e.g. '45,49,52' or '40:60:2'")
	parser.add_argument("--steepness", default="0.10,0.14,0.18,0.22,0.26", help="Steepness grid")
	parser.add_argument("--low", default="0.20,0.30,0.35,0.45,0.55", help="Low-strength grid")
	parser.add_argument("--high", default="0.05,0.10,0.12,0.15,0.20", help="High-strength grid")
	parser.add_argument(
		"--allow-low-less-than-high",
		action="store_true",
		help="Allow low_strength < high_strength (default enforces low>=high)",
	)

	args = parser.parse_args()

	sample_dir = os.path.abspath(args.sample_dir)
	if not os.path.isdir(sample_dir):
		print(f"Sample dir not found: {sample_dir}", file=sys.stderr)
		return 2

	cache_path = args.cache.strip() or os.path.join(sample_dir, ".age_cache.json")

	DeepFace, deepface_err = impl._import_deepface()
	if DeepFace is None:
		print(
			"DeepFace import failed. Install dependencies with: pip install deepface opencv-python\n"
			+ f"Import error: {deepface_err}",
			file=sys.stderr,
		)
		return 5

	base_offset = 0.0
	cal_dir = (args.calibrate_dir or "").strip()
	if cal_dir:
		auto_offset, used = impl.calibrate_age_offset(
			deepface=DeepFace,
			calibrate_dir=cal_dir,
			known_age=float(args.calibrate_age),
			max_images=int(args.calibrate_max_images),
			detector_backend=args.detector,
		)
		if used > 0:
			base_offset = float(auto_offset)
			print(
				f"Calibration (fixed) applied using {used} image(s): base_offset={base_offset:+.2f}"
			)
		else:
			print("Calibration skipped: no usable calibration images found")

	print(f"Loading dataset from: {sample_dir}")
	samples = build_dataset(
		sample_dir,
		deepface=DeepFace,
		detector_backend=args.detector,
		cache_path=cache_path,
		rebuild_cache=args.rebuild_cache,
	)
	print(f"Usable images: {len(samples)}")
	print(f"Groups: {len(set(s.group for s in samples))}")

	# Baseline: tuning only
	baseline = evaluate_cv(
		samples,
		kfold=args.kfold,
		seed=args.seed,
		base_offset=base_offset,
		pivot=49.0,
		steepness=0.18,
		low=0.35,
		high=0.12,
		warp=False,
	)
	print(f"Baseline CV MAE (offset only): {baseline:.3f}")

	if args.no_warp:
		return 0

	pivots = _parse_grid_values(args.pivot)
	steepnesses = _parse_grid_values(args.steepness)
	lows = _parse_grid_values(args.low)
	highs = _parse_grid_values(args.high)

	if not (pivots and steepnesses and lows and highs):
		print("Empty grid; provide --pivot/--steepness/--low/--high", file=sys.stderr)
		return 3

	best_score = float("inf")
	best_params: Optional[Tuple[float, float, float, float]] = None

	total = 0
	for pivot in pivots:
		for steepness in steepnesses:
			for low in lows:
				for high in highs:
					if not args.allow_low_less_than_high and low < high:
						continue
					total += 1

	print(f"Grid combos: {total}")
	start = time.time()
	seen = 0

	for pivot in pivots:
		for steepness in steepnesses:
			for low in lows:
				for high in highs:
					if not args.allow_low_less_than_high and low < high:
						continue
					score = evaluate_cv(
						samples,
						kfold=args.kfold,
						seed=args.seed,
						base_offset=base_offset,
						pivot=pivot,
						steepness=steepness,
						low=low,
						high=high,
						warp=True,
					)
					seen += 1
					if score < best_score:
						best_score = score
						best_params = (pivot, steepness, low, high)
						print(
							f"New best MAE={best_score:.3f} with pivot={pivot}, steep={steepness}, low={low}, high={high}"
						)

					# Progress every ~50
					if seen % 50 == 0:
						elapsed = time.time() - start
						rate = seen / max(1e-9, elapsed)
						print(f"Progress: {seen}/{total} ({rate:.2f} combos/s)")

	if best_params is None:
		print("No valid parameter combinations evaluated.", file=sys.stderr)
		return 4

	pivot, steepness, low, high = best_params
	print("\nBest parameters")
	print(f"- CV MAE: {best_score:.3f}")
	print(f"- pivot: {pivot}")
	print(f"- steepness: {steepness}")
	print(f"- low_strength: {low}")
	print(f"- high_strength: {high}")
	print("\nSuggested webcam command")
	print(
		"python .\\deepface_age.py --warp "
		+ f"--warp-pivot {pivot} --warp-steepness {steepness} --warp-low {low} --warp-high {high}"
	)

	out_path = os.path.join(sample_dir, "best_sigmoid_params.json")
	with open(out_path, "w", encoding="utf-8") as f:
		json.dump(
			{
				"cv_mae": best_score,
				"pivot": pivot,
				"steepness": steepness,
				"low_strength": low,
				"high_strength": high,
				"detector": args.detector,
				"kfold": args.kfold,
				"seed": args.seed,
				"calibration": {
					"dir": cal_dir,
					"age": float(args.calibrate_age),
					"max_images": int(args.calibrate_max_images),
					"base_offset": base_offset,
				},
				"baseline_offset_only_mae": baseline,
			},
			f,
			indent=2,
			)
	print(f"\nWrote: {out_path}")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
