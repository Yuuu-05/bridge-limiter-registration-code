"""Unified YOLO detection utilities with caching."""
from __future__ import annotations

import os
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, TypedDict, Union

import cv2
import numpy as np
from ultralytics import YOLO

try:
    from .. import config
except Exception:  # pragma: no cover - fallback for relative imports
    import config  # type: ignore


class DetectionResult(TypedDict):
    boxes: List[Tuple[int, int, int, int]]
    scores: List[float]
    image: np.ndarray


class YoloDetector:
    """Reusable YOLO detector with LRU caching."""

    def __init__(
        self,
        model: Optional[YOLO] = None,
        model_path: Optional[Union[str, os.PathLike[str]]] = None,
        cache_size: Optional[int] = None,
    ) -> None:
        self._model: YOLO = model or self._load_model(model_path)
        self._cache_size = cache_size or int(getattr(config, "DETECTOR_CACHE_SIZE", 32))
        self._cache: OrderedDict[Tuple, Dict[str, object]] = OrderedDict()

    @property
    def model(self) -> YOLO:
        return self._model

    # ------------------------------------------------------------------ #
    def detect(
        self,
        image_path: Union[str, os.PathLike[str]],
        conf: float = 0.25,
        classes: Optional[Iterable[int]] = None,
    ) -> DetectionResult:
        """
        Run YOLO detection on the provided image path.

        Returns:
            Dict[str, Any]: {
                "boxes": [(x1,y1,x2,y2), ...] in the image frame,
                "scores": [float, ...],
                "image": np.ndarray (original BGR image)
            }
        """
        resolved_path = Path(image_path).resolve()
        cache_key = self._make_cache_key(resolved_path, conf, classes)

        cached = self._cache.get(cache_key)
        if cached is not None:
            # LRU bump
            self._cache.move_to_end(cache_key)
            print(f"[YoloDetector] Cache hit: {resolved_path.name}")
            return self._clone_cached_result(cached)

        print(f"[YoloDetector] Cache miss: {resolved_path.name}")
        detection = self._perform_detection(resolved_path, conf, classes)

        # Keep immutable-friendly data in cache
        cache_payload: Dict[str, object] = {
            "boxes": tuple(tuple(map(int, box)) for box in detection["boxes"]),
            "scores": tuple(float(score) for score in detection["scores"]),
            "image": detection["image"],
        }
        self._cache[cache_key] = cache_payload
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)

        return detection

    # ------------------------------------------------------------------ #
    def _perform_detection(
        self,
        image_path: Path,
        conf: float,
        classes: Optional[Iterable[int]],
    ) -> DetectionResult:
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"[YoloDetector] Unable to read image: {image_path}")
            return {
                "boxes": [],
                "scores": [],
                "image": np.zeros((0, 0, 3), dtype=np.uint8),
            }

        if image.ndim == 2 or image.shape[2] == 1:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        target_classes = tuple(classes) if classes is not None else None
        boxes, scores = self._run_inference(image, conf, target_classes)

        return {
            "boxes": boxes,
            "scores": scores,
            "image": image,
        }

    # ------------------------------------------------------------------ #
    def _run_inference(
        self,
        image: np.ndarray,
        conf: float,
        classes: Optional[Tuple[int, ...]],
    ) -> Tuple[List[Tuple[int, int, int, int]], List[float]]:
        results = self._model.predict(
            source=image, verbose=False, conf=conf, classes=classes
        )

        if not results:
            return [], []

        result0 = results[0]
        boxes_xyxy = getattr(result0.boxes, "xyxy", None)
        boxes_conf = getattr(result0.boxes, "conf", None)

        if boxes_xyxy is None or boxes_conf is None:
            return [], []

        boxes_np = boxes_xyxy.cpu().numpy().astype(int)
        scores_np = boxes_conf.cpu().numpy().astype(float)

        boxes = [tuple(map(int, box)) for box in boxes_np.tolist()]
        scores = [float(score) for score in scores_np.tolist()]
        return boxes, scores

    # ------------------------------------------------------------------ #
    def _make_cache_key(
        self,
        image_path: Path,
        conf: float,
        classes: Optional[Iterable[int]],
    ) -> Tuple:
        try:
            stat = image_path.stat()
            mtime = round(stat.st_mtime, 5)
            size = stat.st_size
        except FileNotFoundError:
            mtime = 0.0
            size = 0

        classes_tuple = tuple(classes) if classes is not None else None
        return (str(image_path), mtime, size, float(conf), classes_tuple)

    # ------------------------------------------------------------------ #
    def _clone_cached_result(self, payload: Dict[str, object]) -> DetectionResult:
        return {
            "boxes": [tuple(box) for box in payload["boxes"]],  # type: ignore[index]
            "scores": [float(score) for score in payload["scores"]],  # type: ignore[index]
            "image": payload["image"],  # type: ignore[return-value]
        }

    # ------------------------------------------------------------------ #
    def _load_model(
        self, model_path: Optional[Union[str, os.PathLike[str]]]
    ) -> YOLO:
        path = (
            Path(model_path).resolve()
            if model_path is not None
            else Path(config.YOLO_MODEL_PATH).resolve()
        )
        
        # 获取设备配置
        device = getattr(config, "YOLO_DEVICE", "cpu")
        print(f"[YoloDetector] Loading YOLO model from {path}")
        print(f"[YoloDetector] Using device: {device}")
        
        model = YOLO(str(path))
        # 将模型移到指定设备
        model.to(device)
        return model


# Convenience singleton ------------------------------------------------- #
_GLOBAL_DETECTOR: Optional[YoloDetector] = None
_DETECTORS_BY_MODEL_ID: Dict[int, YoloDetector] = {}


def get_global_detector() -> YoloDetector:
    global _GLOBAL_DETECTOR
    if _GLOBAL_DETECTOR is None:
        _GLOBAL_DETECTOR = YoloDetector()
    return _GLOBAL_DETECTOR


def get_detector_for_model(model: Optional[YOLO]) -> YoloDetector:
    if model is None:
        return get_global_detector()

    key = id(model)
    detector = _DETECTORS_BY_MODEL_ID.get(key)
    if detector is None or detector.model is not model:
        detector = YoloDetector(model=model)
        _DETECTORS_BY_MODEL_ID[key] = detector
    return detector
