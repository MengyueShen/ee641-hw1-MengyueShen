# problem2/dataset.py
# -*- coding: utf-8 -*-
"""
Problem 2 - Part A: Keypoint Dataset (robust JSON parser)

Images:    128x128 grayscale (we don't hardcode; read from image)
Keypoints: 5 points: head, left_hand, right_hand, left_foot, right_foot
JSON:      supports multiple formats (COCO-like / flat list / inline in images / dict-form kps)
Targets:
  - heatmap:   Tensor [5, Hm, Wm]
  - regression:Tensor [10] (normalized [0,1])
"""

import os
import json
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


KP_ORDER = ["head", "left_hand", "right_hand", "left_foot", "right_foot"]
# 若是 dict 形式的关键点，支持以下别名：
KP_ALIASES = {
    "head": ["head", "Head", "nose", "top", "face"],
    "left_hand": ["left_hand", "lhand", "leftHand", "left_wrist", "lwrist"],
    "right_hand": ["right_hand", "rhand", "rightHand", "right_wrist", "rwrist"],
    "left_foot": ["left_foot", "lfoot", "leftFoot", "left_ankle", "lankle"],
    "right_foot": ["right_foot", "rfoot", "rightFoot", "right_ankle", "rankle"],
}


def _pil_gray_to_chw_float_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.array(img, dtype=np.uint8)          # [H, W]
    t = torch.from_numpy(arr).unsqueeze(0)       # [1, H, W]
    return t.float() / 255.0


def _match_alias(d: Dict[str, Any], key: str) -> Optional[Tuple[float, float]]:
    """Try to find a keypoint (x,y) by name or its aliases in dict `d`."""
    for cand in [key] + KP_ALIASES.get(key, []):
        if cand in d:
            v = d[cand]
            if isinstance(v, (list, tuple)) and len(v) >= 2:
                return float(v[0]), float(v[1])
    return None


def _coerce_kps_to_5x2(kps: Any) -> List[List[float]]:
    """
    Accept:
      - [x1,y1, x2,y2, ...] length-10
      - [[x,y], ...] length-5
      - {name:[x,y], ...} dict with names/aliases
    Return: [[x,y], ...] length-5 in fixed KP_ORDER.
    """
    # flat list
    if isinstance(kps, list) and len(kps) == 10 and not isinstance(kps[0], list):
        return [[float(kps[i]), float(kps[i+1])] for i in range(0, 10, 2)]
    # list of pairs
    if isinstance(kps, list) and len(kps) == 5 and isinstance(kps[0], (list, tuple)):
        return [[float(x), float(y)] for (x, y) in kps]
    # dict by names
    if isinstance(kps, dict):
        out = []
        for name in KP_ORDER:
            xy = _match_alias(kps, name)
            if xy is None:
                raise ValueError(f"Missing keypoint '{name}' in dict-form keypoints.")
            out.append([xy[0], xy[1]])
        return out
    raise ValueError("keypoints must be length-10 flat list, length-5 list of [x,y], or dict by names.")


class KeypointDataset(Dataset):
    def __init__(
        self,
        image_dir: str,
        annotation_file: str,
        output_type: str = "heatmap",
        heatmap_size: int = 64,
        sigma: float = 2.0,
        transform: Optional[Any] = None,
    ):
        """
        Args:
            image_dir: directory of images
            annotation_file: JSON annotations (robust formats supported)
            output_type: 'heatmap' or 'regression'
            heatmap_size: heatmap side
            sigma: Gaussian sigma in heatmap pixels
            transform: optional transform (img) or (img, target)
        """
        assert output_type in ("heatmap", "regression")
        self.image_dir = image_dir
        self.output_type = output_type
        self.heatmap_size = int(heatmap_size)
        self.sigma = float(sigma)
        self.transform = transform

        with open(annotation_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        # parse to a flat list: {"path": ..., "kps": np.float32[5,2], "norm": bool?}
        self.samples: List[Dict[str, Any]] = self._parse_annotations_robust(data, image_dir)
        self.num_keypoints = 5

    # ---------- robust JSON parsing ----------
    def _parse_annotations_robust(self, data: Any, image_dir: str) -> List[Dict[str, Any]]:
        """
        Try multiple known layouts:
          1) COCO-like: {"images":[...], "annotations":[...]}
          2) Flat list: [{"file_name":"...", "keypoints":...}, ...]
          3) Inline in images: {"images":[{"file_name":"...","keypoints":...}, ...]}
          4) Wrapped list: {"data":[...]} or {"items":[...]}
        """
        def build_path(fname: str) -> str:
            # absolute path remains; else join with image_dir
            return fname if os.path.isabs(fname) else os.path.join(image_dir, fname)

        def record(fname: str, kps_any: Any) -> Dict[str, Any]:
            kps = np.array(_coerce_kps_to_5x2(kps_any), dtype=np.float32)  # [5,2]
            return {"path": build_path(fname), "kps": kps}

        samples: List[Dict[str, Any]] = []

        # case 4) wrapper
        if isinstance(data, dict) and any(k in data for k in ("data", "items", "records", "samples")):
            for key in ("data", "items", "records", "samples"):
                if key in data:
                    payload = data[key]
                    return self._parse_annotations_robust(payload, image_dir)

        # case 1) COCO-like
        if isinstance(data, dict) and "images" in data and "annotations" in data:
            id2name = {int(im["id"]): im["file_name"] for im in data["images"]}
            per_image: Dict[int, List[List[float]]] = {}
            for ann in data["annotations"]:
                img_id = int(ann["image_id"])
                kps_xy = _coerce_kps_to_5x2(ann.get("keypoints", []))
                per_image.setdefault(img_id, []).append(kps_xy)
            for img_id, fname in id2name.items():
                kps_list = per_image.get(img_id, [])
                if len(kps_list) == 0:
                    kps = np.zeros((5, 2), dtype=np.float32)
                else:
                    kps = np.array(kps_list[0], dtype=np.float32)
                samples.append({"path": build_path(fname), "kps": kps})
            return samples

        # case 3) inline in images: {"images":[{"file_name":..., "keypoints":...}, ...]}
        if isinstance(data, dict) and "images" in data and "annotations" not in data:
            for im in data["images"]:
                # support different key names for image file
                fname = im.get("file_name") or im.get("image") or im.get("img") or im.get("path")
                if fname is None:
                    continue
                if "keypoints" not in im:
                    continue
                samples.append(record(fname, im["keypoints"]))
            if len(samples) > 0:
                return samples  # parsed successfully

        # case 2) flat list (or after wrapper)
        if isinstance(data, list):
            for rec in data:
                if not isinstance(rec, dict):
                    continue
                fname = rec.get("file_name") or rec.get("image") or rec.get("img") or rec.get("path")
                kps_any = rec.get("keypoints") or rec.get("kps") or rec.get("points")
                if fname is None or kps_any is None:
                    continue
                samples.append(record(fname, kps_any))
            if len(samples) > 0:
                return samples

        # if all failed, raise with helpful info
        keys = list(data.keys()) if isinstance(data, dict) else f"type={type(data).__name__}"
        raise ValueError(f"Unsupported annotation JSON format. Top-level keys: {keys}")

    # ---------- heatmap generation ----------
    def generate_heatmap(self, keypoints_hm: np.ndarray, height: int, width: int) -> torch.Tensor:
        """
        Args:
            keypoints_hm: np.ndarray [5,2] in heatmap coordinate space (0..W-1 / 0..H-1)
        Returns:
            Tensor [5,H,W]
        """
        H, W = int(height), int(width)
        K = self.num_keypoints
        sigma = self.sigma

        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)  # [H,W]
        heatmaps = np.zeros((K, H, W), dtype=np.float32)
        for k in range(K):
            cx, cy = keypoints_hm[k, 0], keypoints_hm[k, 1]
            if not np.isfinite(cx) or not np.isfinite(cy):
                continue
            g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma))
            heatmaps[k] = g
        return torch.from_numpy(heatmaps)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        rec = self.samples[idx]
        img = Image.open(rec["path"]).convert("L")
        W, H = img.size  # expect 128x128
        image = _pil_gray_to_chw_float_tensor(img)  # [1,H,W]

        kps_px = rec["kps"].astype(np.float32)  # assume pixel coords by default

        # 若检测到可能是归一化坐标 (<=1.5)，改为像素
        if np.all(kps_px >= 0) and np.all(kps_px <= 1.5):
            kps_px = np.stack([kps_px[:, 0] * W, kps_px[:, 1] * H], axis=1).astype(np.float32)

        if self.output_type == "heatmap":
            sx = self.heatmap_size / float(W)
            sy = self.heatmap_size / float(H)
            kps_hm = np.stack([kps_px[:, 0] * sx, kps_px[:, 1] * sy], axis=1)
            target = self.generate_heatmap(kps_hm, self.heatmap_size, self.heatmap_size).float()
        else:
            # regression: normalized [0,1]
            kps_norm = np.stack([kps_px[:, 0] / float(W), kps_px[:, 1] / float(H)], axis=1).reshape(-1)
            target = torch.from_numpy(kps_norm.astype(np.float32))

        if self.transform is not None:
            try:
                image, target = self.transform(image, target)
            except TypeError:
                image = self.transform(image)

        return image, target


def keypoint_collate_fn(batch):
    images, targets = list(zip(*batch))
    images = torch.stack(images, dim=0)
    targets = torch.stack(targets, dim=0)
    return images, targets
