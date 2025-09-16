# problem1/dataset.py
# -*- coding: utf-8 -*-
"""
Part A: Dataset and Data Loading

Dataset: synthetic shapes, COCO-style JSON
- Classes: 0 circle (small), 1 square (medium), 2 triangle (large)
- Images:  RGB 224x224 (size not hard-coded)
- Boxes:   [x1, y1, x2, y2]
Returns:
  image  -> Tensor [3, H, W] in [0,1], dtype=float32
  target -> dict{'boxes': FloatTensor [N,4], 'labels': LongTensor [N]}
"""

import os
import json
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


def _pil_to_chw_float_tensor(img: Image.Image) -> torch.Tensor:
    """PIL RGB -> float32 tensor [3, H, W] in [0,1]."""
    arr = np.array(img, dtype=np.uint8)           # [H, W, 3]
    t = torch.from_numpy(arr).permute(2, 0, 1)    # [3, H, W]
    return t.float() / 255.0


class ShapeDetectionDataset(Dataset):
    def __init__(self, image_dir: str, annotation_file: str, transform: Optional[Any] = None):
        """
        Initialize the dataset.

        Args:
            image_dir: Path to directory containing images
            annotation_file: Path to COCO-style JSON annotations
            transform: Optional transform to apply to images
                       (supports transform(image) or transform(image, target))
        """
        self.image_dir = image_dir
        self.transform = transform

        # ---- Load & parse COCO-style JSON ----
        with open(annotation_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        images = data.get("images", [])
        annotations = data.get("annotations", [])

        # Map: image_id -> file_name
        id_to_fname: Dict[int, str] = {}
        for im in images:
            img_id = int(im["id"])
            id_to_fname[img_id] = im["file_name"]

        # Aggregate boxes & labels per image
        per_image: Dict[int, Dict[str, List]] = {img_id: {"boxes": [], "labels": []} for img_id in id_to_fname.keys()}

        for ann in annotations:
            img_id = int(ann["image_id"])
            if img_id not in per_image:
                continue  # skip orphan annotations

            # Assignment specifies bbox already in [x1, y1, x2, y2]
            bbox = ann.get("bbox") or ann.get("box")
            if bbox is None or len(bbox) != 4:
                raise ValueError("Annotation bbox must be [x1, y1, x2, y2].")
            cat = int(ann["category_id"])  # expected in {0,1,2}

            per_image[img_id]["boxes"].append([float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])])
            per_image[img_id]["labels"].append(cat)

        # Build a flat sample list for indexing
        self.samples: List[Dict[str, Any]] = []
        for img_id, fname in id_to_fname.items():
            path = os.path.join(self.image_dir, fname)
            items = per_image.get(img_id, {"boxes": [], "labels": []})
            self.samples.append(
                {
                    "image_id": img_id,
                    "path": path,
                    "boxes": items["boxes"],   # list[list[4]]
                    "labels": items["labels"], # list[int]
                }
            )

    def __len__(self) -> int:
        """Return the total number of samples."""
        return len(self.samples)

    def __getitem__(self, idx: int):
        """
        Return a sample from the dataset.

        Returns:
            image:  Tensor [3, H, W]
            target: Dict with:
                - boxes:  FloatTensor [N, 4] in [x1, y1, x2, y2]
                - labels: LongTensor  [N] with class indices (0, 1, 2)
        """
        rec = self.samples[idx]

        # Load image (RGB)
        img = Image.open(rec["path"]).convert("RGB")

        # Prepare targets as tensors
        boxes = torch.tensor(rec["boxes"], dtype=torch.float32) if rec["boxes"] else torch.zeros((0, 4), dtype=torch.float32)
        labels = torch.tensor(rec["labels"], dtype=torch.long) if rec["labels"] else torch.zeros((0,), dtype=torch.long)
        target: Dict[str, torch.Tensor] = {"boxes": boxes, "labels": labels}

        # Optional transform: support (img, target) or (img)
        if self.transform is not None:
            try:
                img, target = self.transform(img, target)
            except TypeError:
                img = self.transform(img)

        # Ensure image tensor shape/type
        if isinstance(img, Image.Image):
            img = _pil_to_chw_float_tensor(img)
        elif isinstance(img, torch.Tensor):
            if img.ndim == 3 and img.shape[0] != 3:  # likely HWC
                img = img.permute(2, 0, 1)
            if img.dtype == torch.uint8:
                img = img.float() / 255.0
        else:
            # fallback via PIL if someone returns numpy array
            img = _pil_to_chw_float_tensor(Image.fromarray(np.asarray(img)))

        return img, target


def detection_collate_fn(batch):
    """
    Collate function for detection with variable number of boxes per image.
    - Stacks images into [B, 3, H, W]
    - Keeps targets as a list[dict] of length B
    """
    images, targets = list(zip(*batch))
    images = torch.stack(images, dim=0)
    return images, list(targets)
