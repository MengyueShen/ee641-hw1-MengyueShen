# problem1/utils.py
# -*- coding: utf-8 -*-
"""
Part C: Anchor Generation and Matching
"""

import torch
import numpy as np


def generate_anchors(feature_map_sizes, anchor_scales, image_size: int = 224, clamp: bool = False):
    """
    Generate anchors for multiple feature maps.

    Args:
        feature_map_sizes: List[Tuple[int, int]], each is (H, W) for a feature map
        anchor_scales:     List[List[float]], scales for each feature map (pixels)
        image_size:        Input image size (assumed square)
        clamp:             If True, clamp anchors to [0, image_size]

    Returns:
        anchors: List[Tensor], each of shape [num_anchors, 4] in [x1, y1, x2, y2]
    """
    anchors_per_level = []
    assert len(feature_map_sizes) == len(anchor_scales), "feature_map_sizes and anchor_scales must align."

    for (H, W), scales in zip(feature_map_sizes, anchor_scales):
        # stride for this map (square inputs, integer downsample)
        stride_h = image_size / float(H)
        stride_w = image_size / float(W)

        # centers (x,y) on this grid: ((j+0.5)*stride_w, (i+0.5)*stride_h)
        ys = (torch.arange(H, dtype=torch.float32) + 0.5) * stride_h
        xs = (torch.arange(W, dtype=torch.float32) + 0.5) * stride_w
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")  # [H,W]

        centers = torch.stack([xx, yy], dim=-1).reshape(-1, 2)  # [H*W, 2]

        # ratios are fixed to 1:1 (square)
        all_anchors = []
        for s in scales:
            w = float(s)
            h = float(s)
            # [x1,y1,x2,y2] for all centers with size s
            x1 = centers[:, 0] - w / 2.0
            y1 = centers[:, 1] - h / 2.0
            x2 = centers[:, 0] + w / 2.0
            y2 = centers[:, 1] + h / 2.0
            a = torch.stack([x1, y1, x2, y2], dim=1)  # [H*W, 4]
            if clamp:
                a[:, 0::2] = a[:, 0::2].clamp(0.0, float(image_size))
                a[:, 1::2] = a[:, 1::2].clamp(0.0, float(image_size))
            all_anchors.append(a)

        level_anchors = torch.cat(all_anchors, dim=0)  # [H*W*len(scales), 4]
        anchors_per_level.append(level_anchors)

    return anchors_per_level


def compute_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    Compute IoU between two sets of boxes.

    Args:
        boxes1: Tensor [N, 4]  (x1,y1,x2,y2)
        boxes2: Tensor [M, 4]  (x1,y1,x2,y2)

    Returns:
        iou: Tensor [N, M]
    """
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return torch.zeros((boxes1.shape[0], boxes2.shape[0]), dtype=torch.float32, device=boxes1.device)

    # areas
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)  # [N]
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)  # [M]

    # intersections
    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])  # [N,M,2]
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])  # [N,M,2]
    wh = (rb - lt).clamp(min=0)                               # [N,M,2]
    inter = wh[..., 0] * wh[..., 1]                           # [N,M]

    union = area1[:, None] + area2[None, :] - inter
    # avoid division by zero
    iou = torch.where(union > 0, inter / union, torch.zeros_like(inter))
    return iou


def match_anchors_to_targets(
    anchors: torch.Tensor,
    target_boxes: torch.Tensor,
    target_labels: torch.Tensor,
    pos_threshold: float = 0.5,
    neg_threshold: float = 0.3,
):
    """
    Match anchors to ground truth boxes.

    Args:
        anchors:       Tensor [A, 4]
        target_boxes:  Tensor [T, 4]
        target_labels: Tensor [T]   (class indices 0..C-1)
        pos_threshold: IoU threshold for positives
        neg_threshold: IoU threshold for negatives

    Returns:
        matched_labels: Tensor [A]        (0=background, 1..C=classes)
        matched_boxes:  Tensor [A, 4]
        pos_mask:       Bool Tensor [A]
        neg_mask:       Bool Tensor [A]
    """
    device = anchors.device
    A = anchors.shape[0]

    # default outputs (background)
    matched_labels = torch.zeros((A,), dtype=torch.long, device=device)
    matched_boxes = torch.zeros((A, 4), dtype=torch.float32, device=device)

    # no targets: all negatives
    if target_boxes.numel() == 0:
        pos_mask = torch.zeros((A,), dtype=torch.bool, device=device)
        neg_mask = torch.ones((A,), dtype=torch.bool, device=device)
        return matched_labels, matched_boxes, pos_mask, neg_mask

    # IoU matrix [A, T]
    iou = compute_iou(anchors, target_boxes)  # [A,T]

    # 1) for each anchor, pick the best GT
    iou_vals, gt_idx = iou.max(dim=1)  # [A], [A]

    # 2) positive/negative by thresholds
    pos_mask = iou_vals >= pos_threshold
    neg_mask = iou_vals < neg_threshold
    # ignore_mask = ~pos_mask & ~neg_mask

    # 3) force-match: ensure every GT has at least one anchor assigned
    #    pick anchor with max IoU for each GT and mark it positive
    best_anchor_per_gt = iou.argmax(dim=0)  # [T]
    pos_mask[best_anchor_per_gt] = True
    gt_idx[best_anchor_per_gt] = torch.arange(target_boxes.shape[0], device=device)

    # 4) write matched boxes/labels (labels need +1 because 0=background)
    matched_boxes[pos_mask] = target_boxes[gt_idx[pos_mask]]
    matched_labels[pos_mask] = target_labels[gt_idx[pos_mask]] + 1  # shift by +1 per spec

    # negatives keep box zeros and label 0
    return matched_labels, matched_boxes, pos_mask, neg_mask
