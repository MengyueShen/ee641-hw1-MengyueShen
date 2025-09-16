# problem1/loss.py
# -*- coding: utf-8 -*-
"""
Part D: Loss Implementation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import match_anchors_to_targets


def _xyxy_to_cxcywh(boxes: torch.Tensor):
    """[N,4] (x1,y1,x2,y2) -> (cx,cy,w,h)"""
    x1, y1, x2, y2 = boxes.unbind(-1)
    w = (x2 - x1).clamp(min=1e-6)
    h = (y2 - y1).clamp(min=1e-6)
    cx = x1 + 0.5 * w
    cy = y1 + 0.5 * h
    return torch.stack([cx, cy, w, h], dim=-1)


def _encode_boxes(anchors_xyxy: torch.Tensor, gt_xyxy: torch.Tensor):
    """
    Encode gt boxes relative to anchors as (tx,ty,tw,th).
    anchors_xyxy / gt_xyxy: [N,4] in (x1,y1,x2,y2)
    """
    a = _xyxy_to_cxcywh(anchors_xyxy)
    g = _xyxy_to_cxcywh(gt_xyxy)
    # (cx, cy) normalized by anchor size; (w,h) as log-scale
    tx = (g[:, 0] - a[:, 0]) / a[:, 2]
    ty = (g[:, 1] - a[:, 1]) / a[:, 3]
    tw = torch.log(g[:, 2] / a[:, 2])
    th = torch.log(g[:, 3] / a[:, 3])
    return torch.stack([tx, ty, tw, th], dim=-1)


class DetectionLoss(nn.Module):
    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.num_classes = num_classes
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

        # loss weights
        self.w_obj = 1.0
        self.w_cls = 1.0
        self.w_loc = 2.0

    @staticmethod
    def _align_anchors_to_preds(anchors_level: torch.Tensor, H: int, W: int, A: int):
        """
        Ensure anchor order matches prediction order.
        Preds are flattened as location-major (for each cell: A anchors).
        If anchors are concatenated as scale-major (all cells for scale1, then scale2, ...),
        we reshape [H*W*A,4] -> [A, H*W,4] -> [H*W, A,4] -> [H*W*A,4].
        """
        N = anchors_level.shape[0]
        assert N == H * W * A, "Anchor count must equal H*W*A."
        # reshape assuming anchors were grouped by scale (A groups)
        a = anchors_level.view(A, H * W, 4).permute(1, 0, 2).reshape(N, 4)
        return a

    def hard_negative_mining(self, loss: torch.Tensor, pos_mask: torch.Tensor, neg_mask: torch.Tensor, ratio: int = 3):
        """
        Select hard negative examples based on highest loss.

        Args:
            loss:      Tensor [A] per-anchor objectness loss (detach is recommended by caller)
            pos_mask:  Bool [A]
            neg_mask:  Bool [A]
            ratio:     negative : positive

        Returns:
            selected_neg_mask: Bool [A]
        """
        num_pos = int(pos_mask.sum().item())
        num_neg_keep = ratio * max(num_pos, 1)

        # Only consider negatives
        neg_losses = loss.clone()
        neg_losses[~neg_mask] = -1.0  # mask out non-negatives

        # Top-K selection among negatives
        # If negatives < K, topk will clamp automatically
        vals, idxs = torch.topk(neg_losses, k=min(num_neg_keep, neg_mask.sum().item()))
        selected_neg_mask = torch.zeros_like(neg_mask)
        if idxs.numel() > 0:
            selected_neg_mask[idxs] = True
        return selected_neg_mask

    def forward(self, predictions, targets, anchors):
        """
        Compute multi-task loss.

        Args:
            predictions: List[Tensor] per scale, each [B, A*(5+C), H, W]
            targets:     List[dict] per image: {'boxes':[Ni,4], 'labels':[Ni]}
            anchors:     List[Tensor] per scale, each [H*W*A, 4] (xyxy)

        Returns:
            Dict with loss_obj, loss_cls, loss_loc, loss_total
        """
        device = predictions[0].device
        B = predictions[0].shape[0]
        C = self.num_classes

        total_obj = 0.0
        total_cls = 0.0
        total_loc = 0.0
        total_pos = 0  # for normalization

        for level, (pred, anchors_level) in enumerate(zip(predictions, anchors)):
            B_, ch, H, W = pred.shape
            assert B_ == B
            # channels = A * (5 + C)
            A = ch // (5 + C)
            assert ch == A * (5 + C), "Channel dimension must be A*(5+C)."

            # [B, A*(5+C), H, W] -> [B, H*W*A, 5+C]
            pred = pred.view(B, A, (5 + C), H, W).permute(0, 3, 4, 1, 2).contiguous()
            pred = pred.view(B, H * W * A, 5 + C)

            # align anchors order with predictions (location-major)
            anchors_level = anchors_level.to(device)
            anchors_level = self._align_anchors_to_preds(anchors_level, H, W, A)  # [H*W*A,4]

            for b in range(B):
                gt_boxes = targets[b]["boxes"].to(device)
                gt_labels = targets[b]["labels"].to(device)  # 0..C-1

                # match anchors
                matched_labels, matched_boxes, pos_mask, neg_mask = match_anchors_to_targets(
                    anchors_level, gt_boxes, gt_labels, pos_threshold=0.5, neg_threshold=0.3
                )
                num_pos = int(pos_mask.sum().item())
                total_pos += num_pos

                # split predictions
                pred_b = pred[b]  # [N, 5+C]
                pred_loc = pred_b[:, :4]
                pred_obj = pred_b[:, 4]
                pred_cls = pred_b[:, 5:]  # [N, C]

                # ----- Objectness (BCE with logits) -----
                # targets: 1 for pos, 0 for selected negatives, ignore others
                obj_target = torch.zeros_like(pred_obj)
                obj_target[pos_mask] = 1.0

                # base loss for all anchors (we'll select subset)
                obj_loss_all = self.bce(pred_obj, obj_target).detach()  # [N] for selection
                selected_neg_mask = self.hard_negative_mining(obj_loss_all, pos_mask, neg_mask, ratio=3)

                # true BCE recomputed on selected subset (not detached)
                obj_loss = self.bce(pred_obj[pos_mask], torch.ones_like(pred_obj[pos_mask])).sum()
                if selected_neg_mask.any():
                    obj_loss = obj_loss + self.bce(pred_obj[selected_neg_mask], torch.zeros_like(pred_obj[selected_neg_mask])).sum()

                # ----- Classification (CE) on positives only -----
                # matched_labels: 0=bg, 1..C=classes -> shift to 0..C-1
                if num_pos > 0:
                    tgt_cls = (matched_labels[pos_mask] - 1).long()
                    cls_loss = F.cross_entropy(pred_cls[pos_mask], tgt_cls, reduction="sum")
                else:
                    cls_loss = pred_cls.sum() * 0.0  # zero, keep grad graph valid

                # ----- Localization (Smooth L1) on positives only -----
                if num_pos > 0:
                    loc_tgt = _encode_boxes(anchors_level[pos_mask], matched_boxes[pos_mask])  # [P,4]
                    loc_loss = F.smooth_l1_loss(pred_loc[pos_mask], loc_tgt, reduction="sum")
                else:
                    loc_loss = pred_loc.sum() * 0.0

                total_obj += obj_loss
                total_cls += cls_loss
                total_loc += loc_loss

        normalizer = max(total_pos, 1)
        loss_obj = total_obj / normalizer
        loss_cls = total_cls / normalizer
        loss_loc = total_loc / normalizer

        loss_total = self.w_obj * loss_obj + self.w_cls * loss_cls + self.w_loc * loss_loc

        return {
            "loss_obj": loss_obj,
            "loss_cls": loss_cls,
            "loss_loc": loss_loc,
            "loss_total": loss_total,
        }
