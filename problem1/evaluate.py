# problem1/evaluate.py
# -*- coding: utf-8 -*-
"""
Part F: Evaluation and Visualization
- compute_ap:      Average Precision for a single class
- visualize_detections: draw predictions & ground truths on image
- analyze_scale_performance: per-scale detection stats & a simple visualization

Assumptions:
- Model outputs per scale follow Part B: [B, A*(5+C), H, W]
- Box regression coding follows Part D (tx,ty,tw,th vs anchor (cx,cy,w,h))
- Anchors per level follow Part C and are passed in the same order as predictions.
"""

import os
import json
import argparse
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image, ImageDraw, ImageFont

from dataset import ShapeDetectionDataset, detection_collate_fn
from model import MultiScaleDetector
from utils import compute_iou, generate_anchors  # reuse IoU and anchor generator


# ---------------------------
# Helpers: box conversions
# ---------------------------
def _xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    """Convert [x1,y1,x2,y2] -> [cx,cy,w,h]."""
    x1, y1, x2, y2 = boxes.unbind(-1)
    w = (x2 - x1).clamp(min=1e-6)
    h = (y2 - y1).clamp(min=1e-6)
    cx = x1 + 0.5 * w
    cy = y1 + 0.5 * h
    return torch.stack([cx, cy, w, h], dim=-1)


def _cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """Convert [cx,cy,w,h] -> [x1,y1,x2,y2]."""
    cx, cy, w, h = boxes.unbind(-1)
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    return torch.stack([x1, y1, x2, y2], dim=-1)


def _decode_boxes(anchors_xyxy: torch.Tensor, deltas: torch.Tensor) -> torch.Tensor:
    """
    Decode (tx,ty,tw,th) relative to anchors in xyxy.
    anchors_xyxy: [N,4], deltas: [N,4]
    """
    a = _xyxy_to_cxcywh(anchors_xyxy)
    tx, ty, tw, th = deltas.unbind(-1)
    cx = tx * a[:, 2] + a[:, 0]
    cy = ty * a[:, 3] + a[:, 1]
    w = torch.exp(tw) * a[:, 2]
    h = torch.exp(th) * a[:, 3]
    return _cxcywh_to_xyxy(torch.stack([cx, cy, w, h], dim=-1))


def _align_anchors_to_preds(anchors_level: torch.Tensor, H: int, W: int, A: int) -> torch.Tensor:
    """
    Convert anchors to location-major order (for each spatial location, list its A anchors).
    Must match how loss aligns predictions.
    """
    N = anchors_level.shape[0]
    assert N == H * W * A, f"Anchor count ({N}) must equal H*W*A ({H*W*A})."
    a = anchors_level.view(A, H * W, 4).permute(1, 0, 2).reshape(N, 4)
    return a


def _nms(boxes: torch.Tensor, scores: torch.Tensor, iou_thr: float = 0.5) -> torch.Tensor:
    """
    A simple class-agnostic NMS. Returns indices to keep.
    """
    if boxes.numel() == 0:
        return boxes.new_zeros((0,), dtype=torch.long)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)

    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0].item()
        keep.append(i)
        if order.numel() == 1:
            break
        rest = order[1:]
        xx1 = torch.maximum(x1[i], x1[rest])
        yy1 = torch.maximum(y1[i], y1[rest])
        xx2 = torch.minimum(x2[i], x2[rest])
        yy2 = torch.minimum(y2[i], y2[rest])

        w = (xx2 - xx1).clamp(min=0)
        h = (yy2 - yy1).clamp(min=0)
        inter = w * h
        iou = inter / (areas[i] + areas[rest] - inter + 1e-6)
        idx = (iou <= iou_thr).nonzero(as_tuple=False).squeeze(1)
        order = rest[idx]
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


# ---------------------------
# Decoding predictions
# ---------------------------
def decode_batch(
    preds_per_level: List[torch.Tensor],
    anchors_per_level: List[torch.Tensor],
    num_classes: int,
    score_threshold: float = 0.30,
    nms_iou: float = 0.5,
) -> List[Dict[str, torch.Tensor]]:
    """
    Decode raw per-level predictions into final boxes/scores/labels per image.

    Args:
        preds_per_level: list of 3 tensors [B, A*(5+C), H, W]
        anchors_per_level: list of 3 tensors [H*W*A, 4] aligned with preds (per level)
        num_classes: number of classes C
        score_threshold: filter low-confidence predictions by obj * cls_prob
        nms_iou: IoU threshold for per-class NMS

    Returns:
        A list (length B) with dict {"boxes","scores","labels","scales"} on each image.
    """
    B = preds_per_level[0].shape[0]
    C = num_classes
    out = []

    for b in range(B):
        all_boxes, all_scores, all_labels, all_scales = [], [], [], []
        for l, (pred, anchors_level) in enumerate(zip(preds_per_level, anchors_per_level)):
            _, ch, H, W = pred.shape
            A = ch // (5 + C)
            pred_l = pred[b].view(A, (5 + C), H, W).permute(2, 3, 0, 1).contiguous()  # [H,W,A,5+C]
            pred_l = pred_l.view(H * W * A, 5 + C)  # [N,5+C]

            anchors_l = _align_anchors_to_preds(anchors_level, H, W, A)  # [N,4]

            loc = pred_l[:, :4]
            obj_logit = pred_l[:, 4]
            cls_logit = pred_l[:, 5:]  # [N,C]

            obj = torch.sigmoid(obj_logit)
            cls_prob = F.softmax(cls_logit, dim=-1)
            cls_score, cls_label = cls_prob.max(dim=-1)
            score = obj * cls_score

            keep = score >= score_threshold
            if not keep.any():
                continue

            deltas = loc[keep]
            boxes = _decode_boxes(anchors_l[keep], deltas)
            k_scores = score[keep]
            k_labels = cls_label[keep]

            # per-class NMS
            for c in range(C):
                mask_c = (k_labels == c)
                if mask_c.any():
                    kb = boxes[mask_c]
                    ks = k_scores[mask_c]
                    keep_idx = _nms(kb, ks, iou_thr=nms_iou)
                    all_boxes.append(kb[keep_idx])
                    all_scores.append(ks[keep_idx])
                    all_labels.append(torch.full((keep_idx.numel(),), c, dtype=torch.long, device=kb.device))
                    all_scales.append(torch.full((keep_idx.numel(),), l, dtype=torch.long, device=kb.device))

        if len(all_boxes) == 0:
            out.append({
                "boxes": torch.zeros((0, 4)),
                "scores": torch.zeros((0,)),
                "labels": torch.zeros((0,), dtype=torch.long),
                "scales": torch.zeros((0,), dtype=torch.long),
            })
        else:
            out.append({
                "boxes": torch.cat(all_boxes, dim=0),
                "scores": torch.cat(all_scores, dim=0),
                "labels": torch.cat(all_labels, dim=0),
                "scales": torch.cat(all_scales, dim=0),
            })
    return out


# ---------------------------
# 1) Average Precision
# ---------------------------
def compute_ap(predictions: List[Dict], ground_truths: List[Dict], iou_threshold: float = 0.5) -> float:
    """
    Compute Average Precision for a single class.

    Args:
        predictions: list of dicts, each with:
            {
              "image_id": int,
              "boxes": Tensor[K,4] (xyxy),
              "scores": Tensor[K]
            }
            IMPORTANT: This list must already be filtered to the SINGLE class of interest.
        ground_truths: list of dicts, each with:
            {
              "image_id": int,
              "boxes": Tensor[M,4] (xyxy)
            }
            IMPORTANT: Also filtered to the SINGLE class of interest.
        iou_threshold: float

    Returns:
        ap: float (area under precision-recall curve)
    """
    # flatten predictions
    all_boxes = []
    all_scores = []
    all_img_ids = []
    for p in predictions:
        if p["boxes"].numel() == 0:
            continue
        all_boxes.append(p["boxes"])
        all_scores.append(p["scores"])
        all_img_ids.extend([p["image_id"]] * p["boxes"].shape[0])

    if len(all_boxes) == 0:
        return 0.0

    # Convert everything to CPU (and detach) to avoid device mismatch
    boxes = torch.cat(all_boxes, dim=0).detach().cpu()
    scores = torch.cat(all_scores, dim=0).detach().cpu()
    img_ids = torch.tensor(all_img_ids, dtype=torch.long)  # CPU

    # sort by score desc
    order = scores.argsort(descending=True)
    boxes = boxes[order]
    scores = scores[order]
    img_ids = img_ids[order]

    # GT bookkeeping: image_id -> matched flags (CPU)
    gt_by_img: Dict[int, torch.Tensor] = {}
    gt_boxes_by_img: Dict[int, torch.Tensor] = {}
    total_gt = 0
    for g in ground_truths:
        mid = int(g["image_id"])
        b = g["boxes"].detach().cpu()
        gt_boxes_by_img[mid] = b
        gt_by_img[mid] = torch.zeros((b.shape[0],), dtype=torch.bool)
        total_gt += int(b.shape[0])

    if total_gt == 0:
        return 0.0

    tps = []
    fps = []
    for i in range(boxes.shape[0]):
        img = int(img_ids[i])
        box = boxes[i].unsqueeze(0)  # [1,4]
        gtb = gt_boxes_by_img.get(img, None)
        if gtb is None or gtb.numel() == 0:
            # no GT on this image
            tps.append(0.0)
            fps.append(1.0)
            continue

        ious = compute_iou(box, gtb).squeeze(0)  # [M] (both on CPU)
        max_iou, j = ious.max(dim=0)
        if max_iou.item() >= iou_threshold and not gt_by_img[img][j]:
            # true positive and mark the GT as matched
            tps.append(1.0)
            fps.append(0.0)
            gt_by_img[img][j] = True
        else:
            fps.append(1.0)
            tps.append(0.0)

    tps = torch.tensor(tps).cumsum(dim=0)
    fps = torch.tensor(fps).cumsum(dim=0)
    recalls = tps / float(total_gt)
    precisions = tps / torch.clamp(tps + fps, min=1e-8)

    # AP by numeric integration over PR curve
    # standard trick: make precision monotonically decreasing w.r.t recall
    mrec = torch.cat([torch.tensor([0.0]), recalls, torch.tensor([1.0])])
    mpre = torch.cat([torch.tensor([0.0]), precisions, torch.tensor([0.0])])
    for i in range(mpre.shape[0] - 2, -1, -1):
        mpre[i] = torch.maximum(mpre[i], mpre[i + 1])

    # find points where recall changes
    idx = (mrec[1:] != mrec[:-1]).nonzero(as_tuple=False).squeeze(1)
    ap = float(torch.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]).item())
    return ap


# ---------------------------
# 2) Visualization
# ---------------------------
def visualize_detections(image, predictions: Dict, ground_truths: Dict, save_path: str):
    """
    Visualize predictions and ground truth boxes.

    Args:
        image: PIL.Image or Tensor [3,H,W] in [0,1]
        predictions: {"boxes": Tensor[P,4], "labels": Tensor[P], "scores": Tensor[P]}
        ground_truths: {"boxes": Tensor[G,4], "labels": Tensor[G]}
        save_path: where to save the visualized image
    """
    # prepare image
    if isinstance(image, torch.Tensor):
        if image.ndim == 3 and image.shape[0] == 3:
            img = (image.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
            image = Image.fromarray(img)
        else:
            raise ValueError("Tensor image must be [3,H,W] in [0,1].")
    elif isinstance(image, Image.Image):
        pass
    else:
        raise TypeError("image must be PIL.Image or CHW Tensor.")

    draw = ImageDraw.Draw(image)
    # optional font
    try:
        font = ImageFont.truetype("Arial.ttf", 12)
    except Exception:
        font = ImageFont.load_default()

    # draw GT (green)
    g_boxes = ground_truths.get("boxes", torch.zeros((0, 4))).detach().cpu()
    g_labels = ground_truths.get("labels", torch.zeros((0,), dtype=torch.long)).detach().cpu()
    for b, lb in zip(g_boxes, g_labels):
        x1, y1, x2, y2 = [float(v) for v in b]
        draw.rectangle([x1, y1, x2, y2], outline=(0, 200, 0), width=2)
        draw.text((x1 + 2, y1 + 2), f"GT:{int(lb)}", fill=(0, 200, 0), font=font)

    # draw predictions (red)
    p_boxes = predictions.get("boxes", torch.zeros((0, 4))).detach().cpu()
    p_labels = predictions.get("labels", torch.zeros((0,), dtype=torch.long)).detach().cpu()
    p_scores = predictions.get("scores", torch.zeros((0,))).detach().cpu()
    for b, lb, sc in zip(p_boxes, p_labels, p_scores):
        x1, y1, x2, y2 = [float(v) for v in b]
        draw.rectangle([x1, y1, x2, y2], outline=(220, 0, 0), width=2)
        draw.text((x1 + 2, y1 + 2), f"P:{int(lb)} {float(sc):.2f}", fill=(220, 0, 0), font=font)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    image.save(save_path)


def visualize_anchor_coverage(
    sample_image_path: str,
    anchors_per_level: List[torch.Tensor],
    save_path_all: str,
    save_paths_per_level: Optional[List[str]] = None,
    max_anchors_per_level: int = 400,
):
    """
    Visualize anchor coverage on a sample image (combined and per-level).
    Each scale uses a distinct color.
    """
    img_all = Image.open(sample_image_path).convert("RGB")
    W, H = img_all.size
    draw_all = ImageDraw.Draw(img_all)
    colors = [(220, 0, 0), (0, 160, 0), (0, 90, 220)]  # per level

    # combined
    for l, anchors in enumerate(anchors_per_level):
        a = anchors.detach().cpu()
        n = a.shape[0]
        idx = torch.randperm(n)[: min(max_anchors_per_level, n)]
        a = a[idx]
        for i in range(a.shape[0]):
            x1, y1, x2, y2 = [float(v) for v in a[i]]
            if x2 <= 0 or y2 <= 0 or x1 >= W or y1 >= H:
                continue
            draw_all.rectangle([x1, y1, x2, y2], outline=colors[l], width=1)

    os.makedirs(os.path.dirname(save_path_all), exist_ok=True)
    img_all.save(save_path_all)

    # per-level
    if save_paths_per_level:
        for l, anchors in enumerate(anchors_per_level):
            img = Image.open(sample_image_path).convert("RGB")
            draw = ImageDraw.Draw(img)
            a = anchors.detach().cpu()
            n = a.shape[0]
            idx = torch.randperm(n)[: min(max_anchors_per_level, n)]
            a = a[idx]
            for i in range(a.shape[0]):
                x1, y1, x2, y2 = [float(v) for v in a[i]]
                if x2 <= 0 or y2 <= 0 or x1 >= W or y1 >= H:
                    continue
                draw.rectangle([x1, y1, x2, y2], outline=colors[l], width=1)
            img.save(save_paths_per_level[l])


# ---------------------------
# 3) Scale Analysis
# ---------------------------
@torch.no_grad()
def analyze_scale_performance(
    model,
    dataloader,
    anchors_per_level: List[torch.Tensor],
    score_threshold: float = 0.30,
    nms_iou: float = 0.5,
    match_iou: float = 0.5,
    results_dir: str = "results",
    num_classes: int = 3,
):
    """
    Analyze which scales detect which object sizes/classes.

    Produces:
      - results/scale_stats.json  (counts per scale x class)
      - results/visualizations/scale_specialization.png (simple bar-like visualization)

    Returns:
      stats: Dict with per-scale counts
    """
    device = next(model.parameters()).device
    model.eval()
    C = num_classes
    L = len(anchors_per_level)

    # per-scale true positives per class
    tp_counts = torch.zeros((L, C), dtype=torch.long)
    # per-scale prediction totals per class (after NMS & threshold)
    pred_counts = torch.zeros((L, C), dtype=torch.long)

    for images, targets in dataloader:
        images = images.to(device)
        preds = model(images)  # list of 3 tensors
        decoded = decode_batch(preds, [a.to(device) for a in anchors_per_level], num_classes=C,
                               score_threshold=score_threshold, nms_iou=nms_iou)

        # match decoded predictions to GT per image
        for dec, tgt in zip(decoded, targets):
            # move GT to the same device to avoid device mismatch in IoU
            gb = tgt["boxes"].to(device)
            gl = tgt["labels"].to(device)

            pb, ps, pl, sc = dec["boxes"], dec["scores"], dec["labels"], dec["scales"]
            if gb.numel() == 0 or pb.numel() == 0:
                continue

            # For each class, match predictions to GT via IoU >= match_iou
            for c in range(C):
                mask_p = (pl == c)
                if not mask_p.any():
                    continue
                boxes_p = pb[mask_p]
                scores_p = ps[mask_p]
                scales_p = sc[mask_p]

                mask_g = (gl == c)
                if not mask_g.any():
                    continue
                boxes_g = gb[mask_g]

                order = scores_p.argsort(descending=True)
                boxes_p = boxes_p[order]
                scales_p = scales_p[order]

                matched_g = torch.zeros((boxes_g.shape[0],), dtype=torch.bool, device=boxes_g.device)
                for bi in range(boxes_p.shape[0]):
                    ious = compute_iou(boxes_p[bi].unsqueeze(0), boxes_g).squeeze(0)
                    max_iou, gj = ious.max(dim=0)
                    if max_iou.item() >= match_iou and not matched_g[gj]:
                        tp_counts[scales_p[bi].item(), c] += 1
                        matched_g[gj] = True
                    pred_counts[scales_p[bi].item(), c] += 1

    # save stats
    os.makedirs(results_dir, exist_ok=True)
    vis_dir = os.path.join(results_dir, "visualizations")
    os.makedirs(vis_dir, exist_ok=True)

    stats = {
        "tp_counts": tp_counts.tolist(),
        "pred_counts": pred_counts.tolist(),
        "scales": [f"scale{s+1}" for s in range(L)],
        "classes": ["class0", "class1", "class2"],  # adapt to your label semantics if needed
        "notes": "tp_counts = matched true positives (per scale x class); pred_counts = surviving predictions (post-threshold and NMS).",
    }
    with open(os.path.join(results_dir, "scale_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    # simple bar-like visualization using PIL
    W, H = 760, 340
    img = Image.new("RGB", (W, H), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("Arial.ttf", 14)
    except Exception:
        font = ImageFont.load_default()

    margin = 50
    chart_w = W - 2 * margin
    chart_h = H - 2 * margin
    max_val = int(max(1, tp_counts.max().item()))
    group_w = chart_w / L
    bar_w = group_w / (C + 2)  # spacing
    colors = [(220, 0, 0), (0, 140, 0), (0, 90, 220)]

    # axes
    draw.line((margin, H - margin, W - margin, H - margin), fill=(0, 0, 0), width=2)
    draw.line((margin, margin, margin, H - margin), fill=(0, 0, 0), width=2)
    draw.text((margin, margin - 20), "TP per Scale x Class", fill=(0, 0, 0), font=font)

    # bars
    for s in range(L):
        group_x0 = margin + s * group_w
        draw.text((group_x0 + 5, H - margin + 5), stats["scales"][s], fill=(0, 0, 0), font=font)
        for c in range(C):
            v = int(tp_counts[s, c].item())
            h = 0 if max_val == 0 else (v / max_val) * (chart_h - 10)
            x0 = group_x0 + (c + 1) * bar_w
            x1 = x0 + bar_w
            y1 = H - margin
            y0 = y1 - h
            draw.rectangle([x0, y0, x1, y1], fill=colors[c])
            draw.text((x0, y0 - 16), f"c{c}:{v}", fill=(0, 0, 0), font=font)

    img.save(os.path.join(vis_dir, "scale_specialization.png"))
    return stats


# ---------------------------
# CLI: end-to-end evaluation & visualization
# ---------------------------
@torch.no_grad()
def _build_anchors_from_model(model, device, image_size=224) -> List[torch.Tensor]:
    """Infer feature map sizes from a forward pass and build anchors accordingly."""
    dummy = torch.zeros(1, 3, image_size, image_size, device=device)
    p1, p2, p3 = model(dummy)
    fm_sizes = [(p1.shape[2], p1.shape[3]),
                (p2.shape[2], p2.shape[3]),
                (p3.shape[2], p3.shape[3])]
    anchor_scales = [
        [16, 24, 32],    # for ~56x56
        [48, 64, 96],    # for ~28x28
        [96, 128, 192],  # for ~14x14
    ]
    anchors_per_level = generate_anchors(fm_sizes, anchor_scales, image_size=image_size, clamp=False)
    return [a.to(device) for a in anchors_per_level]


def _maybe_get_image_path(ds: ShapeDetectionDataset, index: int, image_dir_fallback: str) -> Optional[str]:
    """
    Try to get original image path from dataset; fall back to listing image_dir.
    Assumes dataset keeps a list like ds.img_paths; if not, we fallback.
    """
    if hasattr(ds, "img_paths"):
        paths = getattr(ds, "img_paths")
        if isinstance(paths, list) and index < len(paths):
            return paths[index]
    # fallback: pick any image in folder (best-effort)
    for fn in sorted(os.listdir(image_dir_fallback)):
        if fn.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            return os.path.join(image_dir_fallback, fn)
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", required=True, help="validation/test image folder")
    parser.add_argument("--ann_file",  required=True, help="COCO-style json for validation/test")
    parser.add_argument("--ckpt",      required=True, help="path to model weights, e.g., results/best_model.pth")
    parser.add_argument("--results_dir", default="results", help="output directory (figures/json)")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--score_thr",  type=float, default=0.30)
    parser.add_argument("--nms_iou",    type=float, default=0.5)
    parser.add_argument("--match_iou",  type=float, default=0.5)
    parser.add_argument("--vis_count",  type=int, default=10, help="save N detection visualizations")
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    vis_dir = os.path.join(args.results_dir, "visualizations")
    os.makedirs(vis_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = (device.type == "cuda")

    # 1) Dataset / DataLoader
    ds = ShapeDetectionDataset(args.image_dir, args.ann_file, transform=None)
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=2 if use_cuda else 0,
        pin_memory=use_cuda, collate_fn=detection_collate_fn
    )

    # 2) Model & weights
    num_classes, num_anchors = 3, 3  # per assignment
    model = MultiScaleDetector(num_classes=num_classes, num_anchors=num_anchors).to(device)
    state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()

    # 3) Anchors (aligned with current model outputs)
    anchors_per_level = _build_anchors_from_model(model, device, image_size=224)

    # 4) Anchor coverage visualization (combined + per-level)
    sample_path = _maybe_get_image_path(ds, 0, args.image_dir)
    if sample_path is not None:
        visualize_anchor_coverage(
            sample_path,
            anchors_per_level,
            save_path_all=os.path.join(vis_dir, "anchor_coverage_all.png"),
            save_paths_per_level=[
                os.path.join(vis_dir, "anchor_coverage_scale1.png"),
                os.path.join(vis_dir, "anchor_coverage_scale2.png"),
                os.path.join(vis_dir, "anchor_coverage_scale3.png"),
            ],
            max_anchors_per_level=400
        )

    # 5) Decode all predictions once; collect per-image outputs for AP and visualization
    all_decoded = []
    all_targets = []

    for images, targets in loader:
        images = images.to(device)
        preds = model(images)
        decoded = decode_batch(preds, anchors_per_level, num_classes=num_classes,
                               score_threshold=args.score_thr, nms_iou=args.nms_iou)
        all_decoded.extend(decoded)
        all_targets.extend(targets)

    # 6) Save detection visualizations for the first N images
    for idx in range(min(args.vis_count, len(all_decoded))):
        pred_b = all_decoded[idx]
        gt_b = all_targets[idx]
        img_path = _maybe_get_image_path(ds, idx, args.image_dir)
        if img_path is not None and os.path.exists(img_path):
            img = Image.open(img_path).convert("RGB")
        else:
            img, _ = ds[idx]  # fall back to tensor image
        out_path = os.path.join(vis_dir, f"det_vis_{idx:02d}.png")
        visualize_detections(img, pred_b, gt_b, out_path)

    # 7) Compute per-class AP and mAP (IoU=0.5)
    C = num_classes
    gt_by_class: List[List[Dict]] = [[] for _ in range(C)]
    pred_by_class: List[List[Dict]] = [[] for _ in range(C)]

    for img_id, (pred, gt) in enumerate(zip(all_decoded, all_targets)):
        # GT per class
        for c in range(C):
            mask_g = (gt["labels"] == c)
            boxes_g = gt["boxes"][mask_g] if mask_g.any() else torch.zeros((0, 4))
            gt_by_class[c].append({"image_id": img_id, "boxes": boxes_g})

        # Predictions per class
        for c in range(C):
            mask_p = (pred["labels"] == c)
            boxes_p = pred["boxes"][mask_p] if mask_p.any() else torch.zeros((0, 4))
            scores_p = pred["scores"][mask_p] if mask_p.any() else torch.zeros((0,))
            pred_by_class[c].append({"image_id": img_id, "boxes": boxes_p, "scores": scores_p})

    ap_results = {}
    for c in range(C):
        ap_c = compute_ap(pred_by_class[c], gt_by_class[c], iou_threshold=0.5)
        ap_results[f"AP_class_{c}"] = ap_c
    ap_results["mAP"] = sum(ap_results.values()) / max(1, C)

    with open(os.path.join(args.results_dir, "ap_results.json"), "w", encoding="utf-8") as f:
        json.dump(ap_results, f, indent=2)

    print("Per-class AP and mAP (IoU=0.5):")
    print(json.dumps(ap_results, indent=2))

    # 8) Scale specialization analysis (counts + bar plot)
    stats = analyze_scale_performance(
        model, loader, anchors_per_level,
        score_threshold=args.score_thr,
        nms_iou=args.nms_iou,
        match_iou=args.match_iou,
        results_dir=args.results_dir,
        num_classes=num_classes,
    )
    print("[OK] scale_stats.json & scale_specialization.png saved in", args.results_dir)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
