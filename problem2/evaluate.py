# problem2/evaluate.py
# -*- coding: utf-8 -*-

import os
from typing import Dict, List

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw


# -------------------------------
# A) Heatmap -> (x,y)
# -------------------------------
def extract_keypoints_from_heatmaps(heatmaps: torch.Tensor) -> torch.Tensor:
    """
    Extract (x, y) coordinates from heatmaps (per-keypoint argmax).

    Args:
        heatmaps: Tensor [B, K, H, W]

    Returns:
        coords: Tensor [B, K, 2]  with normalized coordinates in [0,1],
                order: (x, y)
    """
    assert heatmaps.ndim == 4, "heatmaps must be [B,K,H,W]"
    B, K, H, W = heatmaps.shape

    # flatten to find argmax per heatmap
    hm = heatmaps.view(B, K, H * W)
    idx = hm.argmax(dim=-1)  # [B,K] linear index
    y = (idx // W).float()
    x = (idx % W).float()

    # pixel-center -> normalized [0,1]
    x_norm = (x + 0.5) / float(W)
    y_norm = (y + 0.5) / float(H)

    coords = torch.stack([x_norm, y_norm], dim=-1)  # [B,K,2]
    return coords


# -------------------------------
# B) PCK
# -------------------------------
@torch.no_grad()
def compute_pck(predictions: torch.Tensor,
                ground_truths: torch.Tensor,
                thresholds: List[float],
                normalize_by: str = 'bbox') -> Dict[float, float]:
    """
    Compute PCK at various thresholds.

    Args:
        predictions:  Tensor [N, K, 2]  normalized coords in [0,1]
        ground_truths:Tensor [N, K, 2]  normalized coords in [0,1]
        thresholds:   list of thresholds (fractions of normalization length)
        normalize_by: 'bbox' or 'torso'

    Returns:
        dict{threshold: accuracy_in_[0,1]}
    """
    assert predictions.shape == ground_truths.shape, "preds/gt must have same shape [N,K,2]"
    N, K, _ = predictions.shape
    eps = 1e-6

    # distances in normalized coord space
    d = torch.linalg.norm(predictions - ground_truths, dim=-1)  # [N,K]

    # normalization length per sample (broadcast to [N,1])
    if normalize_by == 'bbox':
        xmin, _ = ground_truths[..., 0].min(dim=1)  # [N]
        xmax, _ = ground_truths[..., 0].max(dim=1)
        ymin, _ = ground_truths[..., 1].min(dim=1)
        ymax, _ = ground_truths[..., 1].max(dim=1)
        diag = torch.sqrt(torch.clamp(xmax - xmin, min=0)**2 +
                          torch.clamp(ymax - ymin, min=0)**2)  # [N]
        norm = (diag + eps).unsqueeze(1)  # [N,1]
    elif normalize_by == 'torso':
        # torso length ≈ distance from head (kp0) to midpoint of two feet (kp3,kp4)
        head = ground_truths[:, 0, :]      # [N,2]
        feet_mid = 0.5 * (ground_truths[:, 3, :] + ground_truths[:, 4, :])  # [N,2]
        torso_len = torch.linalg.norm(head - feet_mid, dim=-1)  # [N]
        norm = (torso_len + eps).unsqueeze(1)  # [N,1]
    else:
        raise ValueError("normalize_by must be 'bbox' or 'torso'.")

    d_norm = d / norm  # [N,K] distances relative to normalization length

    pck_values: Dict[float, float] = {}
    total = float(N * K)
    for t in thresholds:
        correct = (d_norm <= float(t)).sum().item()
        pck_values[float(t)] = correct / total
    return pck_values


# -------------------------------
# C) Plot PCK curves
# -------------------------------
def plot_pck_curves(pck_heatmap: Dict[float, float],
                    pck_regression: Dict[float, float],
                    save_path: str):
    """
    Plot PCK curves comparing both methods.

    Args:
        pck_heatmap:   dict{threshold: acc} for heatmap model
        pck_regression:dict{threshold: acc} for regression model
        save_path:     output PNG path
    """
    # sort thresholds
    th_h, acc_h = zip(*sorted(pck_heatmap.items()))
    th_r, acc_r = zip(*sorted(pck_regression.items()))

    plt.figure(figsize=(6, 4.5))
    plt.plot(th_h, acc_h, marker='o', label='Heatmap')
    plt.plot(th_r, acc_r, marker='s', label='Regression')
    plt.xlabel('Threshold (fraction of normalization length)')
    plt.ylabel('PCK')
    plt.ylim(0.0, 1.0)
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# -------------------------------
# D) Visualization of keypoints
# -------------------------------
def _to_pil_gray(image: torch.Tensor) -> Image.Image:
    """
    Accept [1,H,W] or [H,W] tensor in [0,1] and convert to PIL 'L'.
    """
    if isinstance(image, Image.Image):
        return image.convert('L')
    if not isinstance(image, torch.Tensor):
        raise TypeError("image must be PIL or torch.Tensor")
    if image.ndim == 3 and image.shape[0] == 1:
        arr = (image.clamp(0, 1) * 255).byte().squeeze(0).cpu().numpy()
    elif image.ndim == 2:
        arr = (image.clamp(0, 1) * 255).byte().cpu().numpy()
    else:
        raise ValueError("Expect tensor image shape [1,H,W] or [H,W] in [0,1]")
    return Image.fromarray(arr, mode='L')


def visualize_predictions(image,
                         pred_keypoints: torch.Tensor,
                         gt_keypoints: torch.Tensor,
                         save_path: str):
    """
    Visualize predicted and ground truth keypoints on image.

    Args:
        image:          PIL.Image or Tensor [1,H,W] / [H,W] in [0,1]
        pred_keypoints: Tensor [K,2] normalized coords in [0,1]
        gt_keypoints:   Tensor [K,2] normalized coords in [0,1]
        save_path:      output PNG path
    """
    img = _to_pil_gray(image).convert("RGB")
    W, H = img.size
    draw = ImageDraw.Draw(img)

    # denormalize to pixels
    pk = pred_keypoints.clone().cpu().float()
    gk = gt_keypoints.clone().cpu().float()
    px = (pk[:, 0] * W).tolist()
    py = (pk[:, 1] * H).tolist()
    gx = (gk[:, 0] * W).tolist()
    gy = (gk[:, 1] * H).tolist()

    # draw: GT green, Pred red
    r = 3  # radius
    for x, y in zip(gx, gy):
        draw.ellipse((x - r, y - r, x + r, y + r), outline=(0, 200, 0), width=2)
    for x, y in zip(px, py):
        draw.ellipse((x - r, y - r, x + r, y + r), outline=(220, 0, 0), width=2)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    img.save(save_path)

if __name__ == "__main__":
    import argparse, json
    from torch.utils.data import DataLoader
    from dataset import KeypointDataset, keypoint_collate_fn
    from model   import HeatmapNet, RegressionNet

    parser = argparse.ArgumentParser(description="Evaluate Heatmap vs Regression (PCK)")
    parser.add_argument("--val_images", default="datasets/keypoints/val/images")
    parser.add_argument("--val_ann",    default="datasets/keypoints/val/annotations.json")
    parser.add_argument("--heatmap_ckpt",    default="problem2/results/heatmap_model.pth")
    parser.add_argument("--regression_ckpt", default="problem2/results/regression_model.pth")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--thresholds", default="0.02,0.04,0.06,0.08,0.10,0.12,0.14,0.16,0.18,0.20")
    parser.add_argument("--normalize_by", choices=["bbox","torso"], default="bbox")
    parser.add_argument("--out_dir", default="problem2/results")
    args = parser.parse_args()

    thresholds = [float(x) for x in args.thresholds.split(",")]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    
    val_ds = KeypointDataset(args.val_images, args.val_ann, output_type="regression")
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, pin_memory=True, collate_fn=keypoint_collate_fn)

   
    hm_net = HeatmapNet(num_keypoints=5).to(device)
    hm_net.load_state_dict(torch.load(args.heatmap_ckpt, map_location=device))
    hm_net.eval()

    rg_net = RegressionNet(num_keypoints=5).to(device)
    rg_net.load_state_dict(torch.load(args.regression_ckpt, map_location=device))
    rg_net.eval()

    preds_h, preds_r, gts = [], [], []
    samp_images, samp_h, samp_r, samp_g = [], [], [], []
    with torch.no_grad():
        for images, targets in val_loader:
            images = images.to(device)
            gt = targets.view(targets.shape[0], 5, 2).to(device)

            out_h = hm_net(images)                              # [B,5,64,64]
            pred_h = extract_keypoints_from_heatmaps(out_h)     # [B,5,2] (norm)

            out_r = rg_net(images)                               # [B,10]
            pred_r = out_r.view(out_r.shape[0], 5, 2)            # [B,5,2] (norm)

            preds_h.append(pred_h.cpu()); preds_r.append(pred_r.cpu()); gts.append(gt.cpu())


            need = max(0, 8 - len(samp_images))
            if need > 0:
                take = min(images.size(0), need)
                for b in range(take):
                    samp_images.append(images[b].detach().cpu())
                    samp_h.append(pred_h[b].detach().cpu())
                    samp_r.append(pred_r[b].detach().cpu())
                    samp_g.append(gt[b].detach().cpu())

    preds_h = torch.cat(preds_h, dim=0)
    preds_r = torch.cat(preds_r, dim=0)
    gts     = torch.cat(gts,     dim=0)


    os.makedirs(os.path.join(args.out_dir, "visualizations"), exist_ok=True)
    pck_h = compute_pck(preds_h, gts, thresholds, normalize_by=args.normalize_by)
    pck_r = compute_pck(preds_r, gts, thresholds, normalize_by=args.normalize_by)
    plot_pck_curves(pck_h, pck_r, os.path.join(args.out_dir, "visualizations", "pck.png"))

  
    vis_samp_dir = os.path.join(args.out_dir, "visualizations", "samples")
    os.makedirs(vis_samp_dir, exist_ok=True)
    for i, (im, kh, kr, kg) in enumerate(zip(samp_images, samp_h, samp_r, samp_g)):
        visualize_predictions(im, kh, kg, os.path.join(vis_samp_dir, f"sample_{i:02d}_heatmap.png"))
        visualize_predictions(im, kr, kg, os.path.join(vis_samp_dir, f"sample_{i:02d}_regression.png"))

    # 保存 JSON
    with open(os.path.join(args.out_dir, "pck.json"), "w", encoding="utf-8") as f:
        json.dump({"thresholds": thresholds,
                   "heatmap": {str(k): v for k, v in pck_h.items()},
                   "regression": {str(k): v for k, v in pck_r.items()},
                   "normalize_by": args.normalize_by}, f, indent=2)

    print("PCK(heatmap):   ", pck_h)
    print("PCK(regression):", pck_r)
    print("Saved to:", os.path.join(args.out_dir, "visualizations", "pck.png"))

