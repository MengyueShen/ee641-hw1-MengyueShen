# problem2/baseline.py
# -*- coding: utf-8 -*-
"""
Problem 2 · Part E: Comparative Analysis
- Ablation on heatmap size, Gaussian sigma, and skip connections
- Failure case mining between Heatmap (heatmap regression) and Regression (direct coords)

Conventions:
- We assume your project layout:
    problem2/
      ├── dataset.py  (KeypointDataset, keypoint_collate_fn)
      ├── model.py    (HeatmapNet, RegressionNet)
      ├── evaluate.py (extract_keypoints_from_heatmaps, visualize_predictions, compute_pck[if needed])
      └── results/
- Results will be saved under problem2/results/
"""

import os
import json
from typing import Dict, List, Tuple, Union

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# local deps
from dataset import KeypointDataset, keypoint_collate_fn
from model import HeatmapNet, RegressionNet
from evaluate import extract_keypoints_from_heatmaps, visualize_predictions
from evaluate import compute_pck as compute_pck_fn  # optional for summaries
import matplotlib.pyplot as plt


# ================================================================
# Utilities
# ================================================================
def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def _train_one_heatmap_experiment(
    train_image_dir: str,
    train_ann_file: str,
    val_image_dir: str,
    val_ann_file: str,
    model: nn.Module,
    heatmap_size: int,
    sigma: float,
    run_name: str,
    results_root: str,
    num_epochs: int = 20,
    batch_size: int = 32,
) -> Dict:
    """
    Train a Heatmap-like model with specific heatmap_size and sigma.
    - If model output size != heatmap_size, we bilinear-resize preds before MSE.

    Returns a dict with best_val, history, ckpt_path.
    """
    device = _device()
    model = model.to(device)
    model.train()

    # datasets/loaders
    train_ds = KeypointDataset(train_image_dir, train_ann_file, output_type="heatmap",
                               heatmap_size=heatmap_size, sigma=sigma)
    val_ds = KeypointDataset(val_image_dir, val_ann_file, output_type="heatmap",
                             heatmap_size=heatmap_size, sigma=sigma)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=True, collate_fn=keypoint_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=0, pin_memory=True, collate_fn=keypoint_collate_fn)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    best_val = float("inf")
    history = []

    # paths
    run_dir = os.path.join(results_root, run_name)
    _ensure_dir(run_dir)
    ckpt_path = os.path.join(run_dir, f"{run_name}.pth")
    log_path = os.path.join(run_dir, f"{run_name}.json")

    def _run_epoch(loader, train: bool):
        if train:
            model.train()
        else:
            model.eval()
        total = 0.0
        n = 0
        with torch.set_grad_enabled(train):
            for images, targets in loader:
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)  # [B,5,Hm,Wm]
                preds = model(images)  # [B,5,?,?] (expected 64x64, but we won't assume)
                if preds.shape[-2:] != targets.shape[-2:]:
                    preds = torch.nn.functional.interpolate(
                        preds, size=targets.shape[-2:], mode="bilinear", align_corners=False
                    )
                loss = criterion(preds, targets)
                if train:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                total += float(loss.item())
                n += 1
        return total / max(n, 1)

    for epoch in range(1, num_epochs + 1):
        tr = _run_epoch(train_loader, True)
        va = _run_epoch(val_loader, False)
        history.append({"epoch": epoch, "train_loss": tr, "val_loss": va})
        print(f"[{run_name}][Epoch {epoch:02d}] train={tr:.6f} val={va:.6f}")
        if va < best_val:
            best_val = va
            torch.save(model.state_dict(), ckpt_path)
        # write log incrementally
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump({"history": history, "best_val": best_val}, f, indent=2)

    return {"best_val": best_val, "history": history, "ckpt_path": ckpt_path, "log_path": log_path}


# ================================================================
# No-skip variant for ablation
# ================================================================
class NoSkipHeatmapNet(nn.Module):
    """
    A heatmap network sharing the same encoder capacity as HeatmapNet,
    but WITHOUT skip connections in the decoder.
    Decoder upsamples sequentially:
       256->128 (8->16), 128->64 (16->32), 64->32 (32->64), out->K
    """
    def __init__(self, num_keypoints: int = 5):
        super().__init__()
        # Reuse the Encoder definition from original HeatmapNet by importing modules
        # but since Encoder is inside model.py, we'll inline a lightweight encoder here.
        from model import Encoder  # local import to avoid circular issues
        self.encoder = Encoder()
        self.deconv4 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.deconv3 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.deconv2 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.out_head = nn.Conv2d(32, num_keypoints, kernel_size=1, stride=1, padding=0)

        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        p2, p3, p4 = self.encoder(x)   # only p4 used directly
        d4 = self.deconv4(p4)          # [B,128,16,16]
        d3 = self.deconv3(d4)          # [B,64,32,32]
        d2 = self.deconv2(d3)          # [B,32,64,64]
        out = self.out_head(d2)        # [B,K,64,64]
        return out


# ================================================================
# Part E · 1) Ablation
# ================================================================
def ablation_study(dataset: Dict[str, str], model_class=HeatmapNet):
    """
    Conduct ablation studies on key hyperparameters.

    Args:
      dataset: dict with keys:
        {
          "train_image_dir": "...",
          "train_ann_file":  "...",
          "val_image_dir":   "...",
          "val_ann_file":    "..."
        }
      model_class: heatmap model class (default: HeatmapNet)

    Experiments:
      (A) Heatmap size: 32 vs 64 vs 128  (sigma fixed to 2.0)
      (B) Gaussian sigma: 1.0 / 2.0 / 3.0 / 4.0 (heatmap_size fixed to 64)
      (C) Skip connections: with (HeatmapNet) vs without (NoSkipHeatmapNet)

    Saves:
      - Per-run logs & checkpoints under problem2/results/ablation_runs/<run_name>/
      - A summary JSON at problem2/results/ablation_results.json
      - A bar chart of best val losses at problem2/results/ablation_summary.png
    """
    assert set(dataset.keys()) >= {
        "train_image_dir", "train_ann_file", "val_image_dir", "val_ann_file"
    }

    results_root = os.path.join("problem2", "results", "ablation_runs")
    _ensure_dir(results_root)
    summary = {"heatmap_size": {}, "sigma": {}, "skip": {}}

    # (A) Heatmap resolution
    for hm_size in [32, 64, 128]:
        run_name = f"size{hm_size}_sigma2.0_skipON"
        model = model_class(num_keypoints=5)
        r = _train_one_heatmap_experiment(
            dataset["train_image_dir"], dataset["train_ann_file"],
            dataset["val_image_dir"], dataset["val_ann_file"],
            model=model, heatmap_size=hm_size, sigma=2.0,
            run_name=run_name, results_root=results_root, num_epochs=20, batch_size=32
        )
        summary["heatmap_size"][str(hm_size)] = r["best_val"]

    # (B) Gaussian sigma
    for s in [1.0, 2.0, 3.0, 4.0]:
        run_name = f"size64_sigma{s}_skipON"
        model = model_class(num_keypoints=5)
        r = _train_one_heatmap_experiment(
            dataset["train_image_dir"], dataset["train_ann_file"],
            dataset["val_image_dir"], dataset["val_ann_file"],
            model=model, heatmap_size=64, sigma=float(s),
            run_name=run_name, results_root=results_root, num_epochs=20, batch_size=32
        )
        summary["sigma"][str(s)] = r["best_val"]

    # (C) Skip connections ON vs OFF
    # ON: HeatmapNet
    r_on = _train_one_heatmap_experiment(
        dataset["train_image_dir"], dataset["train_ann_file"],
        dataset["val_image_dir"], dataset["val_ann_file"],
        model=model_class(num_keypoints=5), heatmap_size=64, sigma=2.0,
        run_name="size64_sigma2.0_skipON", results_root=results_root, num_epochs=20, batch_size=32
    )
    # OFF: NoSkipHeatmapNet
    r_off = _train_one_heatmap_experiment(
        dataset["train_image_dir"], dataset["train_ann_file"],
        dataset["val_image_dir"], dataset["val_ann_file"],
        model=NoSkipHeatmapNet(num_keypoints=5), heatmap_size=64, sigma=2.0,
        run_name="size64_sigma2.0_skipOFF", results_root=results_root, num_epochs=20, batch_size=32
    )
    summary["skip"] = {"on": r_on["best_val"], "off": r_off["best_val"]}

    # Save summary JSON
    results_dir = os.path.join("problem2", "results")
    _ensure_dir(results_dir)
    with open(os.path.join(results_dir, "ablation_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Draw a quick bar summary (best val MSE ↓)
    plt.figure(figsize=(8, 4.5))
    # subplot 1: heatmap size
    plt.subplot(1, 3, 1)
    x = [32, 64, 128]
    y = [summary["heatmap_size"][str(k)] for k in x]
    plt.bar([str(k) for k in x], y); plt.title("Best Val vs Heatmap Size"); plt.ylabel("MSE↓")

    # subplot 2: sigma
    plt.subplot(1, 3, 2)
    x2 = [1.0, 2.0, 3.0, 4.0]
    y2 = [summary["sigma"][str(k)] for k in x2]
    plt.bar([str(k) for k in x2], y2); plt.title("Best Val vs Sigma")

    # subplot 3: skip
    plt.subplot(1, 3, 3)
    plt.bar(["skipON", "skipOFF"], [summary["skip"]["on"], summary["skip"]["off"]]); plt.title("Skip Ablation")

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "ablation_summary.png"), dpi=150)
    plt.close()

    print("\nAblation summary saved to:")
    print("  problem2/results/ablation_results.json")
    print("  problem2/results/ablation_summary.png")
    return summary


# ================================================================
# Part E · 2) Failure case analysis
# ================================================================
@torch.no_grad()
def analyze_failure_cases(
    model: Union[Dict[str, nn.Module], Tuple[nn.Module, nn.Module]],
    test_loader: DataLoader,
    max_examples_per_bucket: int = 12,
    pck_threshold: float = 0.10,    # normalized by bbox diag
    success_ratio: float = 0.80,    # image-level success: PCK >= 0.80
):
    """
    Identify and visualize failure cases for both methods.

    Args:
      model: dict like {"heatmap": HeatmapNet, "regression": RegressionNet}
             or tuple (heatmap_model, regression_model).
      test_loader: should be built from KeypointDataset(..., output_type="regression")
                   so that targets are normalized coords [B,10].
      max_examples_per_bucket: how many images to save for each bucket.
      pck_threshold: keypoint-level threshold for PCK (fraction of bbox diag).
      success_ratio: image-level success if PCK >= this ratio.

    Produces:
      - problem2/results/visualizations/failures/{hm_succ_rg_fail, rg_succ_hm_fail, both_fail}/*.png
      - problem2/results/failure_summary.json
    """
    # unpack models
    if isinstance(model, dict):
        hm_model = model["heatmap"]
        rg_model = model["regression"]
    else:
        hm_model, rg_model = model
    device = _device()
    hm_model = hm_model.to(device).eval()
    rg_model = rg_model.to(device).eval()

    # dirs
    vis_root = os.path.join("problem2", "results", "visualizations", "failures")
    dirs = {
        "hm_succ_rg_fail": os.path.join(vis_root, "hm_succ_rg_fail"),
        "rg_succ_hm_fail": os.path.join(vis_root, "rg_succ_hm_fail"),
        "both_fail": os.path.join(vis_root, "both_fail"),
    }
    for d in dirs.values():
        _ensure_dir(d)

    saved = {k: 0 for k in dirs.keys()}
    stats = {"hm_succ_rg_fail": 0, "rg_succ_hm_fail": 0, "both_fail": 0, "both_succ": 0}
    idx_global = 0

    for images, targets in test_loader:
        images = images.to(device)
        # GT normalized coords
        gt = targets.view(targets.shape[0], 5, 2).to(device)

        # predictions
        hm_out = hm_model(images)                       # [B,5,64,64]
        hm_pred = extract_keypoints_from_heatmaps(hm_out)  # [B,5,2] normalized

        rg_out = rg_model(images)                       # [B,10] normalized
        rg_pred = rg_out.view(rg_out.shape[0], 5, 2)

        # compute PCK for each method at single threshold pck_threshold
        th = [pck_threshold]
        p_h = compute_pck_fn(hm_pred, gt, th, normalize_by='bbox')[pck_threshold]
        p_r = compute_pck_fn(rg_pred, gt, th, normalize_by='bbox')[pck_threshold]

        # convert to per-image success flags by recomputing per-sample PCK
        # We'll implement quick per-sample PCK:
        # distance normalized by bbox diag for each image & keypoint
        B = images.size(0)
        for b in range(B):
            pred_h = hm_pred[b:b+1]  # [1,5,2]
            pred_r = rg_pred[b:b+1]  # [1,5,2]
            gt_b   = gt[b:b+1]       # [1,5,2]

            # per-image PCK
            pck_h = compute_pck_fn(pred_h, gt_b, th, normalize_by='bbox')[pck_threshold]
            pck_r = compute_pck_fn(pred_r, gt_b, th, normalize_by='bbox')[pck_threshold]
            hm_success = (pck_h >= success_ratio)
            rg_success = (pck_r >= success_ratio)

            bucket = None
            if hm_success and (not rg_success):
                bucket = "hm_succ_rg_fail"
            elif rg_success and (not hm_success):
                bucket = "rg_succ_hm_fail"
            elif (not hm_success) and (not rg_success):
                bucket = "both_fail"
            else:
                stats["both_succ"] += 1

            if bucket is not None:
                stats[bucket] += 1
                # save a few examples per bucket
                if saved[bucket] < max_examples_per_bucket:
                    # to CPU for viz
                    img_cpu = images[b].detach().cpu()  # [1,128,128]
                    hm_kps = pred_h[0].detach().cpu()
                    rg_kps = pred_r[0].detach().cpu()
                    gt_kps = gt_b[0].detach().cpu()

                    # overlay heatmap prediction
                    save_path_hm = os.path.join(dirs[bucket], f"idx{idx_global:06d}_heatmap.png")
                    visualize_predictions(img_cpu, hm_kps, gt_kps, save_path_hm)
                    # overlay regression prediction
                    save_path_rg = os.path.join(dirs[bucket], f"idx{idx_global:06d}_regression.png")
                    visualize_predictions(img_cpu, rg_kps, gt_kps, save_path_rg)
                    saved[bucket] += 1

            idx_global += 1

    # write summary
    with open(os.path.join("problem2", "results", "failure_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"stats": stats, "saved": saved,
                   "threshold": pck_threshold, "success_ratio": success_ratio}, f, indent=2)

    print("Failure analysis done. Summary:")
    print(json.dumps({"stats": stats, "saved": saved}, indent=2))
    return {"stats": stats, "saved": saved}


if __name__ == "__main__":
    import argparse
    from torch.utils.data import DataLoader

    parser = argparse.ArgumentParser(description="Problem2 Baselines: ablation & failure analysis")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # --- ablation 子命令 ---
    pA = sub.add_parser("ablation", help="Run ablation study")
    pA.add_argument("--train_images", required=True)
    pA.add_argument("--train_ann",    required=True)
    pA.add_argument("--val_images",   required=True)
    pA.add_argument("--val_ann",      required=True)
    pA.add_argument("--epochs", type=int, default=20, help="epochs per run (only affects print; impl uses 20)")
    pA.add_argument("--batch_size", type=int, default=32, help="batch size (only affects print; impl uses 32)")

    # --- fail 子命令 ---
    pF = sub.add_parser("fail", help="Analyze failure cases")
    pF.add_argument("--val_images", required=True)
    pF.add_argument("--val_ann",    required=True)
    pF.add_argument("--heatmap_ckpt",    default="results/heatmap_model.pth")
    pF.add_argument("--regression_ckpt", default="results/regression_model.pth")
    pF.add_argument("--batch_size", type=int, default=32)
    pF.add_argument("--pck_threshold", type=float, default=0.10)
    pF.add_argument("--success_ratio", type=float, default=0.80)
    pF.add_argument("--max_examples", type=int, default=12)

    args = parser.parse_args()

    if args.cmd == "ablation":
        # 传入数据路径，其他超参在函数内部已设定（20 epochs, bs=32）
        ds_cfg = {
            "train_image_dir": args.train_images,
            "train_ann_file":  args.train_ann,
            "val_image_dir":   args.val_images,
            "val_ann_file":    args.val_ann,
        }
        print(">> Running ablation study...")
        print(json.dumps(ds_cfg, indent=2))
        ablation_study(ds_cfg, model_class=HeatmapNet)
        print("Ablation finished. See outputs under problem2/results/")

    elif args.cmd == "fail":
        # 构建测试集 loader（回归模式，targets=[B,10] 归一化坐标）
        test_ds = KeypointDataset(args.val_images, args.val_ann, output_type="regression")
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                                 num_workers=0, pin_memory=True, collate_fn=keypoint_collate_fn)

        # 加载两个模型
        device = _device()
        hm = HeatmapNet(num_keypoints=5).to(device)
        rg = RegressionNet(num_keypoints=5).to(device)
        hm.load_state_dict(torch.load(args.heatmap_ckpt, map_location=device))
        rg.load_state_dict(torch.load(args.regression_ckpt, map_location=device))
        hm.eval(); rg.eval()

        print(">> Analyzing failure cases...")
        analyze_failure_cases(
            {"heatmap": hm, "regression": rg},
            test_loader,
            max_examples_per_bucket=args.max_examples,
            pck_threshold=args.pck_threshold,
            success_ratio=args.success_ratio,
        )
        print("Failure analysis finished. See images under problem2/results/visualizations/failures/")

