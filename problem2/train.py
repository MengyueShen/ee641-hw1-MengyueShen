# problem2/train.py
# -*- coding: utf-8 -*-

import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import KeypointDataset, keypoint_collate_fn
from model import HeatmapNet, RegressionNet


def run_epoch(model, loader, criterion, device, optimizer=None):
    """
    通用的单轮运行：训练（有 optimizer）或验证（无 optimizer）。
    返回平均 loss。
    """
    if optimizer is None:
        model.eval()
        torch.set_grad_enabled(False)
    else:
        model.train()
        torch.set_grad_enabled(True)

    running_loss = 0.0
    n_batches = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)

        outputs = model(images)
        loss = criterion(outputs, targets)

        if optimizer is not None:
            loss.backward()
            optimizer.step()

        running_loss += float(loss.item())
        n_batches += 1

    torch.set_grad_enabled(True)
    return running_loss / max(n_batches, 1)


def train_heatmap_model(model, train_loader, val_loader, results_dir, num_epochs=30, device=None):
    """
    Train the heatmap-based model.
    Uses MSE loss between predicted and target heatmaps.
    """
    device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    best_val = float("inf")
    history = []
    os.makedirs(results_dir, exist_ok=True)
    ckpt_path = os.path.join(results_dir, "heatmap_model.pth")

    for epoch in range(1, num_epochs + 1):
        train_loss = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss = run_epoch(model, val_loader, criterion, device, optimizer=None)

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"[Heatmap][Epoch {epoch:02d}] train={train_loss:.6f}  val={val_loss:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), ckpt_path)

    return history, ckpt_path


def train_regression_model(model, train_loader, val_loader, results_dir, num_epochs=30, device=None):
    """
    Train the direct regression model.
    Uses MSE loss between predicted and target coordinates.
    """
    device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    best_val = float("inf")
    history = []
    os.makedirs(results_dir, exist_ok=True)
    ckpt_path = os.path.join(results_dir, "regression_model.pth")

    for epoch in range(1, num_epochs + 1):
        train_loss = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss = run_epoch(model, val_loader, criterion, device, optimizer=None)

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"[Regress][Epoch {epoch:02d}] train={train_loss:.6f}  val={val_loss:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), ckpt_path)

    return history, ckpt_path


def main():
    # ===== 配置（按你的数据路径修改这 4 行即可） =====
    train_image_dir = "/content/641_hw1_MS/datasets/keypoints/train"
    train_ann_file  = "/content/641_hw1_MS/datasets/keypoints/train_annotations.json"
    val_image_dir   = "/content/641_hw1_MS/datasets/keypoints/val"
    val_ann_file    = "/content/641_hw1_MS/datasets/keypoints/val_annotations.json"
    batch_size = 32
    num_epochs = 30
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results_dir = os.path.join("problem2", "results")
    os.makedirs(results_dir, exist_ok=True)

    # ===== 数据集（同一数据，两种输出形态） =====
    # Heatmap 任务
    train_ds_hm = KeypointDataset(train_image_dir, train_ann_file, output_type="heatmap", heatmap_size=64, sigma=2.0)
    val_ds_hm   = KeypointDataset(val_image_dir,   val_ann_file,   output_type="heatmap", heatmap_size=64, sigma=2.0)

    # Regression 任务
    train_ds_rg = KeypointDataset(train_image_dir, train_ann_file, output_type="regression")
    val_ds_rg   = KeypointDataset(val_image_dir,   val_ann_file,   output_type="regression")

    train_loader_hm = DataLoader(train_ds_hm, batch_size=batch_size, shuffle=True,
                                 num_workers=0, pin_memory=True, collate_fn=keypoint_collate_fn)
    val_loader_hm   = DataLoader(val_ds_hm,   batch_size=batch_size, shuffle=False,
                                 num_workers=0, pin_memory=True, collate_fn=keypoint_collate_fn)

    train_loader_rg = DataLoader(train_ds_rg, batch_size=batch_size, shuffle=True,
                                 num_workers=0, pin_memory=True, collate_fn=keypoint_collate_fn)
    val_loader_rg   = DataLoader(val_ds_rg,   batch_size=batch_size, shuffle=False,
                                 num_workers=0, pin_memory=True, collate_fn=keypoint_collate_fn)

    # ===== 模型 =====
    hm_net = HeatmapNet(num_keypoints=5)
    rg_net = RegressionNet(num_keypoints=5)

    # ===== 训练并保存最优权重 =====
    hist_hm, hm_ckpt = train_heatmap_model(hm_net, train_loader_hm, val_loader_hm,
                                           results_dir=results_dir, num_epochs=num_epochs, device=device)
    hist_rg, rg_ckpt = train_regression_model(rg_net, train_loader_rg, val_loader_rg,
                                              results_dir=results_dir, num_epochs=num_epochs, device=device)

    # ===== 写日志到 results/training_log.json =====
    log = {
        "config": {
            "batch_size": batch_size,
            "num_epochs": num_epochs,
            "optimizer": "Adam",
            "learning_rate": 0.001,
        },
        "heatmap": hist_hm,
        "regression": hist_rg,
        "artifacts": {
            "heatmap_model": os.path.relpath(hm_ckpt),
            "regression_model": os.path.relpath(rg_ckpt),
        },
    }
    with open(os.path.join(results_dir, "training_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)

    print("\nSaved:")
    print("  best heatmap model   ->", hm_ckpt)
    print("  best regression model->", rg_ckpt)
    print("  training log         ->", os.path.join(results_dir, "training_log.json"))


if __name__ == "__main__":
    main()
