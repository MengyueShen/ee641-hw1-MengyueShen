
import os
import json
import math
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import ShapeDetectionDataset, detection_collate_fn
from model import MultiScaleDetector
from loss import DetectionLoss
from utils import generate_anchors


# -----------------------
# 训练与验证单轮
# -----------------------
def train_epoch(model, dataloader, criterion, optimizer, device, anchors_per_level):
    model.train()
    running = {"loss_total": 0.0, "loss_obj": 0.0, "loss_cls": 0.0, "loss_loc": 0.0}
    n_batches = 0

    for images, targets in dataloader:
        images = images.to(device, non_blocking=True)
        # targets 内部在 loss 里会自行 to(device)，无需提前搬
        optimizer.zero_grad(set_to_none=True)

        preds = model(images)  # list of 3 tensors
        loss_dict = criterion(preds, targets, anchors_per_level)
        loss = loss_dict["loss_total"]

        if not torch.isfinite(loss):
            # 遇到 nan/inf，跳过该 batch
            continue

        loss.backward()
        optimizer.step()

        # 累计
        for k in running.keys():
            running[k] += float(loss_dict[k].item())
        n_batches += 1

    # 均值
    if n_batches == 0:
        return {k: 0.0 for k in running}

    return {k: v / n_batches for k, v in running.items()}


@torch.no_grad()
def validate(model, dataloader, criterion, device, anchors_per_level):
    model.eval()
    running = {"loss_total": 0.0, "loss_obj": 0.0, "loss_cls": 0.0, "loss_loc": 0.0}
    n_batches = 0

    for images, targets in dataloader:
        images = images.to(device, non_blocking=True)
        preds = model(images)
        loss_dict = criterion(preds, targets, anchors_per_level)

        for k in running.keys():
            running[k] += float(loss_dict[k].item())
        n_batches += 1

    if n_batches == 0:
        return {k: 0.0 for k in running}
    return {k: v / n_batches for k, v in running.items()}


# -----------------------
# 主流程
# -----------------------
def main():
    # ==== 配置 ====
    batch_size = 16
    learning_rate = 0.001
    num_epochs = 50
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 数据路径（按你的数据结构调整这 4 行即可）
    train_image_dir = "/content/ee641-hw1-MengyueShen/datasets/detection/train"
    train_ann_file = "/content/ee641-hw1-MengyueShen/datasets/detection/train_annotations.json"
    val_image_dir = "/content/ee641-hw1-MengyueShen/datasets/detection/val"
    val_ann_file = "/content/ee641-hw1-MengyueShen/datasets/detection/val_annotations.json"
    results_dir = "results"                
    os.makedirs(results_dir, exist_ok=True)
    log_path = os.path.join(results_dir, "training_log.json")
    best_ckpt_path = os.path.join(results_dir, "best_model.pth")

    # ==== 数据集与加载器 ====
    train_ds = ShapeDetectionDataset(train_image_dir, train_ann_file, transform=None)
    val_ds = ShapeDetectionDataset(val_image_dir, val_ann_file, transform=None)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=True, collate_fn=detection_collate_fn
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=True, collate_fn=detection_collate_fn
    )

    # ==== 模型、损失、优化器 ====
    num_classes = 3
    num_anchors = 3  # 每个位置三个尺度
    model = MultiScaleDetector(num_classes=num_classes, num_anchors=num_anchors).to(device)
    criterion = DetectionLoss(num_classes=num_classes)
    optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)

    # ==== 依据模型输出尺寸生成 anchors（一次性） ====
    with torch.no_grad():
        dummy = torch.zeros(1, 3, 224, 224, device=device)
        p1, p2, p3 = model(dummy)
        # 取出 (H, W)
        fm_sizes = [(p1.shape[2], p1.shape[3]), (p2.shape[2], p2.shape[3]), (p3.shape[2], p3.shape[3])]
        # 题面给定 scales（像素），比例固定 1:1
        anchor_scales = [
            [16, 24, 32],   # for 56x56
            [48, 64, 96],   # for 28x28
            [96, 128, 192], # for 14x14
        ]
        anchors_per_level = generate_anchors(fm_sizes, anchor_scales, image_size=224, clamp=False)
        anchors_per_level = [a.to(device) for a in anchors_per_level]

    # ==== 训练循环 ====
    best_val = math.inf
    log = {"config": {
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "num_epochs": num_epochs,
                "optimizer": "SGD(momentum=0.9)",
            },
            "history": []}

    for epoch in range(1, num_epochs + 1):
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device, anchors_per_level)
        val_metrics = validate(model, val_loader, criterion, device, anchors_per_level)

        # 打印与记录
        line = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
        }
        print(f"[Epoch {epoch:03d}] "
              f"train_total={train_metrics['loss_total']:.4f} "
              f"val_total={val_metrics['loss_total']:.4f} "
              f"(obj {val_metrics['loss_obj']:.4f} | cls {val_metrics['loss_cls']:.4f} | loc {val_metrics['loss_loc']:.4f})")
        log["history"].append(line)

        # 保存最优
        if val_metrics["loss_total"] < best_val:
            best_val = val_metrics["loss_total"]
            torch.save(model.state_dict(), best_ckpt_path)

        # 持续写入日志（断电也安全）
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(log, f, indent=2)

    print("Training done. Best val loss:", best_val)
    print("Best model saved to:", best_ckpt_path)
    print("Log saved to:", log_path)


if __name__ == "__main__":
    main()
