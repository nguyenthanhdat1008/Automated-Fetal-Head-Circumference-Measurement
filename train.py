import os
import random
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2

from dataset import HC18Dataset
from model import HybridDeepLabUNet3Plus
from losses import DiceBCELoss, dice_score


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device(requested=None):
    if requested is not None:
        return torch.device(requested)

    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def build_transforms(image_size):
    train_transform = A.Compose([
        A.Resize(height=image_size, width=image_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.1),
        A.Rotate(limit=15, border_mode=0, p=0.5),
        A.RandomBrightnessContrast(
            brightness_limit=0.15,
            contrast_limit=0.15,
            p=0.3
        ),
        A.GaussNoise(p=0.15),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            max_pixel_value=255.0
        ),
        ToTensorV2()
    ])

    val_transform = A.Compose([
        A.Resize(height=image_size, width=image_size),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            max_pixel_value=255.0
        ),
        ToTensorV2()
    ])

    return train_transform, val_transform


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_dice = 0.0

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)

            logits = model(images)

            total_loss += criterion(logits, masks).item()
            total_dice += dice_score(logits, masks)

    n_batches = max(len(loader), 1)
    return total_loss / n_batches, total_dice / n_batches


def main(args):
    seed_everything()
    device = get_device(args.device)

    print(f"Thiết bị đang dùng: {device}")

    train_transform, val_transform = build_transforms(args.image_size)

    # data_dir phải chứa: train/images, train/masks, val/images, val/masks
    train_dataset = HC18Dataset(
        root_dir=args.data_dir,
        split="train",
        transform=train_transform
    )

    val_dataset = HC18Dataset(
        root_dir=args.data_dir,
        split="val",
        transform=val_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True
    )

    print(f"Số ảnh train: {len(train_dataset)}")
    print(f"Số ảnh validation: {len(val_dataset)}")
    print(f"Số batch train: {len(train_loader)}")
    print(f"Số batch validation: {len(val_loader)}")

    model = HybridDeepLabUNet3Plus(pretrained=True).to(device)

    criterion = DiceBCELoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=8
    )

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    best_dice = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        train_dice = 0.0

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{args.epochs}"
        )

        for images, masks in progress:
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, masks)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            train_loss += loss.item()
            train_dice += dice_score(logits.detach(), masks)

            progress.set_postfix(loss=f"{loss.item():.4f}")

        train_loss /= max(len(train_loader), 1)
        train_dice /= max(len(train_loader), 1)

        val_loss, val_dice = evaluate(
            model,
            val_loader,
            criterion,
            device
        )

        scheduler.step(val_dice)

        print(
            f"Epoch {epoch:03d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Dice: {train_dice:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Dice: {val_dice:.4f}"
        )

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_dice": val_dice,
            "image_size": args.image_size
        }

        torch.save(
            checkpoint,
            os.path.join(args.checkpoint_dir, "last_model.pt")
        )

        if val_dice > best_dice:
            best_dice = val_dice

            torch.save(
                checkpoint,
                os.path.join(args.checkpoint_dir, "best_model.pt")
            )

            print(f"Đã lưu best_model.pt với Dice = {best_dice:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--image_size", type=int, default=320)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="mps, cpu hoặc cuda"
    )

    main(parser.parse_args())