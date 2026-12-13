import argparse
import os

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare HC18 images and binary masks for training."
    )
    parser.add_argument(
        "--raw_dir",
        type=str,
        default="./training_set",
        help="Folder containing HC18 images and *_Annotation.png files.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./data",
        help="Output folder for the train/val splits.",
    )
    parser.add_argument(
        "--val_size",
        type=float,
        default=0.15,
        help="Fraction of images used for validation.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for the train/val split.",
    )
    return parser.parse_args()


def prepare_output_dirs(output_dir):
    for split in ("train", "val"):
        os.makedirs(os.path.join(output_dir, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, split, "masks"), exist_ok=True)


def list_images(raw_dir):
    return sorted(
        name
        for name in os.listdir(raw_dir)
        if name.lower().endswith(".png")
        and "annotation" not in name.lower()
        and "_mask" not in name.lower()
        and not name.startswith(".")
    )


def process_split(files, raw_dir, output_dir, split):
    skipped = 0

    for filename in tqdm(files, desc=f"Processing {split}"):
        stem = os.path.splitext(filename)[0]
        image_path = os.path.join(raw_dir, filename)
        annotation_path = os.path.join(raw_dir, f"{stem}_Annotation.png")

        if not os.path.exists(annotation_path):
            tqdm.write(f"Warning: missing annotation for {filename}, skipped")
            skipped += 1
            continue

        image = cv2.imread(image_path)
        annotation = cv2.imread(annotation_path, cv2.IMREAD_GRAYSCALE)

        if image is None or annotation is None:
            tqdm.write(f"Warning: cannot read {filename}, skipped")
            skipped += 1
            continue

        contours, _ = cv2.findContours(
            annotation, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        mask = np.zeros_like(annotation)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            cv2.drawContours(mask, [largest], -1, 255, thickness=cv2.FILLED)

        cv2.imwrite(os.path.join(output_dir, split, "images", filename), image)
        cv2.imwrite(os.path.join(output_dir, split, "masks", f"{stem}_Mask.png"), mask)

    if skipped:
        tqdm.write(f"{split}: skipped {skipped} file(s) without a valid pair")


def main():
    args = parse_args()

    if not os.path.isdir(args.raw_dir):
        raise SystemExit(f"Raw data folder not found: {args.raw_dir}")

    prepare_output_dirs(args.output_dir)

    image_files = list_images(args.raw_dir)
    if not image_files:
        raise SystemExit(f"No PNG images found in: {args.raw_dir}")

    train_files, val_files = train_test_split(
        image_files,
        test_size=args.val_size,
        random_state=args.seed,
    )

    print(
        f"Found {len(image_files)} images: "
        f"{len(train_files)} train / {len(val_files)} val"
    )

    process_split(train_files, args.raw_dir, args.output_dir, "train")
    process_split(val_files, args.raw_dir, args.output_dir, "val")

    print(f"Done. Processed data saved to: {os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
