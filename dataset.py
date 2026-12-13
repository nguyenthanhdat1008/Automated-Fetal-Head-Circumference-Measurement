import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class HC18Dataset(Dataset):
    """
    PyTorch Dataset cho HC18 fetal head segmentation.

    Cấu trúc dữ liệu yêu cầu:
    hc18_processed/
        train/
            images/
            masks/
        val/
            images/
            masks/
    """

    def __init__(self, root_dir, split="train", transform=None):
        """
        Parameters
        ----------
        root_dir : str
            Đường dẫn đến thư mục hc18_processed.
            Ví dụ: "./hc18_processed"

        split : str
            "train" hoặc "val".

        transform : albumentations.Compose hoặc None
            Các phép resize/augmentation được áp dụng đồng thời
            cho image và mask.
        """
        self.root_dir = root_dir
        self.split = split
        self.transform = transform

        self.img_dir = os.path.join(root_dir, split, "images")
        self.mask_dir = os.path.join(root_dir, split, "masks")

        if not os.path.isdir(self.img_dir):
            raise FileNotFoundError(
                f"Không tìm thấy thư mục ảnh: {self.img_dir}"
            )

        if not os.path.isdir(self.mask_dir):
            raise FileNotFoundError(
                f"Không tìm thấy thư mục mask: {self.mask_dir}"
            )

        # Chỉ chọn ảnh ultrasound, không lấy Annotation hoặc Mask.
        self.img_names = sorted([
            file_name
            for file_name in os.listdir(self.img_dir)
            if file_name.lower().endswith(".png")
            and "_Annotation" not in file_name
            and "_Mask" not in file_name
        ])

        if len(self.img_names) == 0:
            raise RuntimeError(
                f"Không tìm thấy ảnh PNG trong: {self.img_dir}"
            )

        # Kiểm tra ảnh nào bị thiếu mask tương ứng.
        missing_masks = []
        for img_name in self.img_names:
            mask_name = img_name.replace(".png", "_Mask.png")
            mask_path = os.path.join(self.mask_dir, mask_name)

            if not os.path.exists(mask_path):
                missing_masks.append(mask_name)

        if missing_masks:
            preview = "\n".join(missing_masks[:10])
            raise FileNotFoundError(
                f"Thiếu {len(missing_masks)} mask tương ứng trong {self.mask_dir}.\n"
                f"Một số file bị thiếu:\n{preview}"
            )

        print(
            f"[HC18Dataset] split={split} | "
            f"số cặp image-mask: {len(self.img_names)}"
        )

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        # Ví dụ: 000_HC.png
        img_name = self.img_names[idx]

        # Ví dụ: 000_HC_Mask.png
        mask_name = img_name.replace(".png", "_Mask.png")

        img_path = os.path.join(self.img_dir, img_name)
        mask_path = os.path.join(self.mask_dir, mask_name)

        # Đọc ảnh siêu âm thành ảnh màu BGR.
        # Dù ảnh gốc là grayscale, OpenCV vẫn tạo 3 kênh.
        image = cv2.imread(img_path, cv2.IMREAD_COLOR)

        if image is None:
            raise RuntimeError(f"Không đọc được ảnh: {img_path}")

        # BGR -> RGB vì pretrained ResNet101 dùng thứ tự RGB.
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Đọc binary mask dưới dạng grayscale: H x W.
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if mask is None:
            raise RuntimeError(f"Không đọc được mask: {mask_path}")

        # Chuyển pixel mask:
        # 0   -> background
        # 255 -> fetal head
        # Thành 0.0 và 1.0 để dùng với BCEWithLogitsLoss/Dice Loss.
        mask = (mask > 127).astype(np.float32)

        # Albumentations sẽ biến image thành Tensor [C, H, W].
        # Mask sau ToTensorV2 thường có shape [H, W].
        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

            # Đảm bảo mask là torch.Tensor float32.
            if not isinstance(mask, torch.Tensor):
                mask = torch.from_numpy(mask)

            mask = mask.float()

            # Đưa mask từ [H, W] thành [1, H, W].
            if mask.ndim == 2:
                mask = mask.unsqueeze(0)

        else:
            # Trường hợp không dùng Albumentations.
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            mask = torch.from_numpy(mask).unsqueeze(0).float()

        return image, mask