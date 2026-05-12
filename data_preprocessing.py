from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
except Exception:  # pragma: no cover
    A = None
    ToTensorV2 = None


class TPUSDataPreprocessor:
    """Preprocessing used in the manuscript: ROI resize, normalization and Gaussian heatmaps."""

    def __init__(self, image_size: int = 224, gaussian_sigma: float = 3.0):
        self.image_size = int(image_size)
        self.gaussian_sigma = float(gaussian_sigma)

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        if image is None:
            raise ValueError("Input image is None.")
        if image.ndim == 2:
            image = cv2.equalizeHist(image)
            image = np.repeat(image[..., None], 3, axis=-1)
        elif image.ndim == 3:
            if image.shape[2] == 4:
                image = image[:, :, :3]
            ycrcb = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)
            ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
            image = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
        image = cv2.resize(image, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        return image.astype(np.float32) / 255.0

    def crop_roi(self, image: np.ndarray, roi_coords: Tuple[int, int, int, int]) -> np.ndarray:
        x1, y1, x2, y2 = roi_coords
        return image[y1:y2, x1:x2]

    def generate_keypoint_heatmap(self, coords: Sequence[Sequence[float]]) -> np.ndarray:
        h = w = self.image_size
        yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        heatmaps = []
        for point in coords:
            x, y = float(point[0]), float(point[1])
            hm = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * self.gaussian_sigma ** 2))
            heatmaps.append(hm.astype(np.float32))
        return np.stack(heatmaps, axis=0)


class TPUSDataset(Dataset):
    """Dataset driven by a manifest CSV."""

    def __init__(self, manifest: pd.DataFrame, image_size: int = 224, augment: bool = False):
        self.df = manifest.reset_index(drop=True)
        self.preprocessor = TPUSDataPreprocessor(image_size=image_size)
        self.image_size = image_size
        self.augment = augment
        if A is not None and ToTensorV2 is not None:
            transforms = []
            if augment:
                transforms.extend([
                    A.Rotate(limit=15, p=0.5),
                    A.HorizontalFlip(p=0.3),
                    A.GaussNoise(p=0.2),
                    A.GaussianBlur(blur_limit=(3, 3), p=0.3),
                    A.RandomBrightnessContrast(p=0.3),
                ])
            transforms.extend([A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)), ToTensorV2()])
            self.transform = A.Compose(transforms, keypoint_params=A.KeypointParams(format="xy", remove_invisible=False))
        else:
            self.transform = None

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        image = cv2.imread(str(row.image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Image not found: {row.image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = self.preprocessor.preprocess_image(image)

        mask = np.load(str(row.mask_path)).astype(np.float32)
        if mask.ndim == 3:
            mask = mask[0]
        mask = cv2.resize(mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
        mask = (mask > 0.5).astype(np.float32)

        keypoints = np.load(str(row.keypoints_path)).astype(np.float32).tolist()

        if self.transform is not None:
            out = self.transform(image=image, mask=mask, keypoints=keypoints)
            image_t = out["image"].float()
            mask_t = torch.from_numpy(out["mask"]).float().unsqueeze(0)
            keypoints_np = np.array(out["keypoints"], dtype=np.float32)
        else:
            image_t = torch.from_numpy(image.transpose(2, 0, 1)).float()
            mask_t = torch.from_numpy(mask).float().unsqueeze(0)
            keypoints_np = np.array(keypoints, dtype=np.float32)

        heatmaps = torch.from_numpy(self.preprocessor.generate_keypoint_heatmap(keypoints_np)).float()
        return {
            "image": image_t,
            "mask": mask_t,
            "heatmaps": heatmaps,
            "keypoints": torch.from_numpy(keypoints_np).float(),
            "pixel_spacing": torch.tensor(float(row.get("pixel_spacing", 1.0)), dtype=torch.float32),
        }


def patient_level_split(df: pd.DataFrame, val_size=0.15, test_size=0.15, seed=42):
    patients = df["patient_id"].drop_duplicates().values
    train_patients, test_patients = train_test_split(patients, test_size=test_size, random_state=seed)
    rel_val = val_size / (1.0 - test_size)
    train_patients, val_patients = train_test_split(train_patients, test_size=rel_val, random_state=seed)
    return (
        df[df.patient_id.isin(train_patients)].copy(),
        df[df.patient_id.isin(val_patients)].copy(),
        df[df.patient_id.isin(test_patients)].copy(),
    )


def make_patient_level_loaders(manifest_path: str, batch_size: int = 8, image_size: int = 224, num_workers: int = 4, seed: int = 42):
    df = pd.read_csv(manifest_path)
    required = {"image_path", "mask_path", "keypoints_path", "patient_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")
    train_df, val_df, test_df = patient_level_split(df, seed=seed)
    train_loader = DataLoader(TPUSDataset(train_df, image_size, augment=True), batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(TPUSDataset(val_df, image_size, augment=False), batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(TPUSDataset(test_df, image_size, augment=False), batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader, test_loader
