import numpy as np
import torch
from scipy.stats import pearsonr


class SegmentationMetrics:
    @staticmethod
    def dice_coefficient(logits_or_prob, target, threshold=0.5, eps=1e-6):
        prob = torch.sigmoid(logits_or_prob) if logits_or_prob.min() < 0 or logits_or_prob.max() > 1 else logits_or_prob
        pred = (prob > threshold).float()
        inter = torch.sum(pred * target).item()
        denom = torch.sum(pred).item() + torch.sum(target).item()
        return (2 * inter + eps) / (denom + eps)

    @staticmethod
    def iou(logits_or_prob, target, threshold=0.5, eps=1e-6):
        prob = torch.sigmoid(logits_or_prob) if logits_or_prob.min() < 0 or logits_or_prob.max() > 1 else logits_or_prob
        pred = (prob > threshold).float()
        inter = torch.sum(pred * target).item()
        union = torch.sum(pred).item() + torch.sum(target).item() - inter
        return (inter + eps) / (union + eps)

    @staticmethod
    def accuracy(logits_or_prob, target, threshold=0.5):
        prob = torch.sigmoid(logits_or_prob) if logits_or_prob.min() < 0 or logits_or_prob.max() > 1 else logits_or_prob
        pred = (prob > threshold).float()
        return (pred == target).float().mean().item()


class KeypointMetrics:
    @staticmethod
    def heatmaps_to_coords(heatmaps):
        if isinstance(heatmaps, torch.Tensor):
            heatmaps = heatmaps.detach().cpu().numpy()
        coords = []
        for hm in heatmaps:
            y, x = np.unravel_index(np.argmax(hm), hm.shape)
            coords.append([float(x), float(y)])
        return np.asarray(coords, dtype=np.float32)

    @staticmethod
    def localization_errors(pred_coords, gt_coords, pixel_spacing=1.0):
        pred_coords = np.asarray(pred_coords, dtype=np.float32)
        gt_coords = np.asarray(gt_coords, dtype=np.float32)
        return np.linalg.norm(pred_coords - gt_coords, axis=-1) * float(pixel_spacing)

    @staticmethod
    def accuracy_within_threshold(errors, threshold=3.0):
        errors = np.asarray(errors)
        return float(np.mean(errors <= threshold))


class FunctionalParameterMetrics:
    @staticmethod
    def mean_absolute_error(pred, target):
        pred, target = np.asarray(pred), np.asarray(target)
        return float(np.mean(np.abs(pred - target)))

    @staticmethod
    def root_mean_square_error(pred, target):
        pred, target = np.asarray(pred), np.asarray(target)
        return float(np.sqrt(np.mean((pred - target) ** 2)))

    @staticmethod
    def pearson_correlation(pred, target):
        pred, target = np.asarray(pred).ravel(), np.asarray(target).ravel()
        if len(pred) < 2:
            return float("nan")
        return float(pearsonr(pred, target)[0])

    @staticmethod
    def limits_of_agreement(pred, target):
        diff = np.asarray(pred) - np.asarray(target)
        mean = float(np.mean(diff))
        sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
        return mean - 1.96 * sd, mean + 1.96 * sd
