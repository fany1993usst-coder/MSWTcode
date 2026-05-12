import torch
import torch.nn as nn
import torch.nn.functional as F


class SegmentationLoss(nn.Module):
    def __init__(self, alpha: float = 0.5):
        super().__init__()
        self.alpha = alpha

    @staticmethod
    def dice_loss(logits, target, eps=1e-6):
        prob = torch.sigmoid(logits)
        dims = tuple(range(1, prob.ndim))
        inter = torch.sum(prob * target, dim=dims)
        denom = torch.sum(prob * prob, dim=dims) + torch.sum(target * target, dim=dims)
        return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()

    def forward(self, logits, target):
        return self.alpha * self.dice_loss(logits, target) + (1 - self.alpha) * F.binary_cross_entropy_with_logits(logits, target)


class KeypointDetectionLoss(nn.Module):
    def forward(self, pred_heatmaps, target_heatmaps):
        return F.mse_loss(torch.sigmoid(pred_heatmaps), target_heatmaps)


class MultiTaskLoss(nn.Module):
    def __init__(self, lambda_seg=1.0, lambda_kp=0.5, lambda_other=0.01, alpha=0.5):
        super().__init__()
        self.seg_loss = SegmentationLoss(alpha)
        self.kp_loss = KeypointDetectionLoss()
        self.lambda_seg = lambda_seg
        self.lambda_kp = lambda_kp
        self.lambda_other = lambda_other

    def forward(self, seg_pred, seg_target, kp_pred, kp_target, model=None):
        l_seg = self.seg_loss(seg_pred, seg_target)
        l_kp = self.kp_loss(kp_pred, kp_target)
        l_reg = torch.tensor(0.0, device=seg_pred.device)
        if model is not None and self.lambda_other > 0:
            for p in model.parameters():
                l_reg = l_reg + p.pow(2).mean()
        return self.lambda_seg * l_seg + self.lambda_kp * l_kp + self.lambda_other * l_reg
