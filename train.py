from pathlib import Path
import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from .metrics import SegmentationMetrics, KeypointMetrics


class Trainer:
    def __init__(self, model, loss_fn, device="cuda", lr=1e-4, weight_decay=1e-5, checkpoint_dir="checkpoints"):
        self.device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
        self.model = model.to(self.device)
        self.loss_fn = loss_fn
        self.optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = ReduceLROnPlateau(self.optimizer, mode="min", factor=0.5, patience=10)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.best_val = float("inf")

    def _run_epoch(self, loader, train=True):
        self.model.train(train)
        losses, dices, ious, accs, kp_errors = [], [], [], [], []
        iterator = tqdm(loader, desc="train" if train else "valid")
        for batch in iterator:
            image = batch["image"].to(self.device)
            mask = batch["mask"].to(self.device)
            heatmaps = batch["heatmaps"].to(self.device)
            keypoints = batch["keypoints"].cpu().numpy()
            pixel_spacing = batch["pixel_spacing"].cpu().numpy()

            with torch.set_grad_enabled(train):
                seg, kp = self.model(image)
                loss = self.loss_fn(seg, mask, kp, heatmaps, self.model)
                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()

            losses.append(float(loss.item()))
            dices.append(SegmentationMetrics.dice_coefficient(seg.detach(), mask.detach()))
            ious.append(SegmentationMetrics.iou(seg.detach(), mask.detach()))
            accs.append(SegmentationMetrics.accuracy(seg.detach(), mask.detach()))

            kp_prob = torch.sigmoid(kp.detach()).cpu()
            for b in range(kp_prob.shape[0]):
                coords = KeypointMetrics.heatmaps_to_coords(kp_prob[b])
                errs = KeypointMetrics.localization_errors(coords, keypoints[b], pixel_spacing[b])
                kp_errors.extend(errs.tolist())
            iterator.set_postfix(loss=np.mean(losses), dice=np.mean(dices))

        return {
            "loss": float(np.mean(losses)),
            "dice": float(np.mean(dices)),
            "iou": float(np.mean(ious)),
            "accuracy": float(np.mean(accs)),
            "kp_mean_error": float(np.mean(kp_errors)) if kp_errors else float("nan"),
            "kp_acc_3mm": KeypointMetrics.accuracy_within_threshold(kp_errors, 3.0) if kp_errors else float("nan"),
        }

    def fit(self, train_loader, val_loader, epochs=200, patience=20):
        wait = 0
        history = []
        for epoch in range(1, epochs + 1):
            train_metrics = self._run_epoch(train_loader, train=True)
            val_metrics = self._run_epoch(val_loader, train=False)
            self.scheduler.step(val_metrics["loss"])
            history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
            print(f"Epoch {epoch}: train={train_metrics} val={val_metrics}")
            if val_metrics["loss"] < self.best_val:
                self.best_val = val_metrics["loss"]
                wait = 0
                self.save_checkpoint("best_model.pth", epoch, val_metrics)
            else:
                wait += 1
                if wait >= patience:
                    print("Early stopping.")
                    break
        return history

    def save_checkpoint(self, filename, epoch, metrics):
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "metrics": metrics,
        }, self.checkpoint_dir / filename)
