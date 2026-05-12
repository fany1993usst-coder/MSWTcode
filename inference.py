import cv2
import numpy as np
import torch

from .data_preprocessing import TPUSDataPreprocessor
from .geometric_reasoning import GeometricReasoningModule
from .metrics import KeypointMetrics


class TPUSInference:
    def __init__(self, model, checkpoint_path=None, device="cuda", image_size=224, pixel_spacing=1.0):
        self.device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
        self.model = model.to(self.device).eval()
        if checkpoint_path:
            ckpt = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(ckpt["model_state_dict"])
        self.pre = TPUSDataPreprocessor(image_size=image_size)
        self.geom = GeometricReasoningModule(pixel_spacing=pixel_spacing)

    def _prepare(self, image):
        if isinstance(image, str):
            image = cv2.cvtColor(cv2.imread(image), cv2.COLOR_BGR2RGB)
        image = self.pre.preprocess_image(image)
        x = torch.from_numpy(image.transpose(2, 0, 1)).float().unsqueeze(0)
        x = (x - 0.5) / 0.5
        return x.to(self.device)

    def predict_single(self, image):
        x = self._prepare(image)
        with torch.no_grad():
            seg, kp = self.model(x)
        seg_prob = torch.sigmoid(seg)[0, 0].cpu().numpy()
        kp_prob = torch.sigmoid(kp)[0].cpu()
        coords = KeypointMetrics.heatmaps_to_coords(kp_prob)
        return seg_prob, coords

    def predict_pair(self, resting_image, valsalva_image):
        seg_r, kp_r = self.predict_single(resting_image)
        seg_v, kp_v = self.predict_single(valsalva_image)
        return {
            "segmentation_rest": seg_r,
            "segmentation_valsalva": seg_v,
            "keypoints_rest": kp_r,
            "keypoints_valsalva": kp_v,
            "parameters": self.geom.compute_all_parameters(kp_r, kp_v),
        }
