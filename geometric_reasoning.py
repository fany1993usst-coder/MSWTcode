import numpy as np


class GeometricReasoningModule:
    """Compute BSD, PUA, ASD, HAPD, BND, URA and ARJD from keypoints."""
    SP, BL, UM, V, A, R, PR = range(7)

    def __init__(self, pixel_spacing: float = 1.0):
        self.pixel_spacing = float(pixel_spacing)

    def dist(self, p1, p2):
        return float(np.linalg.norm(np.asarray(p1) - np.asarray(p2)) * self.pixel_spacing)

    def angle(self, p1, center, p2):
        v1 = np.asarray(p1) - np.asarray(center)
        v2 = np.asarray(p2) - np.asarray(center)
        cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
        return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))

    def compute_all_parameters(self, keypoints_rest, keypoints_valsalva):
        kr = np.asarray(keypoints_rest, dtype=np.float32)
        kv = np.asarray(keypoints_valsalva, dtype=np.float32)
        r_bsd = self.dist(kr[self.BL], kr[self.SP])
        v_bsd = self.dist(kv[self.BL], kv[self.SP])
        r_pua = self.angle(kr[self.SP], kr[self.UM], kr[self.BL])
        v_pua = self.angle(kv[self.SP], kv[self.UM], kv[self.BL])
        r_asd = self.dist(kr[self.SP], kr[self.A])
        v_asd = self.dist(kv[self.SP], kv[self.A])
        r_hapd = self.dist(kr[self.SP], kr[self.PR])
        v_hapd = self.dist(kv[self.SP], kv[self.PR])
        bnd = abs(kv[self.BL, 1] - kr[self.BL, 1]) * self.pixel_spacing
        arjd = abs(kv[self.A, 1] - kr[self.A, 1]) * self.pixel_spacing
        a_rest = np.degrees(np.arctan2(kr[self.UM, 1] - kr[self.BL, 1], kr[self.UM, 0] - kr[self.BL, 0]))
        a_val = np.degrees(np.arctan2(kv[self.UM, 1] - kv[self.BL, 1], kv[self.UM, 0] - kv[self.BL, 0]))
        ura = abs(a_val - a_rest)
        return {
            "R_BSD": float(r_bsd), "V_BSD": float(v_bsd),
            "R_PUA": float(r_pua), "V_PUA": float(v_pua),
            "R_ASD": float(r_asd), "V_ASD": float(v_asd),
            "R_HAPD": float(r_hapd), "V_HAPD": float(v_hapd),
            "BND": float(bnd), "URA": float(ura), "ARJD": float(arjd),
        }
