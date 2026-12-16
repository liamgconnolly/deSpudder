"""Float reference helpers for the nets' inputs and the SVDLUT heads, hardware-neutral (moved from upstream's
npu/oracle.py, whose integer NPU oracle is gone with the AMD backend). Import from bench/ (or after win/benchwin)."""
import numpy as np


def gray_small(rgb_u8: np.ndarray) -> np.ndarray:
    """`chains.face_of`: cv2 RGB2GRAY u8, INTER_AREA to 640x360."""
    import cv2

    return cv2.resize(cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY), (640, 360), interpolation=cv2.INTER_AREA)


def analysis224(pre: np.ndarray) -> np.ndarray:
    """`enhance_lut._analysis` of the unclipped pre-chain output (HWC float32) -> float32 HWC 224x224x3."""
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(np.ascontiguousarray(pre.transpose(2, 0, 1)))[None]
    return F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False, antialias=False)[0].permute(1, 2, 0).numpy()


class Svdlut:
    """The prototype's shipped SVDLUT PPR10K (enhance_lut.SVDLUT_SHIPPED): heads, EMA and `_transform` on given
    features."""

    def __init__(self) -> None:
        import enhance_lut

        self.m = enhance_lut.SVDLUT(enhance_lut.SVDLUT_SHIPPED, enhance_lut.SVDLUT_SHIPPED_CKPT, "resnet")
        self.reset()

    def reset(self) -> None:
        self.m.reset()

    def params(self, feat: np.ndarray, ema: float = 0.8):
        """features [512] -> the six predicted tensors after the EMA (`Enhancer._smooth`), as `_predict` computes them."""
        import torch
        from enhance_lut import _GRID_PER_CH, _GRID_V, _LUT_SV, _LUT_V

        m = self.m
        with torch.inference_mode():
            f = torch.from_numpy(np.asarray(feat, np.float32))[None]
            n_svd = 2 * _LUT_V * _LUT_SV + _LUT_SV
            svd = m._head("gen_2d_lut", "basis_luts_bank", f).view(-1, n_svd)
            u = svd[:, : _LUT_V * _LUT_SV].view(-1, _LUT_V, _LUT_SV)
            s = svd[:, _LUT_V * _LUT_SV: (_LUT_V + 1) * _LUT_SV]
            v = svd[:, (_LUT_V + 1) * _LUT_SV:].view(-1, _LUT_SV, _LUT_V)
            lut = torch.bmm(u * s.unsqueeze(1), v).view(3, 3, _LUT_V, _LUT_V)
            lw = m._head("gen_2d_lut_weight_bias", "basis_luts_bank", f).view(3, 4)
            grid = m._head("gen_2d_bilateral", "basis_grids_bank", f).view(3 * _GRID_PER_CH, 3, _GRID_V, _GRID_V)
            gw = m._head("gen_2d_grid_weight_bias", "basis_luts_bank", f).view(_GRID_PER_CH, 4 * 3)
            p = (lut, lw[:, :3], lw[:, 3], grid, gw[:, :9], gw[:, 9:])
        return m._smooth(p, ema)

    def apply(self, x_hwc: np.ndarray, params) -> np.ndarray:
        """x: float32 [H,W,3] sRGB -> SVDLUT output [H,W,3] in [0,1]."""
        import torch

        t = torch.from_numpy(np.ascontiguousarray(x_hwc.transpose(2, 0, 1), np.float32))[None]
        with torch.inference_mode():
            return self.m._transform(t, params).clamp_(0, 1)[0].permute(1, 2, 0).numpy()


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(1.0 / mse)
