"""The engine's NV12 input shader (engine/crates/cv-gpu/shaders/nv12_to_rgba.comp), step by step in numpy, against
benchwin.nv12_to_rgb (cv2's chroma resize + float32 math): they must agree exactly, so a change to either shows here.

    uv run --project win python -m pytest win/test_nv12_spec.py
"""
import numpy as np
import pytest

_SRC = (__import__("pathlib").Path(__file__).parent / "benchwin.py").read_text()
ns = {}  # benchwin's conversion alone (importing benchwin sets up the private data folder)
exec(_SRC[_SRC.index("_RANGE_FULL"):_SRC.index("def take_meta")], ns)
exec(_SRC[_SRC.index("def nv12_to_rgb"):_SRC.index("def take_frames")], ns)
nv12_to_rgb = ns["nv12_to_rgb"]


def taps(n_dst, n_src):
    s = (np.arange(n_dst) + 0.5) * 0.5 - 0.5
    j = np.floor(s).astype(int); k = np.rint((s - j) * 4).astype(int)
    return np.clip(j, 0, n_src-1), np.clip(j+1, 0, n_src-1), (4-k)*512, k*512

def up(p, w, h):
    y0, y1, b0, b1 = taps(h, h//2); x0, x1, a0, a1 = taps(w, w//2)
    S0 = p[y0][:, x0]*a0 + p[y0][:, x1]*a1
    S1 = p[y1][:, x0]*a0 + p[y1][:, x1]*a1
    return ((((S0 >> 4)*b0[:, None]) >> 16) + (((S1 >> 4)*b1[:, None]) >> 16) + 2) >> 2

def shader(buf, w, h, full, kr, kb):
    a = np.frombuffer(buf, np.uint8)
    Y = a[:w*h].reshape(h, w)
    UV = a[w*h:].reshape(h//2, w//2, 2).astype(np.int64)
    f32 = np.float32
    u = up(UV[..., 0], w, h).astype(f32) - f32(128); v = up(UV[..., 1], w, h).astype(f32) - f32(128)
    y = Y.astype(f32)
    if full: ys = cs = f32(1)
    else: y = y - f32(16); ys, cs = f32(255/219), f32(255/224)
    y, u, v = y*ys, u*cs, v*cs
    r = y + f32(2*(1-kr))*v
    b = y + f32(2*(1-kb))*u
    g = (y - f32(kr)*r - f32(kb)*b) / f32(1-kr-kb)
    return (np.clip(np.stack([r, g, b], -1), 0, 255) + f32(0.5)).astype(np.uint8)


@pytest.mark.parametrize("w,h", [(64, 36), (1920, 1080)])
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("mat", [1, 2])
def test_shader_spec_matches_bench(w, h, full, mat):
    kr, kb = ns["_MATRIX"][mat]
    buf = np.random.default_rng(w + 2 * full + mat).integers(0, 256, w * h * 3 // 2, dtype=np.uint8).tobytes()
    ref = nv12_to_rgb(buf, {"width": w, "height": h, "nominal_range": 1 if full else 2, "yuv_matrix": mat})
    assert np.array_equal(ref, shader(buf, w, h, full, kr, kb))
