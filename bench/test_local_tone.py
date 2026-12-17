"""chains.LocalTone on a synthetic backlit frame: off is identity; on, the window comes down, the room comes up, the
log-luma detail and the linear colour ratios stay."""
import numpy as np

import chains


def frame():
    rng = np.random.default_rng(1)
    x = np.full((1080, 1920, 3), 0.25, np.float32)
    x[:, 1200:] = 0.97  # a bright window
    x[300:800, 700:1100] = [0.35, 0.27, 0.22]  # a face
    return np.clip(x + rng.normal(0, 0.01, x.shape).astype(np.float32), 0, 1)


def test_off_is_identity():
    x = frame()
    assert chains.LocalTone(0.0)(x, {}) is x


def test_compresses_highlights_lifts_shadows_keeps_detail_and_colour():
    x = frame()
    ctx, tone = {}, chains.LocalTone(0.4)
    assert tone(x, ctx) is x  # a first frame only measures m
    y = tone(x, ctx)
    assert ctx["net_in"] is x
    assert y[:, 1400:].mean() < x[:, 1400:].mean() - 0.1  # window down
    assert y[:, :500].mean() > x[:, :500].mean() + 0.02  # room up
    lx, ly = chains.to_lin(x), chains.to_lin(y)
    # inside the flat room the gain is constant: log-luma detail unchanged
    dl = lambda v: np.log2(v[100:900, 100:400] @ chains.LUMA)  # noqa: E731
    assert abs(dl(ly).std() - dl(lx).std()) < 0.02 * dl(lx).std()
    # one gain per pixel in linear light: channel ratios kept on the face (no clipping there)
    f = np.s_[400:700, 800:1000]
    assert np.allclose(ly[f][..., 0] / ly[f][..., 1], lx[f][..., 0] / lx[f][..., 1], rtol=2e-3)


def test_mid_keeps_midtones():
    x = frame()
    y = chains.LocalTone(0.5, mid=True)(x, {})  # no measuring frame
    assert y[:, 1400:].mean() < x[:, 1400:].mean() - 0.05  # window down
    f = np.s_[400:700, 800:1000]
    assert abs(y[f].mean() - x[f].mean()) < 0.01  # face level kept


def test_anchor_unclipped_ignores_the_blown_window():
    x = np.full((1080, 1920, 3), 0.5, np.float32)
    x[:, 1200:] = 1.0  # clipped window, 37.5 % of the frame
    plain, unc = chains.MafTone(), chains.MafTone()
    unc.unclipped = True
    yp, yu = plain(x.copy(), {}), unc(x.copy(), {})
    assert plain.k < 0.7  # the window's p95 = 1 darkens everything
    assert unc.k == 1.0  # p95 of the room (lin 0.21) is under the target: no darkening
    assert yu[:, :500].mean() > yp[:, :500].mean() + 0.05
