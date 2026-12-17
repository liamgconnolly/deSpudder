//! Picture numbers shared by the offline render and the live snap: temporal grain and blotch of a luma box, CIELAB
//! means, and CIEDE2000 / luma error between two frames (BT.709 full-range NV12, as the engine outputs).

/// Over box [x, y, w, h] of two luma planes (row pitch `pitch`): the SD of their difference, the SD of its 32x32
/// block means (whole blocks only; the box's own when it is smaller), and the mean of `b`.
pub fn temporal_noise(a: &[u8], b: &[u8], pitch: usize, [x, y, w, h]: [usize; 4]) -> (f64, f64, f64) {
    let (bw, bh) = ((w / 32).max(1), (h / 32).max(1));
    let (sx, sy) = (w.min(32), h.min(32));
    let (mut s, mut s2, mut sum, mut blocks) = (0.0, 0.0, 0.0, vec![0.0; bw * bh]);
    for r in 0..h {
        for c in 0..w {
            let d = b[(y + r) * pitch + x + c] as f64 - a[(y + r) * pitch + x + c] as f64;
            s += d;
            s2 += d * d;
            sum += b[(y + r) * pitch + x + c] as f64;
            if r / sy < bh && c / sx < bw {
                blocks[r / sy * bw + c / sx] += d / (sx * sy) as f64;
            }
        }
    }
    let sd = |s: f64, s2: f64, n: f64| (s2 / n - (s / n).powi(2)).max(0.0).sqrt();
    let (bs, bs2) = blocks.iter().fold((0.0, 0.0), |(s, s2), v| (s + v, s2 + v * v));
    (sd(s, s2, (w * h) as f64), sd(bs, bs2, blocks.len() as f64), sum / (w * h) as f64)
}

/// Grain within one frame over box [x, y, w, h] of a luma plane (row pitch `pitch`): the SD of each pixel's difference
/// from its 3x3 mean (box interior). Unlike `temporal_noise` it does not need two independent frames (the snap's two
/// frames share the engine's temporal history, so their difference understates the grain).
pub fn spatial_grain(f: &[u8], pitch: usize, [x, y, w, h]: [usize; 4]) -> f64 {
    let (mut s, mut s2, mut n) = (0.0, 0.0, 0.0);
    for r in y + 1..(y + h).saturating_sub(1) {
        for c in x + 1..(x + w).saturating_sub(1) {
            let m: u32 = (r - 1..=r + 1)
                .map(|rr| f[rr * pitch + c - 1..=rr * pitch + c + 1].iter().map(|&v| v as u32).sum::<u32>())
                .sum();
            let d = f[r * pitch + c] as f64 - m as f64 / 9.0;
            (s, s2, n) = (s + d, s2 + d * d, n + 1.0);
        }
    }
    if n == 0.0 { 0.0 } else { (s2 / n - (s / n).powi(2)).max(0.0).sqrt() }
}

/// CIELAB (D65) of pixel (`xx`, `yy`) of a BT.709 full-range NV12 frame `w0` pixels wide and `h0` high.
pub fn lab_px(f: &[u8], w0: usize, h0: usize, xx: usize, yy: usize) -> [f64; 3] {
    let lin = |v: f64| if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
    let ft = |t: f64| if t > 216.0 / 24389.0 { t.cbrt() } else { (24389.0 / 27.0 * t + 16.0) / 116.0 };
    let luma = f[yy * w0 + xx] as f64 / 255.0;
    let c = w0 * h0 + (yy / 2) * w0 + (xx / 2) * 2;
    let (cb, cr) = ((f[c] as f64 - 128.0) / 255.0, (f[c + 1] as f64 - 128.0) / 255.0);
    let r = lin((luma + 1.5748 * cr).clamp(0.0, 1.0));
    let g = lin((luma - 0.1873 * cb - 0.4681 * cr).clamp(0.0, 1.0));
    let b = lin((luma + 1.8556 * cb).clamp(0.0, 1.0));
    let (fx, fy, fz) = (
        ft((0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047),
        ft(0.2126 * r + 0.7152 * g + 0.0722 * b),
        ft((0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883),
    );
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// The box's pixels at stride 4 (x, y).
pub fn samples([x, y, w, h]: [usize; 4], w0: usize, h0: usize) -> impl Iterator<Item = (usize, usize)> {
    (y..(y + h).min(h0)).step_by(4).flat_map(move |yy| (x..(x + w).min(w0)).step_by(4).map(move |xx| (xx, yy)))
}

/// Over box [x, y, w, h] of a BT.709 full-range NV12 frame (`w0` x `h0`), every 4th pixel: the means of CIELAB L*, a*,
/// b* (D65) and of the chroma C*.
pub fn lab_means(f: &[u8], w0: usize, h0: usize, b: [usize; 4]) -> [f64; 4] {
    let (mut acc, mut n) = ([0f64; 4], 0usize);
    for (xx, yy) in samples(b, w0, h0) {
        let [l, a, bb] = lab_px(f, w0, h0, xx, yy);
        acc[0] += l;
        acc[1] += a;
        acc[2] += bb;
        acc[3] += a.hypot(bb);
        n += 1;
    }
    acc.map(|v| v / n.max(1) as f64)
}

/// Over the box, every 4th pixel, of two NV12 frames: (the mean CIEDE2000 between them, the mean squared luma
/// difference in code values).
pub fn distance(p: &[u8], q: &[u8], w0: usize, h0: usize, b: [usize; 4]) -> (f64, f64) {
    let (mut de, mut se, mut n) = (0f64, 0f64, 0usize);
    for (xx, yy) in samples(b, w0, h0) {
        de += de2000(lab_px(p, w0, h0, xx, yy), lab_px(q, w0, h0, xx, yy));
        se += (p[yy * w0 + xx] as f64 - q[yy * w0 + xx] as f64).powi(2);
        n += 1;
    }
    (de / n.max(1) as f64, se / n.max(1) as f64)
}

/// CIEDE2000 (Sharma, Wu and Dalal 2005), kL = kC = kH = 1.
pub fn de2000([l1, a1, b1]: [f64; 3], [l2, a2, b2]: [f64; 3]) -> f64 {
    use std::f64::consts::PI;
    let deg = |r: f64| r * 180.0 / PI;
    let rad = |d: f64| d * PI / 180.0;
    let cbar = (a1.hypot(b1) + a2.hypot(b2)) / 2.0;
    let g = 0.5 * (1.0 - (cbar.powi(7) / (cbar.powi(7) + 25f64.powi(7))).sqrt());
    let (a1p, a2p) = ((1.0 + g) * a1, (1.0 + g) * a2);
    let (c1p, c2p) = (a1p.hypot(b1), a2p.hypot(b2));
    let hp = |b: f64, a: f64| if b == 0.0 && a == 0.0 { 0.0 } else { deg(b.atan2(a)).rem_euclid(360.0) };
    let (h1p, h2p) = (hp(b1, a1p), hp(b2, a2p));
    let dlp = l2 - l1;
    let dcp = c2p - c1p;
    let dhp = if c1p * c2p == 0.0 {
        0.0
    } else if (h2p - h1p).abs() <= 180.0 {
        h2p - h1p
    } else if h2p - h1p > 180.0 {
        h2p - h1p - 360.0
    } else {
        h2p - h1p + 360.0
    };
    let dhh = 2.0 * (c1p * c2p).sqrt() * rad(dhp / 2.0).sin();
    let lbp = (l1 + l2) / 2.0;
    let cbp = (c1p + c2p) / 2.0;
    let hbp = if c1p * c2p == 0.0 {
        h1p + h2p
    } else if (h1p - h2p).abs() <= 180.0 {
        (h1p + h2p) / 2.0
    } else if h1p + h2p < 360.0 {
        (h1p + h2p + 360.0) / 2.0
    } else {
        (h1p + h2p - 360.0) / 2.0
    };
    let t = 1.0 - 0.17 * rad(hbp - 30.0).cos() + 0.24 * rad(2.0 * hbp).cos() + 0.32 * rad(3.0 * hbp + 6.0).cos()
        - 0.20 * rad(4.0 * hbp - 63.0).cos();
    let dth = 30.0 * (-((hbp - 275.0) / 25.0).powi(2)).exp();
    let rc = 2.0 * (cbp.powi(7) / (cbp.powi(7) + 25f64.powi(7))).sqrt();
    let sl = 1.0 + 0.015 * (lbp - 50.0).powi(2) / (20.0 + (lbp - 50.0).powi(2)).sqrt();
    let sc = 1.0 + 0.045 * cbp;
    let sh = 1.0 + 0.015 * cbp * t;
    let rt = -rad(2.0 * dth).sin() * rc;
    ((dlp / sl).powi(2) + (dcp / sc).powi(2) + (dhh / sh).powi(2) + rt * (dcp / sc) * (dhh / sh)).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spatial_grain_of_flat_and_checker() {
        let flat = vec![100u8; 64 * 64];
        assert_eq!(spatial_grain(&flat, 64, [0, 0, 64, 64]), 0.0);
        let checker: Vec<u8> = (0..64 * 64).map(|i| if (i % 64 + i / 64) % 2 == 0 { 110 } else { 90 }).collect();
        // each pixel is 10 from the mean of the two levels; its 3x3 mean is 1/9 of the way back: 10 * 8/9
        assert!((spatial_grain(&checker, 64, [0, 0, 64, 64]) - 80.0 / 9.0).abs() < 1e-9);
    }

    #[test]
    fn lab_means_reads_grey_and_warm() {
        let (w, h) = (16, 8);
        let mut f = vec![128u8; w * h * 3 / 2];
        let g = lab_means(&f, w, h, [0, 0, w, h]);
        assert!((g[0] - 53.6).abs() < 0.5 && g[1].abs() < 0.2 && g[2].abs() < 0.2, "{g:?}");
        // Cb below and Cr above neutral: warm (b* and a* up)
        f[w * h..].chunks_mut(2).for_each(|c| (c[0], c[1]) = (110, 140));
        let warm = lab_means(&f, w, h, [0, 0, w, h]);
        assert!(warm[2] > 10.0 && warm[1] > 0.0 && warm[3] > 10.0, "{warm:?}");
    }

    #[test]
    fn temporal_noise_splits_grain_and_blotch() {
        let (w, h) = (128, 64);
        let a = vec![100u8; w * h];
        // a flat +4 shift: no spread at all
        assert_eq!(temporal_noise(&a, &vec![104u8; w * h], w, [0, 0, w, h]), (0.0, 0.0, 104.0));
        // checkerboard +-4: grain 4, the block means cancel
        let b: Vec<u8> = (0..w * h).map(|i| if (i % w + i / w) % 2 == 0 { 104 } else { 96 }).collect();
        let (g, l, _) = temporal_noise(&a, &b, w, [0, 0, w, h]);
        assert!((g - 4.0).abs() < 1e-9 && l < 1e-9, "{g} {l}");
        // the left half +8: half the blocks move, grain and blotch both 4
        let c: Vec<u8> = (0..w * h).map(|i| if i % w < 64 { 108 } else { 100 }).collect();
        let (g, l, _) = temporal_noise(&a, &c, w, [0, 0, w, h]);
        assert!((g - 4.0).abs() < 1e-9 && (l - 4.0).abs() < 1e-9, "{g} {l}");
    }

    #[test]
    fn de2000_matches_sharma_pairs() {
        // Sharma, Wu and Dalal's test data, pairs 1, 7 and 17
        for (p, q, want) in [
            ([50.0, 2.6772, -79.7751], [50.0, 0.0, -82.7485], 2.0425),
            ([50.0, 0.0, 0.0], [50.0, -1.0, 2.0], 2.3669),
            ([50.0, 2.5, 0.0], [56.0, -27.0, -3.0], 31.9030),
        ] {
            let d = de2000(p, q);
            assert!((d - want).abs() < 1e-3, "{p:?} {q:?}: {d}");
        }
    }
}
