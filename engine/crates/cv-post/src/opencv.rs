//! Exact CPU port of OpenCV's `getGaussianKernel` with the `GaussianBlur` kernel size rule (smooth.dispatch.cpp), for
//! the sharpen's blur.

/// `cvRound` (lrint in the default rounding mode: ties to even).
fn cv_round(v: f64) -> i64 {
    v.round_ties_even() as i64
}

/// Kernel size `cv2.GaussianBlur(src, (0, 0), sigma)` picks for a float image: `cvRound(sigma * 4 * 2 + 1) | 1`.
pub(crate) fn gaussian_ksize(sigma: f64) -> usize {
    cv_round(sigma * 8.0 + 1.0) as usize | 1
}

/// `cv::getGaussianKernel(n, sigma, CV_32F)` for odd `n` and `sigma > 0` (getGaussianKernelBitExact, here in double
/// precision): calls `put(i, k_i)` for `i` in `0..n`.
pub(crate) fn gaussian_kernel(n: usize, sigma: f64, mut put: impl FnMut(usize, f32)) {
    let scale2x = -0.125 / (sigma * sigma);
    let half = (n - 1) / 2;
    let t = |i: usize| {
        let x = 2.0 * i as f64 + 1.0 - n as f64; // twice the offset from the centre
        (x * x * scale2x).exp()
    };
    let sum = 2.0 * (0..half).map(t).sum::<f64>() + 1.0;
    let mul = 1.0 / sum;
    for i in 0..half {
        let k = (t(i) * mul) as f32;
        put(i, k);
        put(n - 1 - i, k);
    }
    put(half, mul as f32);
}
