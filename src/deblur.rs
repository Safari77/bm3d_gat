//! BM3D-DEB: Non-blind image deblurring and deconvolution (Dabov et al., 2008).
//!
//! Implements the two-stage regularized Fourier inversion + colored-noise 3D
//! collaborative filtering scheme of Dabov, Foi, Katkovnik, and Egiazarian (2008),
//! *"Image restoration by sparse 3D transform-domain collaborative filtering"*:
//!
//! 1. **Stage 1 — Regularized Inversion (RI) + Hard Thresholding**:
//!    - Computes the frequency-domain Tikhonov regularized inverse filter
//!      `RI(f) = conj(V(f)) / (|V(f)|² + λ_RI)`, where `V` is the optical transfer
//!      function (OTF) of the point-spread function (PSF).
//!    - Filters the blurred observation `z` to obtain `z_RI` and propagates the
//!      resulting colored noise power spectral density `σ² |RI(f)|²` onto the 2D
//!      patch transform basis for collaborative hard-thresholding, yielding the
//!      pilot estimate `ŷ_RI`.
//! 2. **Stage 2 — Regularized Wiener Inversion (RWI) + Empirical Wiener Filtering**:
//!    - Uses the Stage-1 estimate `ŷ_RI` to form the empirical signal PSD `S_y(f)`
//!      and the regularized Wiener inverse filter
//!      `RWI(f) = conj(V(f)) · S_y(f) / (|V(f)|² · S_y(f) + α · σ²)`.
//!    - Filters `z` with `RWI` to obtain `z_RWI`, propagates the colored noise PSD
//!      `σ² |RWI(f)|²` onto the 2D patch transform basis, and runs collaborative
//!      3D Wiener filtering using `ŷ_RI` for both block matching and shrinkage weights.

use std::cmp::Ordering;
use std::sync::Arc;

use ndarray::{Array2, ArrayView2, s};
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

use crate::float_trait::Bm3dFloat;
use crate::pipeline::{
    Bm3dKernelConfig, Bm3dMode, Bm3dPlans, KernelScratchPool, check_image_size, check_step_size,
    resolve_use_hadamard, run_bm3d_step_stationary_colored,
};
use crate::transforms::{fft2d, ifft2d_view, wht2d_8x8_forward_into_view};

/// Default additive noise standard deviation (`0.0` triggers automatic estimation).
const DEFAULT_SIGMA: f64 = 0.0;

/// Default Stage-1 Regularized Inverse (RI) regularization multiplier.
const DEFAULT_REG_RI: f64 = 1.0;

/// Default Stage-2 Regularized Wiener Inverse (RWI) regularization multiplier (`alpha`),
/// matching Dabov et al. (2008).
const DEFAULT_REG_RWI: f64 = 5e-3;

/// Default patch size for 2D/3D collaborative filtering.
const DEFAULT_PATCH_SIZE: usize = 8;

/// Default stride between reference patches.
const DEFAULT_STEP_SIZE: usize = 3;

/// Default block-matching search window edge length.
const DEFAULT_SEARCH_WINDOW: usize = 24;

/// Default maximum matched patches per 3D collaborative group.
const DEFAULT_MAX_MATCHES: usize = 16;

/// Default 3D hard-thresholding multiplier (`lambda_3D`).
const DEFAULT_THRESHOLD: f64 = 2.7;

/// Scale factor converting Median Absolute Deviation (MAD) to Gaussian standard deviation
/// (`1 / Phi^{-1}(0.75)`).
const MAD_TO_SIGMA: f64 = 1.482_602_218_505_602;

/// Minimum relative noise floor in normalized unit-RMS coordinates to keep Fourier
/// inversion well-conditioned on noiseless synthetic inputs.
const MIN_NORMALIZED_SIGMA: f64 = 1e-4;

/// Numerical floor guarding Fourier filter denominators at simultaneous OTF zeros.
const DENOM_EPSILON: f64 = 1e-15;

/// Minimum PSF DC magnitude treated as non-zero when restoring global mean brightness.
const DC_GAIN_EPSILON: f64 = 1e-6;

/// Configuration for [`bm3d_deblur`] and [`bm3d_deblur_with_plans`].
///
/// Construct with [`Default::default()`] and override desired fields.
///
/// # Examples
///
/// ```
/// use bm3d_core::Bm3dDeblurConfig;
///
/// let config = Bm3dDeblurConfig::<f32> {
///     sigma: 0.02,
///     reg_rwi: 1.0,
///     ..Default::default()
/// };
/// assert!(config.validate().is_ok());
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Bm3dDeblurConfig<F: Bm3dFloat> {
    /// Additive white Gaussian noise standard deviation of the blurred input image.
    /// When `0.0`, it is automatically estimated via [`estimate_white_noise_sigma`].
    /// Default: `0.0`.
    pub sigma: F,
    /// Stage-1 Regularized Inverse (RI) regularization multiplier.
    /// Scales the flat-prior noise-to-signal ratio in `RI(f) = conj(V) / (|V|² + λ_RI)`.
    /// Default: `1.0`.
    pub reg_ri: F,
    /// Stage-2 Regularized Wiener Inverse (RWI) regularization multiplier (`α`) in
    /// `RWI(f) = conj(V) · S_y / (|V|² · S_y + α · σ²)`.
    /// Default: `5e-3` (Dabov et al., 2008).
    pub reg_rwi: F,
    /// Patch edge length in pixels for both BM3D stages.
    /// Default: `8`.
    pub patch_size: usize,
    /// Stride between reference patches (`1..=patch_size`).
    /// Default: `3`.
    pub step_size: usize,
    /// Block-matching search window edge length in pixels.
    /// Default: `24`.
    pub search_window: usize,
    /// Maximum number of similar patches per 3D group.
    /// Default: `16`.
    pub max_matches: usize,
    /// Candidate-search stride inside the search window (`None` searches every position).
    /// Default: `None`.
    pub search_step: Option<usize>,
    /// Stage-1 3D hard-thresholding multiplier (`λ_3D`).
    /// Default: `2.7`.
    pub threshold: F,
    /// Optional per-call override for the `8x8` Walsh-Hadamard fast path.
    /// Default: `None`.
    pub use_hadamard_fast_path: Option<bool>,
}

impl<F: Bm3dFloat> Default for Bm3dDeblurConfig<F> {
    fn default() -> Self {
        Self {
            sigma: F::from_f64_c(DEFAULT_SIGMA),
            reg_ri: F::from_f64_c(DEFAULT_REG_RI),
            reg_rwi: F::from_f64_c(DEFAULT_REG_RWI),
            patch_size: DEFAULT_PATCH_SIZE,
            step_size: DEFAULT_STEP_SIZE,
            search_window: DEFAULT_SEARCH_WINDOW,
            max_matches: DEFAULT_MAX_MATCHES,
            search_step: None,
            threshold: F::from_f64_c(DEFAULT_THRESHOLD),
            use_hadamard_fast_path: None,
        }
    }
}

impl<F: Bm3dFloat> Bm3dDeblurConfig<F> {
    /// Creates a new configuration initialized with default parameters.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Validates all configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns an error description if any numeric parameter is non-finite or out of range,
    /// or if `step_size` exceeds `patch_size`.
    pub fn validate(&self) -> Result<(), String> {
        if !self.sigma.is_finite() || self.sigma < F::zero() {
            return Err("sigma must be finite and >= 0".to_string());
        }
        if !self.reg_ri.is_finite() || self.reg_ri <= F::zero() {
            return Err("reg_ri must be finite and > 0".to_string());
        }
        if !self.reg_rwi.is_finite() || self.reg_rwi <= F::zero() {
            return Err("reg_rwi must be finite and > 0".to_string());
        }
        if self.patch_size == 0 {
            return Err("patch_size must be > 0".to_string());
        }
        check_step_size(self.step_size, self.patch_size)?;
        if self.search_window == 0 {
            return Err("search_window must be > 0".to_string());
        }
        if self.max_matches == 0 {
            return Err("max_matches must be > 0".to_string());
        }
        if self.search_step == Some(0) {
            return Err("search_step must be > 0 (or None for default)".to_string());
        }
        if !self.threshold.is_finite() || self.threshold < F::zero() {
            return Err("threshold must be finite and >= 0".to_string());
        }
        Ok(())
    }

    #[inline]
    fn resolved_search_step(&self) -> usize {
        self.search_step.unwrap_or(1)
    }
}

/// Builds a normalized separable 2D Gaussian point-spread function indexed `[row, col]`.
///
/// Each axis is truncated at `ceil(4 * sigma)` (`size = 2 * radius + 1`). Any axis with
/// `sigma <= 0` (or non-finite `sigma`) collapses to length `1`, so `(0, 0)` produces a
/// `1x1` unit impulse (delta PSF) and `(0, sigma_x)` produces a `1xW` horizontal blur.
///
/// # Examples
///
/// ```
/// use bm3d_core::gaussian_psf;
///
/// let psf = gaussian_psf::<f32>(1.2, 1.2);
/// assert_eq!(psf.dim(), (11, 11));
/// assert!((psf.sum() - 1.0).abs() < 1e-6);
/// ```
#[must_use]
pub fn gaussian_psf<F: Bm3dFloat>(sigma_y: F, sigma_x: F) -> Array2<F> {
    let ky = gaussian_kernel_1d(sigma_y);
    let kx = gaussian_kernel_1d(sigma_x);
    let rows = ky.len();
    let cols = kx.len();

    let mut psf = Array2::<F>::zeros((rows, cols));
    let mut total = F::zero();
    for (r, &vy) in ky.iter().enumerate() {
        for (c, &vx) in kx.iter().enumerate() {
            let val = vy * vx;
            psf[[r, c]] = val;
            total += val;
        }
    }

    if total > F::zero() {
        let inv = F::one() / total;
        psf.mapv_inplace(|v| v * inv);
    }
    psf
}

/// Builds a normalized uniform (boxcar) 2D point-spread function of shape `(rows, cols)`.
///
/// Every entry equals `1 / (rows * cols)` so the kernel sums to `1.0`. If either dimension
/// is `0`, returns an empty `(rows, cols)` array.
///
/// # Examples
///
/// ```
/// use bm3d_core::boxcar_psf;
///
/// let psf = boxcar_psf::<f32>(3, 5);
/// assert_eq!(psf.dim(), (3, 5));
/// assert!((psf.sum() - 1.0).abs() < 1e-6);
/// ```
#[must_use]
pub fn boxcar_psf<F: Bm3dFloat>(rows: usize, cols: usize) -> Array2<F> {
    let Some(area) = rows.checked_mul(cols) else {
        return Array2::zeros((0, 0));
    };
    if area == 0 {
        return Array2::zeros((rows, cols));
    }
    let val = F::one() / F::usize_as(area);
    Array2::from_elem((rows, cols), val)
}

/// Estimates the additive white Gaussian noise standard deviation of a 2D image.
///
/// Applies the unit-L2-norm `3x3` mixed second-difference operator
/// `K = (1/6) * [1, -2, 1]^T * [1, -2, 1]` (Immerkaer, 1996) on interior pixels and
/// scales the Median Absolute Deviation (MAD) of the high-pass residuals by
/// `1 / Φ⁻¹(0.75) ≈ 1.4826`. Because `K` has two vanishing moments along both axes,
/// smooth gradients and blurred image structure are suppressed while pixel-level white
/// noise passes with unit variance gain.
///
/// # Examples
///
/// ```
/// use bm3d_core::estimate_white_noise_sigma;
/// use ndarray::Array2;
///
/// let flat = Array2::<f32>::from_elem((32, 32), 0.5);
/// assert_eq!(estimate_white_noise_sigma(flat.view()), 0.0);
/// ```
#[must_use]
pub fn estimate_white_noise_sigma<F: Bm3dFloat>(image: ArrayView2<F>) -> F {
    let (rows, cols) = image.dim();
    if rows == 0 || cols == 0 {
        return F::zero();
    }

    let mut residuals: Vec<F> = if rows >= 3 && cols >= 3 {
        let cap = (rows - 2).saturating_mul(cols - 2);
        let mut buf = Vec::with_capacity(cap);
        let two = F::from_f64_c(2.0);
        let four = F::from_f64_c(4.0);
        let inv_six = F::from_f64_c(1.0 / 6.0);

        for r in 1..(rows - 1) {
            for c in 1..(cols - 1) {
                let top = image[[r - 1, c - 1]] - two * image[[r - 1, c]] + image[[r - 1, c + 1]];
                let mid = -two * image[[r, c - 1]] + four * image[[r, c]] - two * image[[r, c + 1]];
                let bot = image[[r + 1, c - 1]] - two * image[[r + 1, c]] + image[[r + 1, c + 1]];
                let val = (top + mid + bot) * inv_six;
                if val.is_finite() {
                    buf.push(val);
                }
            }
        }
        buf
    } else if cols >= 3 {
        let mut buf = Vec::with_capacity(rows.saturating_mul(cols - 2));
        let two = F::from_f64_c(2.0);
        let norm = F::from_f64_c(1.0 / 6.0_f64.sqrt());
        for r in 0..rows {
            for c in 1..(cols - 1) {
                let val = (image[[r, c - 1]] - two * image[[r, c]] + image[[r, c + 1]]) * norm;
                if val.is_finite() {
                    buf.push(val);
                }
            }
        }
        buf
    } else if rows >= 3 {
        let mut buf = Vec::with_capacity((rows - 2).saturating_mul(cols));
        let two = F::from_f64_c(2.0);
        let norm = F::from_f64_c(1.0 / 6.0_f64.sqrt());
        for r in 1..(rows - 1) {
            for c in 0..cols {
                let val = (image[[r - 1, c]] - two * image[[r, c]] + image[[r + 1, c]]) * norm;
                if val.is_finite() {
                    buf.push(val);
                }
            }
        }
        buf
    } else if cols == 2 {
        let mut buf = Vec::with_capacity(rows);
        let norm = F::from_f64_c(std::f64::consts::FRAC_1_SQRT_2);
        for r in 0..rows {
            let val = (image[[r, 1]] - image[[r, 0]]) * norm;
            if val.is_finite() {
                buf.push(val);
            }
        }
        buf
    } else if rows == 2 {
        let mut buf = Vec::with_capacity(cols);
        let norm = F::from_f64_c(std::f64::consts::FRAC_1_SQRT_2);
        for c in 0..cols {
            let val = (image[[1, c]] - image[[0, c]]) * norm;
            if val.is_finite() {
                buf.push(val);
            }
        }
        buf
    } else {
        return F::zero();
    };

    if residuals.is_empty() {
        return F::zero();
    }

    let med = median_in_place(&mut residuals);
    for v in &mut residuals {
        *v = (*v - med).abs();
    }
    let mad = median_in_place(&mut residuals);
    mad * F::from_f64_c(MAD_TO_SIGMA)
}

/// Restores a blurred and noisy 2D image using the two-stage BM3D-DEB scheme.
///
/// Creates patch/group FFT plans internally and delegates to [`bm3d_deblur_with_plans`].
///
/// # Errors
///
/// Returns an error if:
/// - `config` fails [`Bm3dDeblurConfig::validate`],
/// - `blurred` is smaller than `config.patch_size` in either dimension,
/// - `blurred` or `psf` contains non-finite values,
/// - `psf` is empty or identically zero.
///
/// # Examples
///
/// ```
/// use bm3d_core::{Bm3dDeblurConfig, bm3d_deblur, gaussian_psf};
/// use ndarray::Array2;
///
/// let image = Array2::<f32>::from_elem((32, 32), 0.5);
/// let psf = gaussian_psf::<f32>(1.0, 1.0);
/// let config = Bm3dDeblurConfig {
///     sigma: 0.01,
///     ..Default::default()
/// };
/// let restored = bm3d_deblur(image.view(), psf.view(), &config)?;
/// assert_eq!(restored.dim(), (32, 32));
/// # Ok::<(), String>(())
/// ```
pub fn bm3d_deblur<F: Bm3dFloat>(
    blurred: ArrayView2<F>,
    psf: ArrayView2<F>,
    config: &Bm3dDeblurConfig<F>,
) -> Result<Array2<F>, String> {
    config.validate()?;
    let plans = Bm3dPlans::new(config.patch_size, config.max_matches);
    bm3d_deblur_with_plans(blurred, psf, config, &plans)
}

/// Restores a blurred and noisy 2D image using pre-computed [`Bm3dPlans`].
///
/// Useful when deblurring multiple images or frames sharing the same `patch_size` and
/// `max_matches` to amortize FFT plan construction.
///
/// # Errors
///
/// Returns an error under the same conditions as [`bm3d_deblur`], or if `plans` was
/// created for a different `patch_size` or a smaller `max_matches` than `config`.
pub fn bm3d_deblur_with_plans<F: Bm3dFloat>(
    blurred: ArrayView2<F>,
    psf: ArrayView2<F>,
    config: &Bm3dDeblurConfig<F>,
    plans: &Bm3dPlans<F>,
) -> Result<Array2<F>, String> {
    config.validate()?;

    let (rows, cols) = blurred.dim();
    check_image_size(rows, cols, config.patch_size)?;
    if plans.patch_size() != config.patch_size {
        return Err(format!(
            "Bm3dPlans patch_size ({}) does not match config.patch_size ({})",
            plans.patch_size(),
            config.patch_size
        ));
    }
    if plans.max_matches() < config.max_matches {
        return Err(format!(
            "Bm3dPlans max_matches ({}) is smaller than config.max_matches ({})",
            plans.max_matches(),
            config.max_matches
        ));
    }
    if blurred.iter().any(|v| !v.is_finite()) {
        return Err("blurred input image contains non-finite values".to_string());
    }

    let (psf_rows, psf_cols) = psf.dim();
    if psf_rows == 0 || psf_cols == 0 {
        return Err("psf must be non-empty".to_string());
    }
    if psf.iter().any(|v| !v.is_finite()) {
        return Err("psf contains non-finite values".to_string());
    }
    let psf_energy: F = psf.iter().map(|&v| v * v).sum();
    if psf_energy <= F::zero() {
        return Err("psf must not be identically zero".to_string());
    }

    let pixel_count = rows
        .checked_mul(cols)
        .ok_or_else(|| "image dimension overflow".to_string())?;
    let inv_pixels = F::one() / F::usize_as(pixel_count);

    // Center and normalize to unit-RMS working coordinates so Fourier power spectra and
    // collaborative Wiener epsilons stay well-conditioned across arbitrary intensity scales.
    let mean: F = blurred.iter().copied().sum::<F>() * inv_pixels;
    let var_z: F = blurred
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<F>()
        * inv_pixels;

    let raw_sigma = if config.sigma > F::zero() {
        config.sigma
    } else {
        estimate_white_noise_sigma(blurred)
    };

    let psf_dc: F = psf.iter().copied().sum();
    let dc_restored = if psf_dc.abs() > F::from_f64_c(DC_GAIN_EPSILON) {
        mean / psf_dc
    } else {
        F::zero()
    };

    let scale = (var_z + raw_sigma * raw_sigma).sqrt();
    let denom_eps = F::from_f64_c(DENOM_EPSILON);
    if scale <= denom_eps {
        return Ok(Array2::from_elem((rows, cols), dc_restored));
    }

    let inv_scale = F::one() / scale;
    let z_centered = blurred.mapv(|v| (v - mean) * inv_scale);
    let sigma = (raw_sigma * inv_scale).max(F::from_f64_c(MIN_NORMALIZED_SIGMA));
    let sigma_sq = sigma * sigma;
    let var_z_norm = var_z * inv_scale * inv_scale;
    let var_y_prior = (var_z_norm - sigma_sq).max(sigma_sq);

    // Padded FFT domain for Fourier deconvolution: reflective extension with a smooth
    // outer-guard cosine blend eliminates wrap-around border ringing and guarantees the
    // FFT grid is at least as large as the PSF even on minimum-size images.
    let rad_y = psf_rows / 2;
    let rad_x = psf_cols / 2;
    let pad_y = if psf_rows > 1 {
        (4 * rad_y).max(psf_rows)
    } else {
        0
    };
    let pad_x = if psf_cols > 1 {
        (4 * rad_x).max(psf_cols)
    } else {
        0
    };
    let fft_rows = rows
        .checked_add(2 * pad_y)
        .ok_or_else(|| "padded row dimension overflow".to_string())?;
    let fft_cols = cols
        .checked_add(2 * pad_x)
        .ok_or_else(|| "padded col dimension overflow".to_string())?;
    let fft_pixels = fft_rows
        .checked_mul(fft_cols)
        .ok_or_else(|| "padded image area overflow".to_string())?;

    let mut planner = FftPlanner::<F>::new();
    let fft_row = planner.plan_fft_forward(fft_cols);
    let fft_col = planner.plan_fft_forward(fft_rows);
    let ifft_row = planner.plan_fft_inverse(fft_cols);
    let ifft_col = planner.plan_fft_inverse(fft_rows);

    let otf = psf_to_otf(psf, fft_rows, fft_cols, &fft_row, &fft_col);
    let z_padded = pad_reflective_tapered(z_centered.view(), pad_y, pad_x);
    let z_fft = fft2d(z_padded.view(), &fft_row, &fft_col);

    let use_hadamard = resolve_use_hadamard(config.patch_size, config.use_hadamard_fast_path);
    let search_step = config.resolved_search_step();
    let mut scratch_pool = KernelScratchPool::<F>::new();
    let dc_eps_sq = F::from_f64_c(DC_GAIN_EPSILON * DC_GAIN_EPSILON);

    // =========================================================================
    // Stage 1: Regularized Inversion (RI) + BM3D Hard Thresholding
    // =========================================================================
    // RI(f) = conj(V(f)) / (|V(f)|² + λ_RI), with λ_RI = reg_ri * σ² / σ_y².
    let lambda_ri = config.reg_ri * (sigma_sq / var_y_prior);
    let mut z_ri_fft = Array2::<Complex<F>>::zeros((fft_rows, fft_cols));
    let mut psd_ri = Array2::<Complex<F>>::zeros((fft_rows, fft_cols));

    for r in 0..fft_rows {
        for c in 0..fft_cols {
            let v = otf[[r, c]];
            let v_norm_sq = v.norm_sqr();
            let ri = if r == 0 && c == 0 {
                if v_norm_sq > dc_eps_sq {
                    v.conj() / v_norm_sq
                } else {
                    Complex::new(F::zero(), F::zero())
                }
            } else {
                let denom = v_norm_sq + lambda_ri;
                if denom > denom_eps {
                    v.conj() / denom
                } else {
                    Complex::new(F::zero(), F::zero())
                }
            };
            z_ri_fft[[r, c]] = z_fft[[r, c]] * ri;
            psd_ri[[r, c]] = Complex::new(sigma_sq * ri.norm_sqr(), F::zero());
        }
    }

    let z_ri_full = ifft2d_view(z_ri_fft.view(), &ifft_row, &ifft_col);
    let z_ri = z_ri_full.slice(s![pad_y..pad_y + rows, pad_x..pad_x + cols]);

    let patch_var_ri = compute_patch_noise_variances(
        psd_ri.view(),
        &ifft_row,
        &ifft_col,
        config.patch_size,
        use_hadamard,
        plans.fft_2d_row_plan(),
    );

    let hard_config = Bm3dKernelConfig {
        sigma_random: sigma,
        threshold: config.threshold,
        patch_size: config.patch_size,
        step_size: config.step_size,
        search_window: config.search_window,
        max_matches: config.max_matches,
        search_step,
        use_hadamard_fast_path: config.use_hadamard_fast_path,
    };

    let y_hat_ri = run_bm3d_step_stationary_colored(
        z_ri,
        z_ri,
        Bm3dMode::HardThreshold,
        &patch_var_ri,
        &hard_config,
        plans,
        &mut scratch_pool,
    )?;

    // =========================================================================
    // Stage 2: Regularized Wiener Inversion (RWI) + BM3D Wiener Filtering
    // =========================================================================
    // S_y(f) = |F{ŷ_RI}(f)|² / |X|,  RWI(f) = conj(V(f))·S_y(f) / (|V(f)|²·S_y(f) + α·σ²).
    let y_hat_ri_padded = pad_reflective_tapered(y_hat_ri.view(), pad_y, pad_x);
    let y_hat_ri_fft = fft2d(y_hat_ri_padded.view(), &fft_row, &fft_col);
    let inv_fft_pixels = F::one() / F::usize_as(fft_pixels);
    let alpha_sigma_sq = config.reg_rwi * sigma_sq;

    let mut z_rwi_fft = Array2::<Complex<F>>::zeros((fft_rows, fft_cols));
    let mut psd_rwi = Array2::<Complex<F>>::zeros((fft_rows, fft_cols));

    for r in 0..fft_rows {
        for c in 0..fft_cols {
            let v = otf[[r, c]];
            let v_norm_sq = v.norm_sqr();
            let rwi = if r == 0 && c == 0 {
                if v_norm_sq > dc_eps_sq {
                    v.conj() / v_norm_sq
                } else {
                    Complex::new(F::zero(), F::zero())
                }
            } else {
                let s_y = y_hat_ri_fft[[r, c]].norm_sqr() * inv_fft_pixels;
                let denom = v_norm_sq * s_y + alpha_sigma_sq;
                if denom > denom_eps {
                    (v.conj() * s_y) / denom
                } else {
                    Complex::new(F::zero(), F::zero())
                }
            };
            z_rwi_fft[[r, c]] = z_fft[[r, c]] * rwi;
            psd_rwi[[r, c]] = Complex::new(sigma_sq * rwi.norm_sqr(), F::zero());
        }
    }

    let z_rwi_full = ifft2d_view(z_rwi_fft.view(), &ifft_row, &ifft_col);
    let z_rwi = z_rwi_full.slice(s![pad_y..pad_y + rows, pad_x..pad_x + cols]);

    let patch_var_rwi = compute_patch_noise_variances(
        psd_rwi.view(),
        &ifft_row,
        &ifft_col,
        config.patch_size,
        use_hadamard,
        plans.fft_2d_row_plan(),
    );

    let wiener_config = Bm3dKernelConfig {
        sigma_random: sigma,
        threshold: F::zero(),
        patch_size: config.patch_size,
        step_size: config.step_size,
        search_window: config.search_window,
        max_matches: config.max_matches,
        search_step,
        use_hadamard_fast_path: config.use_hadamard_fast_path,
    };

    let y_hat_rwi = run_bm3d_step_stationary_colored(
        z_rwi,
        y_hat_ri.view(),
        Bm3dMode::Wiener,
        &patch_var_rwi,
        &wiener_config,
        plans,
        &mut scratch_pool,
    )?;

    Ok(y_hat_rwi.mapv(|v| v * scale + dc_restored))
}

// =============================================================================
// Internal Helpers
// =============================================================================

/// Builds a normalized 1D Gaussian kernel truncated at `ceil(4 * sigma)`.
fn gaussian_kernel_1d<F: Bm3dFloat>(sigma: F) -> Vec<F> {
    if !sigma.is_finite() || sigma <= F::zero() {
        return vec![F::one()];
    }

    let radius = (F::GAUSSIAN_TRUNCATE * sigma)
        .ceil()
        .to_usize()
        .unwrap_or(0);
    if radius == 0 {
        return vec![F::one()];
    }

    let size = 2 * radius + 1;
    let mut kernel = Vec::with_capacity(size);
    let neg_inv_two_sigma_sq = F::from_f64_c(-0.5) / (sigma * sigma);
    let mut sum = F::zero();

    for i in 0..size {
        let x = F::usize_as(i) - F::usize_as(radius);
        let val = (neg_inv_two_sigma_sq * x * x).exp();
        kernel.push(val);
        sum += val;
    }

    if sum > F::zero() {
        let inv_sum = F::one() / sum;
        for val in &mut kernel {
            *val *= inv_sum;
        }
    } else {
        kernel.fill(F::zero());
        kernel[radius] = F::one();
    }

    kernel
}

/// Total ordering comparison for generic [`Bm3dFloat`] values.
#[inline]
fn cmp_float<F: Bm3dFloat>(a: &F, b: &F) -> Ordering {
    let af = a.to_f64().unwrap_or(f64::NAN);
    let bf = b.to_f64().unwrap_or(f64::NAN);
    af.total_cmp(&bf)
}

/// Computes the exact median of a non-empty slice in `O(n)` expected time.
fn median_in_place<F: Bm3dFloat>(values: &mut [F]) -> F {
    let n = values.len();
    if n == 0 {
        return F::zero();
    }
    let mid = n / 2;
    let (left, &mut upper, _) = values.select_nth_unstable_by(mid, cmp_float);
    if n % 2 == 1 {
        upper
    } else {
        let lower = left.iter().copied().max_by(cmp_float).unwrap_or(upper);
        (lower + upper) * F::from_f64_c(0.5)
    }
}

/// Half-sample symmetric reflection index into `0..len` (`reflect(-1) = 0`, `reflect(len) = len - 1`).
#[inline]
fn reflect_index(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = 2 * (len as isize);
    let mut m = idx.rem_euclid(period);
    if m >= len as isize {
        m = period - 1 - m;
    }
    m as usize
}

/// Pads an image by `(pad_y, pad_x)` with half-sample symmetric reflection and a smooth
/// raised-cosine blend across the outermost half of each pad strip so periodic FFT
/// wrap-around has zero boundary discontinuity.
fn pad_reflective_tapered<F: Bm3dFloat>(
    image: ArrayView2<F>,
    pad_y: usize,
    pad_x: usize,
) -> Array2<F> {
    if pad_y == 0 && pad_x == 0 {
        return image.to_owned();
    }

    let (rows, cols) = image.dim();
    let out_rows = rows + 2 * pad_y;
    let out_cols = cols + 2 * pad_x;
    let mut padded = Array2::<F>::zeros((out_rows, out_cols));

    // Horizontal reflective + outer-tapered pass for the `rows` source rows, then reflect rows.
    let taper_x = pad_x / 2;
    for r in 0..rows {
        let dst_r = pad_y + r;
        for c in 0..out_cols {
            let src_c = reflect_index(c as isize - pad_x as isize, cols);
            padded[[dst_r, c]] = image[[r, src_c]];
        }
        if taper_x > 0 {
            let left_edge = padded[[dst_r, 0]];
            let right_edge = padded[[dst_r, out_cols - 1]];
            let mid = (left_edge + right_edge) * F::from_f64_c(0.5);
            for k in 0..taper_x {
                // `k = 0` sits at the outer wrap seam (`weight = 1.0 -> mid`);
                // `k = taper_x` reaches the inner reflection zone (`weight = 0.0`).
                let t = F::usize_as(k) / F::usize_as(taper_x);
                let w = (F::one() + (F::PI * t).cos()) * F::from_f64_c(0.5);
                let l_val = padded[[dst_r, k]];
                padded[[dst_r, k]] = l_val + w * (mid - l_val);
                let r_idx = out_cols - 1 - k;
                let r_val = padded[[dst_r, r_idx]];
                padded[[dst_r, r_idx]] = r_val + w * (mid - r_val);
            }
        }
    }

    if pad_y > 0 {
        for r in 0..pad_y {
            let top_src = pad_y + reflect_index(r as isize - pad_y as isize, rows);
            for c in 0..out_cols {
                padded[[r, c]] = padded[[top_src, c]];
            }
            let bot_dst = pad_y + rows + r;
            let bot_src = pad_y + reflect_index((rows + r) as isize, rows);
            for c in 0..out_cols {
                padded[[bot_dst, c]] = padded[[bot_src, c]];
            }
        }

        let taper_y = pad_y / 2;
        if taper_y > 0 {
            for c in 0..out_cols {
                let top_edge = padded[[0, c]];
                let bot_edge = padded[[out_rows - 1, c]];
                let mid = (top_edge + bot_edge) * F::from_f64_c(0.5);
                for k in 0..taper_y {
                    let t = F::usize_as(k) / F::usize_as(taper_y);
                    let w = (F::one() + (F::PI * t).cos()) * F::from_f64_c(0.5);
                    let t_val = padded[[k, c]];
                    padded[[k, c]] = t_val + w * (mid - t_val);
                    let b_idx = out_rows - 1 - k;
                    let b_val = padded[[b_idx, c]];
                    padded[[b_idx, c]] = b_val + w * (mid - b_val);
                }
            }
        }
    }

    padded
}

/// Zero-pads and circularly shifts `psf` so its center `(psf_rows / 2, psf_cols / 2)`
/// lands at `(0, 0)`, then computes its 2D unnormalized DFT (the Optical Transfer Function).
fn psf_to_otf<F: Bm3dFloat>(
    psf: ArrayView2<F>,
    fft_rows: usize,
    fft_cols: usize,
    fft_row_plan: &Arc<dyn Fft<F>>,
    fft_col_plan: &Arc<dyn Fft<F>>,
) -> Array2<Complex<F>> {
    let (psf_rows, psf_cols) = psf.dim();
    let center_r = (psf_rows / 2) as isize;
    let center_c = (psf_cols / 2) as isize;
    let mut embedded = Array2::<F>::zeros((fft_rows, fft_cols));

    for r in 0..psf_rows {
        let dst_r = (r as isize - center_r).rem_euclid(fft_rows as isize) as usize;
        for c in 0..psf_cols {
            let dst_c = (c as isize - center_c).rem_euclid(fft_cols as isize) as usize;
            embedded[[dst_r, dst_c]] += psf[[r, c]];
        }
    }

    fft2d(embedded.view(), fft_row_plan, fft_col_plan)
}

/// Builds the 1D forward transform matrix `A` (`n x n`, row-major) matching the patch
/// 2D transform (`A * patch * A^T`) used by [`crate::pipeline`].
fn build_1d_patch_transform_matrix<F: Bm3dFloat>(
    patch_size: usize,
    use_hadamard: bool,
    fft_1d_patch_plan: &Arc<dyn Fft<F>>,
) -> Vec<Complex<F>> {
    let mut matrix = vec![Complex::new(F::zero(), F::zero()); patch_size * patch_size];

    if use_hadamard && patch_size == 8 {
        // Extract exact 1D Hadamard basis columns via the 2D 8x8 WHT on `[e_u, 0, ...]`
        // divided by the constant row-0 DC sum of `[1, 0, ..., 0]` (= 1).
        let mut unit_patch = Array2::<F>::zeros((8, 8));
        let mut out_patch = Array2::<Complex<F>>::zeros((8, 8));
        for u in 0..8 {
            unit_patch.fill(F::zero());
            unit_patch[[0, u]] = F::one();
            wht2d_8x8_forward_into_view(unit_patch.view(), out_patch.view_mut());
            // For `patch = e_0 * e_u^T`, `(H * patch * H^T)[0, c] = H[0, 0] * H[c, u] = H[c, u]`
            // because `H[0, 0] == 1`.
            for freq in 0..8 {
                matrix[freq * 8 + u] = out_patch[[0, freq]];
            }
        }
    } else {
        let scratch_len = fft_1d_patch_plan.get_inplace_scratch_len();
        let mut scratch = vec![Complex::new(F::zero(), F::zero()); scratch_len];
        let mut col_buf = vec![Complex::new(F::zero(), F::zero()); patch_size];
        for u in 0..patch_size {
            col_buf.fill(Complex::new(F::zero(), F::zero()));
            col_buf[u] = Complex::new(F::one(), F::zero());
            fft_1d_patch_plan.process_with_scratch(&mut col_buf, &mut scratch);
            for freq in 0..patch_size {
                matrix[freq * patch_size + u] = col_buf[freq];
            }
        }
    }

    matrix
}

/// Propagates a full-image colored-noise PSD `Φ(f) = σ² |H(f)|²` onto the `patch_size x patch_size`
/// 2D patch transform basis via the Wiener-Khinchin spatial autocorrelation `R = IFFT2(Φ)`.
///
/// Returns `patch_sigma_sq` of length `patch_size * patch_size` (row-major), where entry
/// `[r * patch_size + c]` equals `Var(T_2D(η_patch)[r, c]) / patch_size²`.
fn compute_patch_noise_variances<F: Bm3dFloat>(
    psd_complex: ArrayView2<Complex<F>>,
    ifft_row_plan: &Arc<dyn Fft<F>>,
    ifft_col_plan: &Arc<dyn Fft<F>>,
    patch_size: usize,
    use_hadamard: bool,
    fft_1d_patch_plan: &Arc<dyn Fft<F>>,
) -> Vec<F> {
    let (fft_rows, fft_cols) = psd_complex.dim();
    let autocorr = ifft2d_view(psd_complex, ifft_row_plan, ifft_col_plan);
    let basis = build_1d_patch_transform_matrix(patch_size, use_hadamard, fft_1d_patch_plan);

    let n_isize = patch_size as isize;
    let lag_count = 2 * patch_size - 1;

    // Step 1: For each row lag `dr in -(N-1)..=(N-1)` and column frequency `c in 0..N`,
    // compute `G[dr_idx, c] = sum_{u2, v2} A[c, u2] * conj(A[c, v2]) * R(dr, u2 - v2)`.
    let mut col_projected = vec![Complex::new(F::zero(), F::zero()); lag_count * patch_size];

    for dr_idx in 0..lag_count {
        let dr = dr_idx as isize - (n_isize - 1);
        let r_mod = dr.rem_euclid(fft_rows as isize) as usize;

        for c in 0..patch_size {
            let a_row = &basis[c * patch_size..(c + 1) * patch_size];
            let mut acc = Complex::new(F::zero(), F::zero());
            for (u2, &a_u2) in a_row.iter().enumerate() {
                for (v2, &a_v2) in a_row.iter().enumerate() {
                    let dc = u2 as isize - v2 as isize;
                    let c_mod = dc.rem_euclid(fft_cols as isize) as usize;
                    let r_val = autocorr[[r_mod, c_mod]];
                    let prod = a_u2 * a_v2.conj();
                    acc += Complex::new(prod.re * r_val, prod.im * r_val);
                }
            }
            col_projected[dr_idx * patch_size + c] = acc;
        }
    }

    // Step 2: Project along rows:
    // `Var[r, c] = Re(sum_{u1, v1} A[r, u1] * conj(A[r, v1]) * G[u1 - v1 + (N - 1), c]) / N²`.
    let inv_patch_area = F::one() / F::usize_as(patch_size * patch_size);
    let mut patch_sigma_sq = vec![F::zero(); patch_size * patch_size];

    for r in 0..patch_size {
        let a_row = &basis[r * patch_size..(r + 1) * patch_size];
        for c in 0..patch_size {
            let mut acc_re = F::zero();
            for (u1, &a_u1) in a_row.iter().enumerate() {
                for (v1, &a_v1) in a_row.iter().enumerate() {
                    let dr_idx = (u1 + patch_size - 1) - v1;
                    let g_val = col_projected[dr_idx * patch_size + c];
                    let prod = a_u1 * a_v1.conj();
                    acc_re += prod.re * g_val.re - prod.im * g_val.im;
                }
            }
            patch_sigma_sq[r * patch_size + c] = (acc_re * inv_patch_area).max(F::zero());
        }
    }

    patch_sigma_sq
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic PRNG for reproducible tests without external state.
    struct SimpleLcg {
        state: u64,
    }

    impl SimpleLcg {
        fn new(seed: u64) -> Self {
            Self { state: seed }
        }

        fn next_u64(&mut self) -> u64 {
            self.state = self
                .state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.state
        }

        fn next_f64(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        }

        /// Box-Muller standard normal sample.
        fn next_gaussian(&mut self) -> f64 {
            let u1 = self.next_f64().max(1e-15);
            let u2 = self.next_f64();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }
    }

    /// Convolve `image` with `psf` using half-sample symmetric boundary reflection.
    fn convolve_reflective<F: Bm3dFloat>(image: ArrayView2<F>, psf: ArrayView2<F>) -> Array2<F> {
        let (rows, cols) = image.dim();
        let (pr, pc) = psf.dim();
        let cr = (pr / 2) as isize;
        let cc = (pc / 2) as isize;
        let mut out = Array2::<F>::zeros((rows, cols));

        for r in 0..rows {
            for c in 0..cols {
                let mut acc = F::zero();
                for kr in 0..pr {
                    let sr = reflect_index(r as isize - (kr as isize - cr), rows);
                    for kc in 0..pc {
                        let sc = reflect_index(c as isize - (kc as isize - cc), cols);
                        acc += image[[sr, sc]] * psf[[kr, kc]];
                    }
                }
                out[[r, c]] = acc;
            }
        }
        out
    }

    fn mse<F: Bm3dFloat>(a: ArrayView2<F>, b: ArrayView2<F>) -> f64 {
        let n = a.len() as f64;
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = x.to_f64().unwrap() - y.to_f64().unwrap();
                d * d
            })
            .sum::<f64>()
            / n
    }

    fn psnr<F: Bm3dFloat>(clean: ArrayView2<F>, est: ArrayView2<F>) -> f64 {
        let err = mse(clean, est);
        10.0 * (1.0 / err.max(1e-15)).log10()
    }

    fn synthetic_test_scene<F: Bm3dFloat>(rows: usize, cols: usize) -> Array2<F> {
        Array2::from_shape_fn((rows, cols), |(r, c)| {
            let mut val = 0.15_f64;
            // Sharp rectangle
            if (rows / 6..rows / 2).contains(&r) && (cols / 6..cols / 2).contains(&c) {
                val = 0.85;
            }
            // Disk
            let dy = r as f64 - (rows as f64 * 0.68);
            let dx = c as f64 - (cols as f64 * 0.65);
            let rad = (rows.min(cols) as f64) * 0.18;
            if dx * dx + dy * dy <= rad * rad {
                val = 0.75;
            }
            // Repeating vertical bars (collaborative patch self-similarity)
            if r >= rows * 3 / 5 && c < cols * 2 / 5 && (c / 3) % 2 == 0 {
                val = 0.65;
            }
            F::from_f64_c(val)
        })
    }

    #[test]
    fn test_default_config_matches_reference_values() {
        let cfg = Bm3dDeblurConfig::<f32>::default();
        assert_eq!(cfg.sigma, 0.0);
        assert_eq!(cfg.reg_ri, 1.0);
        assert!((cfg.reg_rwi - 5e-3).abs() < 1e-7);
        assert_eq!(cfg.patch_size, 8);
        assert_eq!(cfg.step_size, 3);
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn test_config_validation_rejects_invalid_parameters() {
        let mut cfg = Bm3dDeblurConfig::<f32>::new();
        cfg.sigma = -0.01;
        assert!(cfg.validate().is_err());

        cfg = Bm3dDeblurConfig::default();
        cfg.sigma = f32::NAN;
        assert!(cfg.validate().is_err());

        cfg = Bm3dDeblurConfig::default();
        cfg.reg_ri = 0.0;
        assert!(cfg.validate().is_err());

        cfg = Bm3dDeblurConfig::default();
        cfg.reg_rwi = -1.0;
        assert!(cfg.validate().is_err());

        cfg = Bm3dDeblurConfig::default();
        cfg.patch_size = 0;
        assert!(cfg.validate().is_err());

        cfg = Bm3dDeblurConfig::default();
        cfg.step_size = 0;
        assert!(cfg.validate().is_err());

        cfg = Bm3dDeblurConfig::default();
        cfg.step_size = cfg.patch_size + 1;
        assert!(cfg.validate().is_err());

        cfg = Bm3dDeblurConfig::default();
        cfg.search_step = Some(0);
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn test_psf_builders_normalized_and_oriented() {
        let delta = boxcar_psf::<f32>(1, 1);
        assert_eq!(delta.dim(), (1, 1));
        assert!((delta[[0, 0]] - 1.0).abs() < 1e-6);

        let box_rect = boxcar_psf::<f64>(3, 5);
        assert_eq!(box_rect.dim(), (3, 5));
        assert!((box_rect.sum() - 1.0).abs() < 1e-12);
        assert!((box_rect[[1, 2]] - 1.0 / 15.0).abs() < 1e-12);

        let empty_box = boxcar_psf::<f32>(0, 3);
        assert_eq!(empty_box.dim(), (0, 3));

        // Zero sigma on y collapses vertical axis to 1 while x extends to 2*ceil(4*1.0)+1 = 9.
        let horiz = gaussian_psf::<f32>(0.0, 1.0);
        assert_eq!(horiz.dim(), (1, 9));
        assert!((horiz.sum() - 1.0).abs() < 1e-6);
        assert!(horiz[[0, 4]] > horiz[[0, 3]]);

        let g2d = gaussian_psf::<f64>(1.5, 0.75);
        assert_eq!(g2d.dim(), (13, 7));
        assert!((g2d.sum() - 1.0).abs() < 1e-12);
        // Symmetric around center (6, 3)
        assert!((g2d[[2, 1]] - g2d[[10, 5]]).abs() < 1e-14);
    }

    #[test]
    fn test_estimate_white_noise_sigma_accuracy_and_polynomial_invariance() {
        let mut rng = SimpleLcg::new(0xDEC0_DED1);
        let true_sigma = 0.03_f64;

        // Quadratic background + white Gaussian noise: 2D second-difference annihilates
        // c0 + c1*y + c2*x + c3*y*x + c4*y^2 + c5*x^2 identically.
        let img = Array2::from_shape_fn((128, 128), |(r, c)| {
            let y = r as f64 / 128.0;
            let x = c as f64 / 128.0;
            let poly = 0.2 + 0.4 * y - 0.3 * x + 0.5 * x * y + 0.25 * x * x - 0.15 * y * y;
            poly + true_sigma * rng.next_gaussian()
        });

        let est = estimate_white_noise_sigma(img.view());
        assert!(
            (est - true_sigma).abs() < 0.0025,
            "estimated sigma {est} deviated from true sigma {true_sigma}"
        );

        // Pure quadratic surface without noise must estimate ~0.
        let smooth = Array2::from_shape_fn((64, 64), |(r, c)| {
            let y = r as f64 / 64.0;
            let x = c as f64 / 64.0;
            (0.1 + 0.5 * x * x + 0.3 * y * y - 0.2 * x * y) as f32
        });
        assert!(estimate_white_noise_sigma(smooth.view()) < 1e-6);
    }

    #[test]
    fn test_patch_noise_variance_matches_exact_frequency_basis_projection() {
        // Verify Wiener-Khinchin autocorrelation projection against brute-force full-image
        // 2D FFTs of all N^2 zero-padded basis functions for an asymmetric diagonal PSF.
        let fft_rows = 24usize;
        let fft_cols = 30usize;
        let patch_size = 8usize;

        let mut diag_psf = Array2::<f64>::zeros((5, 5));
        diag_psf[[0, 1]] = 0.10;
        diag_psf[[1, 1]] = 0.15;
        diag_psf[[2, 2]] = 0.40;
        diag_psf[[3, 3]] = 0.25;
        diag_psf[[4, 4]] = 0.10;

        let mut planner = FftPlanner::<f64>::new();
        let fft_row = planner.plan_fft_forward(fft_cols);
        let fft_col = planner.plan_fft_forward(fft_rows);
        let ifft_row = planner.plan_fft_inverse(fft_cols);
        let ifft_col = planner.plan_fft_inverse(fft_rows);
        let patch_fft = planner.plan_fft_forward(patch_size);

        let otf = psf_to_otf(diag_psf.view(), fft_rows, fft_cols, &fft_row, &fft_col);
        let sigma_sq = 0.02_f64 * 0.02_f64;
        let lambda = 0.01_f64;
        let psd = Array2::from_shape_fn((fft_rows, fft_cols), |(r, c)| {
            let v = otf[[r, c]];
            let ri = v.conj() / (v.norm_sqr() + lambda);
            Complex::new(sigma_sq * ri.norm_sqr(), 0.0)
        });

        for use_hadamard in [false, true] {
            let fast_vars = compute_patch_noise_variances(
                psd.view(),
                &ifft_row,
                &ifft_col,
                patch_size,
                use_hadamard,
                &patch_fft,
            );

            let basis_1d = build_1d_patch_transform_matrix(patch_size, use_hadamard, &patch_fft);
            let norm = 1.0 / ((fft_rows * fft_cols) as f64 * (patch_size * patch_size) as f64);

            for br in 0..patch_size {
                for bc in 0..patch_size {
                    // Zero-pad conj(psi_{br, bc}(u1, u2)) onto (fft_rows, fft_cols) and take FFT2.
                    let mut padded_re = Array2::<f64>::zeros((fft_rows, fft_cols));
                    let mut padded_im = Array2::<f64>::zeros((fft_rows, fft_cols));
                    for u1 in 0..patch_size {
                        for u2 in 0..patch_size {
                            let psi_conj = (basis_1d[br * patch_size + u1]
                                * basis_1d[bc * patch_size + u2])
                                .conj();
                            padded_re[[u1, u2]] = psi_conj.re;
                            padded_im[[u1, u2]] = psi_conj.im;
                        }
                    }
                    let fft_re = fft2d(padded_re.view(), &fft_row, &fft_col);
                    let fft_im = fft2d(padded_im.view(), &fft_row, &fft_col);
                    let mut exact_var = 0.0_f64;
                    for fr in 0..fft_rows {
                        for fc in 0..fft_cols {
                            let psi_hat = fft_re[[fr, fc]]
                                + Complex::new(-fft_im[[fr, fc]].im, fft_im[[fr, fc]].re);
                            exact_var += psd[[fr, fc]].re * psi_hat.norm_sqr();
                        }
                    }
                    exact_var *= norm;

                    let got = fast_vars[br * patch_size + bc];
                    assert!(
                        (got - exact_var).abs() < 1e-13,
                        "hadamard={use_hadamard} basis=({br},{bc}): got {got}, exact {exact_var}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_deblur_improves_psnr_for_gaussian_and_boxcar_blur() {
        let clean = synthetic_test_scene::<f32>(64, 64);
        let sigma = 0.015_f32;

        let gauss = gaussian_psf::<f32>(1.4, 1.4);
        let blurred_gauss = convolve_reflective(clean.view(), gauss.view());
        let mut rng = SimpleLcg::new(42);
        let obs_gauss = blurred_gauss.mapv(|v| v + sigma * (rng.next_gaussian() as f32));
        let obs_gauss_psnr = psnr(clean.view(), obs_gauss.view());
        let out_gauss = bm3d_deblur(
            obs_gauss.view(),
            gauss.view(),
            &Bm3dDeblurConfig {
                sigma,
                ..Default::default()
            },
        )
        .unwrap();
        let out_gauss_psnr = psnr(clean.view(), out_gauss.view());
        assert!(
            out_gauss_psnr > obs_gauss_psnr + 3.5,
            "Gaussian deblur PSNR gain too small: obs={obs_gauss_psnr:.2} dB, out={out_gauss_psnr:.2} dB"
        );

        let boxcar = boxcar_psf::<f32>(3, 3);
        let blurred_box = convolve_reflective(clean.view(), boxcar.view());
        let mut rng = SimpleLcg::new(42);
        let obs_box = blurred_box.mapv(|v| v + sigma * (rng.next_gaussian() as f32));
        let obs_box_psnr = psnr(clean.view(), obs_box.view());
        // Check both paper default (reg_rwi = 5e-3) and Wiener-optimal (reg_rwi = 1.0).
        let out_box_paper = bm3d_deblur(
            obs_box.view(),
            boxcar.view(),
            &Bm3dDeblurConfig {
                sigma,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            psnr(clean.view(), out_box_paper.view()) > obs_box_psnr + 1.5,
            "Boxcar paper-default deblur should improve PSNR over observation"
        );
        let out_box_wiener = bm3d_deblur(
            obs_box.view(),
            boxcar.view(),
            &Bm3dDeblurConfig {
                sigma,
                reg_rwi: 1.0,
                ..Default::default()
            },
        )
        .unwrap();
        let out_box_wiener_psnr = psnr(clean.view(), out_box_wiener.view());
        assert!(
            out_box_wiener_psnr > obs_box_psnr + 3.0,
            "Boxcar Wiener deblur PSNR gain too small: obs={obs_box_psnr:.2} dB, out={out_box_wiener_psnr:.2} dB"
        );
    }

    #[test]
    fn test_delta_psf_denoises_white_noise() {
        let clean = synthetic_test_scene::<f32>(48, 48);
        let sigma = 0.04_f32;
        let mut rng = SimpleLcg::new(777);
        let noisy = clean.mapv(|v| v + sigma * (rng.next_gaussian() as f32));
        let delta = boxcar_psf::<f32>(1, 1);

        let cfg = Bm3dDeblurConfig::<f32> {
            sigma,
            reg_rwi: 1.0,
            ..Default::default()
        };
        let denoised = bm3d_deblur(noisy.view(), delta.view(), &cfg).unwrap();
        let in_psnr = psnr(clean.view(), noisy.view());
        let out_psnr = psnr(clean.view(), denoised.view());

        assert!(
            out_psnr > in_psnr + 4.0,
            "delta PSF should denoise white noise: in={in_psnr:.2} dB, out={out_psnr:.2} dB"
        );
    }

    #[test]
    fn test_constant_image_preserved_across_scales_and_regularizations() {
        let psf = gaussian_psf::<f64>(1.5, 1.0);
        for level in [-5.0_f64, 0.0, 1e-4, 0.5, 255.0] {
            let img = Array2::from_elem((16, 20), level);
            let cfg = Bm3dDeblurConfig::<f64> {
                sigma: 0.02,
                reg_ri: 2.0,
                reg_rwi: 50.0,
                ..Default::default()
            };
            let out = bm3d_deblur(img.view(), psf.view(), &cfg).unwrap();
            for &v in &out {
                assert!(
                    (v - level).abs() < 1e-11,
                    "constant image {level} drifted to {v}"
                );
            }
        }
    }

    #[test]
    fn test_affine_intensity_equivariance() {
        let clean = synthetic_test_scene::<f64>(40, 48);
        let psf = gaussian_psf::<f64>(1.2, 0.8);
        let blurred = convolve_reflective(clean.view(), psf.view());
        let sigma = 0.02_f64;
        let mut rng = SimpleLcg::new(12345);
        let obs = blurred.mapv(|v| v + sigma * rng.next_gaussian());

        let cfg_unit = Bm3dDeblurConfig::<f64> {
            sigma,
            ..Default::default()
        };
        let out_unit = bm3d_deblur(obs.view(), psf.view(), &cfg_unit).unwrap();

        let gain = 255.0_f64;
        let offset = 100.0_f64;
        let obs_scaled = obs.mapv(|v| v * gain + offset);
        let cfg_scaled = Bm3dDeblurConfig::<f64> {
            sigma: sigma * gain,
            ..Default::default()
        };
        let out_scaled = bm3d_deblur(obs_scaled.view(), psf.view(), &cfg_scaled).unwrap();

        for (&u, &s) in out_unit.iter().zip(out_scaled.iter()) {
            let expected = u * gain + offset;
            assert!(
                (s - expected).abs() < 1e-9,
                "affine equivariance violated: got {s}, expected {expected}"
            );
        }
    }

    #[test]
    fn test_minimum_patch_sized_image_with_larger_psf() {
        // An 8x8 image (equal to patch_size) with a 13x13 Gaussian PSF (larger than the image)
        // must succeed cleanly thanks to padded deconvolution.
        let img = synthetic_test_scene::<f32>(8, 8);
        let psf = gaussian_psf::<f32>(1.5, 1.5);
        assert_eq!(psf.dim(), (13, 13));

        let cfg = Bm3dDeblurConfig::<f32> {
            sigma: 0.01,
            ..Default::default()
        };
        let out = bm3d_deblur(img.view(), psf.view(), &cfg).unwrap();
        assert_eq!(out.dim(), (8, 8));
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_rejects_bad_inputs_cleanly() {
        let img_small = Array2::<f32>::zeros((7, 16));
        let psf = gaussian_psf::<f32>(1.0, 1.0);
        let cfg = Bm3dDeblurConfig::<f32>::default();
        assert!(bm3d_deblur(img_small.view(), psf.view(), &cfg).is_err());

        let img_ok = Array2::<f32>::zeros((16, 16));
        let zero_psf = Array2::<f32>::zeros((3, 3));
        assert!(bm3d_deblur(img_ok.view(), zero_psf.view(), &cfg).is_err());

        let empty_psf = boxcar_psf::<f32>(0, 3);
        assert!(bm3d_deblur(img_ok.view(), empty_psf.view(), &cfg).is_err());

        let mut nan_img = img_ok.clone();
        nan_img[[2, 3]] = f32::NAN;
        assert!(bm3d_deblur(nan_img.view(), psf.view(), &cfg).is_err());

        let mismatched_plans = Bm3dPlans::<f32>::new(4, 16);
        assert!(
            bm3d_deblur_with_plans(img_ok.view(), psf.view(), &cfg, &mismatched_plans).is_err()
        );
    }
}
