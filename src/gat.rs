//! Generalized Anscombe Transform (GAT) and Poisson-Gaussian BM3D denoising.
//!
//! Raw camera sensors, scientific detectors, and linear HDR images exhibit mixed
//! **Poisson-Gaussian** noise: signal-dependent photon shot noise coupled with
//! signal-independent electronic readout noise and an optional black-level pedestal `b`:
//!
//! ```text
//! z = b + α · p + η_read,   p ~ Poisson(y / α),   η_read ~ N(0, σ_read²)
//! E[z - b | y] = y,         Var(z - b | y) = α · y + σ_read²
//! ```
//!
//! Because `bm3d_core` operates on generic `f32`/`f64` arrays (`Bm3dFloat`), this model
//! applies uniformly across **any bit depth or scaling** — unscaled photon counts (`α = 1`),
//! 10/12/14/16-bit raw sensor ADUs (`α` in ADU/e⁻), or `[0, 1]` normalized floats
//! (`α = 1 / full_well_electrons`).
//!
//! This module implements the variance-stabilizing framework of Mäkitalo and Foi (2013),
//! *"Optimal inversion of the generalized Anscombe transformation for Poisson-Gaussian noise"*,
//! IEEE Trans. Image Process. 22(1):
//!
//! 1. **Forward GAT** ([`gat_forward`]): maps `z` to `2 * sqrt(max((z - b)/α + 3/8 + (σ_read/α)², 0))`,
//!    stabilizing noise variance to `σ_VST = 1.0` across the full intensity range.
//! 2. **Two-pass white-noise BM3D** ([`bm3d_gat_denoise`]): runs collaborative hard-thresholding
//!    followed by collaborative empirical Wiener filtering in the stabilized unit-variance domain.
//! 3. **Exact-unbiased closed-form inverse GAT** ([`gat_inverse`]): maps the denoised estimate
//!    back to linear intensity units without the low-count bias of naive algebraic inversion.
//! 4. **Blind single-image parameter estimation** ([`estimate_poisson_gaussian_params`]):
//!    estimates `(α, σ_read)` directly from a single image when sensor calibration metadata
//!    is unavailable (Foi et al., 2008).

use ndarray::{Array2, ArrayView2};

use crate::deblur::estimate_white_noise_sigma;
use crate::float_trait::Bm3dFloat;
use crate::pipeline::{
    Bm3dKernelConfig, Bm3dMode, Bm3dPlans, KernelScratchPool, check_image_size, check_step_size,
    run_bm3d_step_stationary_colored,
};

/// Anscombe additive constant `3 / 8`.
const ANSCOMBE_OFFSET: f64 = 0.375;

/// Minimum stabilized value `2 * sqrt(3 / 8) = sqrt(3 / 2)` where the Mäkitalo-Foi
/// asymptotic unbiased inverse reaches zero.
const MIN_UNBIASED_D: f64 = 1.224_744_871_391_589;

/// Constant `sqrt(3 / 2)` appearing in the odd negative-power terms of the Mäkitalo-Foi
/// closed-form unbiased inverse.
const SQRT_THREE_HALVES: f64 = 1.224_744_871_391_589;

/// Scale factor converting Median Absolute Deviation (MAD) to Gaussian standard deviation.
const MAD_TO_SIGMA: f64 = 1.482_602_218_505_602;

/// Default BM3D patch size for GAT denoising.
const DEFAULT_PATCH_SIZE: usize = 8;

/// Default stride between reference patches.
const DEFAULT_STEP_SIZE: usize = 3;

/// Default block-matching search window edge length.
const DEFAULT_SEARCH_WINDOW: usize = 24;

/// Default maximum matched patches per 3D collaborative group.
const DEFAULT_MAX_MATCHES: usize = 16;

/// Default 3D hard-thresholding multiplier (`λ_3D`).
const DEFAULT_THRESHOLD: f64 = 2.7;

/// Number of target intensity quantile bins for blind Poisson-Gaussian fitting.
/// Using up to 64 quantile bins isolates dark shadow regions (where `sigma_read`
/// dominates shot noise) instead of averaging them with midtones.
const MAX_ESTIMATION_BINS: usize = 64;

/// Minimum residual samples required per intensity bin during blind fitting.
const MIN_SAMPLES_PER_BIN: usize = 48;

/// Threshold below which shot-noise gain is treated as negligible (pure Gaussian regime).
const MIN_EFFECTIVE_GAIN: f64 = 1e-12;

/// Physical noise parameters of the affine Poisson-Gaussian observation model
/// `Var(z - black_level | y) = gain * y + sigma_read²`.
///
/// Works identically for raw photon counts, 8/10/12/14/16-bit sensor ADUs, and `[0, 1]`
/// normalized floating-point images as long as `gain`, `sigma_read`, and `black_level` are
/// expressed in the same intensity units as the input array.
///
/// # Examples
///
/// ```
/// use bm3d_core::PoissonGaussianParams;
///
/// // 14-bit raw camera frame in ADUs: 0.5 ADU/e-, 2.4 ADU read noise, 512 ADU black level
/// let raw_params = PoissonGaussianParams::<f32>::with_black_level(0.5, 2.4, 512.0);
/// assert!(raw_params.validate().is_ok());
///
/// // Same sensor normalized to [0.0, 1.0] with full-well capacity of 32_000 e- and 4.8 e- read noise
/// let norm_params = PoissonGaussianParams::<f32>::from_full_well(32_000.0, 4.8)?;
/// assert!(norm_params.gain > 0.0);
/// # Ok::<(), String>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PoissonGaussianParams<F: Bm3dFloat> {
    /// Shot-noise quantum gain `α >= 0` (intensity units per detected photoelectron).
    /// - `1.0` for unscaled integer/float photon counts (`Var(z) = y + σ_read²`).
    /// - `0.0` degenerates to pure homoscedastic Gaussian noise with std `sigma_read`.
    pub gain: F,
    /// Signal-independent Gaussian readout noise standard deviation `σ_read >= 0`,
    /// in the same intensity units as the image.
    pub sigma_read: F,
    /// Sensor black-level pedestal subtracted before shot-noise variance modeling.
    /// Default: `0.0`.
    pub black_level: F,
}

impl<F: Bm3dFloat> Default for PoissonGaussianParams<F> {
    fn default() -> Self {
        Self {
            gain: F::one(),
            sigma_read: F::zero(),
            black_level: F::zero(),
        }
    }
}

impl<F: Bm3dFloat> PoissonGaussianParams<F> {
    /// Creates Poisson-Gaussian parameters with `black_level = 0.0`.
    #[must_use]
    pub fn new(gain: F, sigma_read: F) -> Self {
        Self {
            gain,
            sigma_read,
            black_level: F::zero(),
        }
    }

    /// Creates Poisson-Gaussian parameters with an explicit sensor black-level pedestal.
    #[must_use]
    pub fn with_black_level(gain: F, sigma_read: F, black_level: F) -> Self {
        Self {
            gain,
            sigma_read,
            black_level,
        }
    }

    /// Creates pure-Poisson shot-noise parameters (`sigma_read = 0`, `black_level = 0`).
    ///
    /// Passing `gain = 1.0` yields the classical Anscombe transform `2 * sqrt(z + 3/8)`.
    #[must_use]
    pub fn pure_poisson(gain: F) -> Self {
        Self::new(gain, F::zero())
    }

    /// Derives `[0, 1]`-normalized sensor parameters from physical full-well capacity
    /// and readout noise expressed in photoelectrons (`e⁻`).
    ///
    /// On a linear image normalized so `1.0` corresponds to `full_well_electrons`:
    /// `gain = 1 / full_well_electrons` and `sigma_read = read_noise_electrons / full_well_electrons`.
    ///
    /// # Errors
    ///
    /// Returns an error if `full_well_electrons <= 0`, `read_noise_electrons < 0`, or
    /// either value is non-finite.
    pub fn from_full_well(full_well_electrons: F, read_noise_electrons: F) -> Result<Self, String> {
        if !full_well_electrons.is_finite() || full_well_electrons <= F::zero() {
            return Err("full_well_electrons must be finite and > 0".to_string());
        }
        if !read_noise_electrons.is_finite() || read_noise_electrons < F::zero() {
            return Err("read_noise_electrons must be finite and >= 0".to_string());
        }
        let gain = F::one() / full_well_electrons;
        let sigma_read = read_noise_electrons * gain;
        Ok(Self::new(gain, sigma_read))
    }

    /// Validates that `gain >= 0`, `sigma_read >= 0`, and all fields are finite.
    ///
    /// # Errors
    ///
    /// Returns an error message if any parameter is `NaN`, infinite, or negative.
    pub fn validate(&self) -> Result<(), String> {
        if !self.gain.is_finite() || self.gain < F::zero() {
            return Err("gain must be finite and >= 0".to_string());
        }
        if !self.sigma_read.is_finite() || self.sigma_read < F::zero() {
            return Err("sigma_read must be finite and >= 0".to_string());
        }
        if !self.black_level.is_finite() {
            return Err("black_level must be finite".to_string());
        }
        Ok(())
    }
}

/// Inversion formula used by [`gat_inverse`] and [`bm3d_gat_denoise`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GatInverseMode {
    /// Closed-form approximation of the exact unbiased inverse (Mäkitalo & Foi, 2013).
    ///
    /// Eliminates the systematic downward bias caused by Jensen's inequality (`E[sqrt(X)] < sqrt(E[X])`)
    /// when inverting denoised expectations, especially in low-photon dark regions.
    #[default]
    ClosedFormUnbiased,
    /// Direct algebraic inverse `(D / 2)² - 3/8 - (σ_read / α)²` (clamped at `0` above `black_level`).
    ///
    /// Useful when testing exact deterministic roundtrips on noiseless data, though biased
    /// by `-α / 4` on denoised noisy observations.
    Algebraic,
}

/// Configuration for [`bm3d_gat_denoise`] and [`bm3d_gat_denoise_with_plans`].
///
/// # Examples
///
/// ```
/// use bm3d_core::{Bm3dGatConfig, PoissonGaussianParams};
///
/// let config = Bm3dGatConfig::<f32> {
///     noise: Some(PoissonGaussianParams::new(0.002, 0.005)),
///     ..Default::default()
/// };
/// assert!(config.validate().is_ok());
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Bm3dGatConfig<F: Bm3dFloat> {
    /// Physical Poisson-Gaussian noise parameters. When `None`, `(gain, sigma_read)` are
    /// estimated automatically from the input image via [`estimate_poisson_gaussian_params`]
    /// using `black_level`.
    /// Default: `None`.
    pub noise: Option<PoissonGaussianParams<F>>,
    /// Sensor black-level pedestal used when `noise` is `None`.
    /// Default: `0.0`.
    pub black_level: F,
    /// Inverse GAT mode applied after collaborative Wiener filtering.
    /// Default: [`GatInverseMode::ClosedFormUnbiased`].
    pub inverse_mode: GatInverseMode,
    /// Multiplier applied to the stabilized unit noise level (`1.0` = theoretical GAT variance).
    /// Values slightly above `1.0` smooth more aggressively; values below `1.0` preserve finer grain.
    /// Default: `1.0`.
    pub sigma_scale: F,
    /// Patch edge length in pixels for both BM3D passes.
    /// Default: `8`.
    pub patch_size: usize,
    /// Stride between reference patches (`1..=patch_size`).
    /// Default: `3`.
    pub step_size: usize,
    /// Block-matching search window edge length in pixels.
    /// Default: `24`.
    pub search_window: usize,
    /// Maximum number of matched patches per 3D group.
    /// Default: `16`.
    pub max_matches: usize,
    /// Candidate-search stride inside the search window (`None` tests every position).
    /// Default: `None`.
    pub search_step: Option<usize>,
    /// First-pass 3D hard-thresholding multiplier (`λ_3D`).
    /// Default: `2.7`.
    pub threshold: F,
    /// Optional per-call override for the `8x8` Walsh-Hadamard fast path.
    /// Default: `None`.
    pub use_hadamard_fast_path: Option<bool>,
}

impl<F: Bm3dFloat> Default for Bm3dGatConfig<F> {
    fn default() -> Self {
        Self {
            noise: None,
            black_level: F::zero(),
            inverse_mode: GatInverseMode::ClosedFormUnbiased,
            sigma_scale: F::one(),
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

impl<F: Bm3dFloat> Bm3dGatConfig<F> {
    /// Creates a new configuration with default settings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Validates all configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if any parameter is non-finite or outside its valid domain.
    pub fn validate(&self) -> Result<(), String> {
        if let Some(params) = &self.noise {
            params.validate()?;
        }
        if !self.black_level.is_finite() {
            return Err("black_level must be finite".to_string());
        }
        if !self.sigma_scale.is_finite() || self.sigma_scale <= F::zero() {
            return Err("sigma_scale must be finite and > 0".to_string());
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

/// Applies the forward Generalized Anscombe Transform to a single sample `z`
/// (requiring `params.gain > 0`).
///
/// Maps `z` to `2 * sqrt(max((z - black_level) / gain + 3/8 + (sigma_read / gain)², 0))`,
/// stabilizing Poisson-Gaussian variance to `1.0`.
#[inline]
#[must_use]
pub fn gat_forward_sample<F: Bm3dFloat>(z: F, params: &PoissonGaussianParams<F>) -> F {
    let inv_gain = F::one() / params.gain;
    let sigma_norm = params.sigma_read * inv_gain;
    let offset = F::from_f64_c(ANSCOMBE_OFFSET) + sigma_norm * sigma_norm;
    let arg = (z - params.black_level) * inv_gain + offset;
    if arg > F::zero() {
        F::from_f64_c(2.0) * arg.sqrt()
    } else {
        F::zero()
    }
}

/// Applies the inverse Generalized Anscombe Transform to a single stabilized sample `d`
/// (requiring `params.gain > 0`).
#[inline]
#[must_use]
pub fn gat_inverse_sample<F: Bm3dFloat>(
    d: F,
    params: &PoissonGaussianParams<F>,
    mode: GatInverseMode,
) -> F {
    let inv_gain = F::one() / params.gain;
    let sigma_norm = params.sigma_read * inv_gain;
    let sigma_norm_sq = sigma_norm * sigma_norm;

    let lambda_hat = match mode {
        GatInverseMode::ClosedFormUnbiased => {
            let min_d = F::from_f64_c(MIN_UNBIASED_D);
            if d <= min_d {
                F::zero()
            } else {
                // Mäkitalo & Foi (2013), Eq. (12):
                // (1/4)*d² + (1/4)*sqrt(3/2)*d⁻¹ - (11/8)*d⁻² + (5/8)*sqrt(3/2)*d⁻³ - 1/8 - (σ_read/α)²
                let inv_d = F::one() / d;
                let inv_d2 = inv_d * inv_d;
                let inv_d3 = inv_d2 * inv_d;
                let c_quarter = F::from_f64_c(0.25);
                let c_d1 = F::from_f64_c(0.25 * SQRT_THREE_HALVES);
                let c_d2 = F::from_f64_c(11.0 / 8.0);
                let c_d3 = F::from_f64_c(0.625 * SQRT_THREE_HALVES);
                let c_eighth = F::from_f64_c(0.125);

                let asymp = c_quarter * d * d + c_d1 * inv_d - c_d2 * inv_d2 + c_d3 * inv_d3
                    - c_eighth
                    - sigma_norm_sq;
                asymp.max(F::zero())
            }
        }
        GatInverseMode::Algebraic => {
            let d_pos = d.max(F::zero());
            let raw = F::from_f64_c(0.25) * d_pos * d_pos
                - F::from_f64_c(ANSCOMBE_OFFSET)
                - sigma_norm_sq;
            raw.max(F::zero())
        }
    };

    params.black_level + params.gain * lambda_hat
}

/// Applies the forward Generalized Anscombe Transform across a 2D image.
///
/// The returned array has stabilized unit noise variance (`σ ≈ 1.0`) suitable for any
/// homoscedastic Gaussian denoiser.
///
/// # Errors
///
/// Returns an error if `params` fails validation, `params.gain <= 0`, or `image` contains
/// non-finite values.
///
/// # Examples
///
/// ```
/// use bm3d_core::{GatInverseMode, PoissonGaussianParams, gat_forward, gat_inverse};
/// use ndarray::Array2;
///
/// let counts = Array2::<f64>::from_elem((8, 8), 100.0);
/// let params = PoissonGaussianParams::pure_poisson(1.0);
/// let vst = gat_forward(counts.view(), &params)?;
/// let roundtrip = gat_inverse(vst.view(), &params, GatInverseMode::Algebraic)?;
/// assert!((roundtrip[[0, 0]] - 100.0).abs() < 1e-11);
/// # Ok::<(), String>(())
/// ```
pub fn gat_forward<F: Bm3dFloat>(
    image: ArrayView2<F>,
    params: &PoissonGaussianParams<F>,
) -> Result<Array2<F>, String> {
    params.validate()?;
    if params.gain <= F::zero() {
        return Err("gat_forward requires params.gain > 0".to_string());
    }
    if image.iter().any(|v| !v.is_finite()) {
        return Err("input image contains non-finite values".to_string());
    }
    Ok(image.mapv(|z| gat_forward_sample(z, params)))
}

/// Applies the inverse Generalized Anscombe Transform across a 2D stabilized image.
///
/// # Errors
///
/// Returns an error if `params` fails validation, `params.gain <= 0`, or `stabilized`
/// contains non-finite values.
pub fn gat_inverse<F: Bm3dFloat>(
    stabilized: ArrayView2<F>,
    params: &PoissonGaussianParams<F>,
    mode: GatInverseMode,
) -> Result<Array2<F>, String> {
    params.validate()?;
    if params.gain <= F::zero() {
        return Err("gat_inverse requires params.gain > 0".to_string());
    }
    if stabilized.iter().any(|v| !v.is_finite()) {
        return Err("stabilized input contains non-finite values".to_string());
    }
    Ok(stabilized.mapv(|d| gat_inverse_sample(d, params, mode)))
}

/// Estimates Poisson-Gaussian noise parameters `(gain, sigma_read)` from a single 2D image
/// given a sensor `black_level` pedestal (Foi et al., 2008).
///
/// At each interior pixel, pairs the `3x3` box-averaged signal intensity `μ` with the
/// orthogonal unit-norm `3x3` mixed second-difference residual `r` (`<W, K> = 0`), partitions
/// pixels into intensity quantile bins, estimates robust local noise variance `(1.4826 * MAD(r))²`
/// per bin to reject step edges without order-statistic bias, and fits the non-negative affine
/// model `Var(r) = gain * μ + sigma_read²` via Theil-Sen slope initialization and Fisher-weighted
/// (`1 / Var²`) non-negative least squares.
///
/// # Examples
///
/// ```
/// use bm3d_core::estimate_poisson_gaussian_params;
/// use ndarray::Array2;
///
/// let flat = Array2::<f32>::from_elem((32, 32), 100.0);
/// let params = estimate_poisson_gaussian_params(flat.view(), 0.0);
/// assert_eq!(params.gain, 0.0);
/// assert_eq!(params.sigma_read, 0.0);
/// ```
#[must_use]
pub fn estimate_poisson_gaussian_params<F: Bm3dFloat>(
    image: ArrayView2<F>,
    black_level: F,
) -> PoissonGaussianParams<F> {
    let pedestal = if black_level.is_finite() {
        black_level
    } else {
        F::zero()
    };

    let (rows, cols) = image.dim();
    if rows < 3 || cols < 3 {
        let sigma = estimate_white_noise_sigma(image);
        return PoissonGaussianParams::with_black_level(F::zero(), sigma, pedestal);
    }

    let interior_count = (rows - 2).saturating_mul(cols - 2);
    if interior_count < 2 * MIN_SAMPLES_PER_BIN {
        let sigma = estimate_white_noise_sigma(image);
        return PoissonGaussianParams::with_black_level(F::zero(), sigma, pedestal);
    }

    let ped_f64 = pedestal.to_f64().unwrap_or(0.0);
    let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(interior_count);

    for r in 1..(rows - 1) {
        for c in 1..(cols - 1) {
            let p00 = image[[r - 1, c - 1]].to_f64().unwrap_or(f64::NAN);
            let p01 = image[[r - 1, c]].to_f64().unwrap_or(f64::NAN);
            let p02 = image[[r - 1, c + 1]].to_f64().unwrap_or(f64::NAN);
            let p10 = image[[r, c - 1]].to_f64().unwrap_or(f64::NAN);
            let p11 = image[[r, c]].to_f64().unwrap_or(f64::NAN);
            let p12 = image[[r, c + 1]].to_f64().unwrap_or(f64::NAN);
            let p20 = image[[r + 1, c - 1]].to_f64().unwrap_or(f64::NAN);
            let p21 = image[[r + 1, c]].to_f64().unwrap_or(f64::NAN);
            let p22 = image[[r + 1, c + 1]].to_f64().unwrap_or(f64::NAN);

            // 3x3 uniform mean is algebraically orthogonal to the Immerkaer 2D Laplacian-of-Laplacian.
            // Keep signed mean here and clamp only the bin median to avoid positive clamping bias at y ≈ 0.
            let local_mean =
                (p00 + p01 + p02 + p10 + p11 + p12 + p20 + p21 + p22) * (1.0 / 9.0) - ped_f64;
            let residual = ((p00 - 2.0 * p01 + p02)
                + (-2.0 * p10 + 4.0 * p11 - 2.0 * p12)
                + (p20 - 2.0 * p21 + p22))
                * (1.0 / 6.0);

            if local_mean.is_finite() && residual.is_finite() {
                pairs.push((local_mean, residual));
            }
        }
    }

    if pairs.len() < 2 * MIN_SAMPLES_PER_BIN {
        let sigma = estimate_white_noise_sigma(image);
        return PoissonGaussianParams::with_black_level(F::zero(), sigma, pedestal);
    }

    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let num_bins = (pairs.len() / MIN_SAMPLES_PER_BIN).clamp(2, MAX_ESTIMATION_BINS);
    let bin_size = pairs.len() / num_bins;

    let mut bin_means = Vec::with_capacity(num_bins);
    let mut bin_vars = Vec::with_capacity(num_bins);
    let mut res_scratch = Vec::with_capacity(bin_size + num_bins);

    for b_idx in 0..num_bins {
        let start = b_idx * bin_size;
        let end = if b_idx + 1 == num_bins {
            pairs.len()
        } else {
            (b_idx + 1) * bin_size
        };
        let slice = &pairs[start..end];
        if slice.is_empty() {
            continue;
        }

        // `slice` is already sorted by local_mean, so its median is at the midpoint.
        let raw_mu_med = if slice.len() % 2 == 1 {
            slice[slice.len() / 2].0
        } else {
            0.5 * (slice[slice.len() / 2 - 1].0 + slice[slice.len() / 2].0)
        };
        let mu_med = raw_mu_med.max(0.0);

        res_scratch.clear();
        res_scratch.extend(slice.iter().map(|&(_, r)| r));
        let r_med = median_f64(&mut res_scratch);
        for v in &mut res_scratch {
            *v = (*v - r_med).abs();
        }
        let sigma_bin = MAD_TO_SIGMA * median_f64(&mut res_scratch);
        bin_means.push(mu_med);
        bin_vars.push(sigma_bin * sigma_bin);
    }

    let mu_span = bin_means
        .last()
        .copied()
        .unwrap_or(0.0)
        .saturating_sub_f64(bin_means.first().copied().unwrap_or(0.0));

    if bin_means.len() < 2 || mu_span <= 1e-12 {
        let sigma = estimate_white_noise_sigma(image);
        return PoissonGaussianParams::with_black_level(F::zero(), sigma, pedestal);
    }

    let (gain_f64, var_read_f64) = fit_nonnegative_affine_variance(&bin_means, &bin_vars, mu_span);
    let final_gain = if gain_f64 >= MIN_EFFECTIVE_GAIN {
        F::from_f64_c(gain_f64)
    } else {
        F::zero()
    };
    let final_sigma_read = F::from_f64_c(var_read_f64.max(0.0).sqrt());

    PoissonGaussianParams::with_black_level(final_gain, final_sigma_read, pedestal)
}

/// Denoises a 2D image corrupted by Poisson-Gaussian (shot + read) noise using
/// Generalized Anscombe variance stabilization and two-pass collaborative BM3D.
///
/// Works seamlessly across any numeric scale or bit depth (`f32` or `f64`), including
/// raw photon counts, 8/10/12/14/16-bit raw camera ADU buffers converted to floats, and
/// `[0, 1]` normalized linear images.
///
/// # Errors
///
/// Returns an error if:
/// - `config` fails [`Bm3dGatConfig::validate`],
/// - `noisy` is smaller than `config.patch_size` in either dimension,
/// - `noisy` contains non-finite values.
///
/// # Examples
///
/// ```
/// use bm3d_core::{Bm3dGatConfig, PoissonGaussianParams, bm3d_gat_denoise};
/// use ndarray::Array2;
///
/// // 16-bit raw linear frame with pedestal 256.0
/// let raw = Array2::<f32>::from_elem((32, 32), 4096.0);
/// let config = Bm3dGatConfig {
///     noise: Some(PoissonGaussianParams::with_black_level(0.8, 3.5, 256.0)),
///     ..Default::default()
/// };
/// let denoised = bm3d_gat_denoise(raw.view(), &config)?;
/// assert_eq!(denoised.dim(), (32, 32));
/// # Ok::<(), String>(())
/// ```
pub fn bm3d_gat_denoise<F: Bm3dFloat>(
    noisy: ArrayView2<F>,
    config: &Bm3dGatConfig<F>,
) -> Result<Array2<F>, String> {
    config.validate()?;
    let plans = Bm3dPlans::new(config.patch_size, config.max_matches);
    bm3d_gat_denoise_with_plans(noisy, config, &plans)
}

/// Denoises a 2D Poisson-Gaussian image using pre-computed [`Bm3dPlans`].
///
/// # Errors
///
/// Returns an error under the same conditions as [`bm3d_gat_denoise`], or if `plans`
/// was constructed for a different `patch_size` or smaller `max_matches` than `config`.
pub fn bm3d_gat_denoise_with_plans<F: Bm3dFloat>(
    noisy: ArrayView2<F>,
    config: &Bm3dGatConfig<F>,
    plans: &Bm3dPlans<F>,
) -> Result<Array2<F>, String> {
    config.validate()?;

    let (rows, cols) = noisy.dim();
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
    if noisy.iter().any(|v| !v.is_finite()) {
        return Err("noisy input image contains non-finite values".to_string());
    }

    let params = match config.noise {
        Some(p) => p,
        None => estimate_poisson_gaussian_params(noisy, config.black_level),
    };
    params.validate()?;

    let patch_area = config
        .patch_size
        .checked_mul(config.patch_size)
        .ok_or_else(|| "patch_size overflow".to_string())?;
    let search_step = config.resolved_search_step();
    let mut scratch_pool = KernelScratchPool::<F>::new();

    if params.gain > F::from_f64_c(MIN_EFFECTIVE_GAIN) {
        // Variance-stabilized GAT path: noise standard deviation in VST space is 1.0.
        let z_vst = gat_forward(noisy, &params)?;
        let sigma_vst = config.sigma_scale;
        let white_var = vec![sigma_vst * sigma_vst; patch_area];

        let hard_cfg = Bm3dKernelConfig {
            sigma_random: sigma_vst,
            threshold: config.threshold,
            patch_size: config.patch_size,
            step_size: config.step_size,
            search_window: config.search_window,
            max_matches: config.max_matches,
            search_step,
            use_hadamard_fast_path: config.use_hadamard_fast_path,
        };
        let pilot_vst = run_bm3d_step_stationary_colored(
            z_vst.view(),
            z_vst.view(),
            Bm3dMode::HardThreshold,
            &white_var,
            &hard_cfg,
            plans,
            &mut scratch_pool,
        )?;

        let wiener_cfg = Bm3dKernelConfig {
            sigma_random: sigma_vst,
            threshold: F::zero(),
            patch_size: config.patch_size,
            step_size: config.step_size,
            search_window: config.search_window,
            max_matches: config.max_matches,
            search_step,
            use_hadamard_fast_path: config.use_hadamard_fast_path,
        };
        let denoised_vst = run_bm3d_step_stationary_colored(
            z_vst.view(),
            pilot_vst.view(),
            Bm3dMode::Wiener,
            &white_var,
            &wiener_cfg,
            plans,
            &mut scratch_pool,
        )?;

        gat_inverse(denoised_vst.view(), &params, config.inverse_mode)
    } else {
        // Pure homoscedastic Gaussian fallback (`gain == 0`).
        let sigma = params.sigma_read * config.sigma_scale;
        if sigma <= F::zero() {
            return Ok(noisy.to_owned());
        }

        // Normalize to unit-RMS working scale so Wiener epsilons remain scale-invariant
        // across 8-bit, 16-bit, and tiny float ranges.
        let inv_n = F::one() / F::usize_as(rows * cols);
        let mean: F = noisy.iter().copied().sum::<F>() * inv_n;
        let var_z: F = noisy
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<F>()
            * inv_n;
        let scale = (var_z + sigma * sigma).sqrt();
        if scale <= F::from_f64_c(1e-15) {
            return Ok(noisy.to_owned());
        }

        let inv_scale = F::one() / scale;
        let z_norm = noisy.mapv(|v| (v - mean) * inv_scale);
        let sigma_norm = sigma * inv_scale;
        let white_var = vec![sigma_norm * sigma_norm; patch_area];

        let hard_cfg = Bm3dKernelConfig {
            sigma_random: sigma_norm,
            threshold: config.threshold,
            patch_size: config.patch_size,
            step_size: config.step_size,
            search_window: config.search_window,
            max_matches: config.max_matches,
            search_step,
            use_hadamard_fast_path: config.use_hadamard_fast_path,
        };
        let pilot = run_bm3d_step_stationary_colored(
            z_norm.view(),
            z_norm.view(),
            Bm3dMode::HardThreshold,
            &white_var,
            &hard_cfg,
            plans,
            &mut scratch_pool,
        )?;

        let wiener_cfg = Bm3dKernelConfig {
            sigma_random: sigma_norm,
            threshold: F::zero(),
            patch_size: config.patch_size,
            step_size: config.step_size,
            search_window: config.search_window,
            max_matches: config.max_matches,
            search_step,
            use_hadamard_fast_path: config.use_hadamard_fast_path,
        };
        let denoised_norm = run_bm3d_step_stationary_colored(
            z_norm.view(),
            pilot.view(),
            Bm3dMode::Wiener,
            &white_var,
            &wiener_cfg,
            plans,
            &mut scratch_pool,
        )?;

        Ok(denoised_norm.mapv(|v| v * scale + mean))
    }
}

// =============================================================================
// Internal Helpers
// =============================================================================

trait SaturatingSubF64 {
    fn saturating_sub_f64(self, rhs: f64) -> f64;
}

impl SaturatingSubF64 for f64 {
    #[inline]
    fn saturating_sub_f64(self, rhs: f64) -> f64 {
        (self - rhs).max(0.0)
    }
}

fn median_f64(values: &mut [f64]) -> f64 {
    let n = values.len();
    if n == 0 {
        return 0.0;
    }
    let mid = n / 2;
    let (left, &mut upper, _) = values.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    if n % 2 == 1 {
        upper
    } else {
        let lower = left
            .iter()
            .copied()
            .max_by(|a, b| a.total_cmp(b))
            .unwrap_or(upper);
        0.5 * (lower + upper)
    }
}

/// Fits `v ≈ gain * mu + var_read` subject to `gain >= 0` and `var_read >= 0` using
/// Theil-Sen median pairwise slope initialization followed by Fisher-weighted (`1 / v²`)
/// non-negative weighted least squares (Foi et al., 2008).
fn fit_nonnegative_affine_variance(means: &[f64], vars: &[f64], mu_span: f64) -> (f64, f64) {
    let n = means.len();
    let min_dx = 0.10 * mu_span;
    let mut slopes = Vec::with_capacity(n * (n - 1) / 2);

    for i in 0..n {
        for j in (i + 1)..n {
            let dx = means[j] - means[i];
            if dx >= min_dx {
                slopes.push((vars[j] - vars[i]) / dx);
            }
        }
    }

    let mut gain = if slopes.is_empty() {
        0.0
    } else {
        median_f64(&mut slopes).max(0.0)
    };

    let mut intercepts: Vec<f64> = means
        .iter()
        .zip(vars.iter())
        .map(|(&m, &v)| v - gain * m)
        .collect();
    let mut var_read = median_f64(&mut intercepts).max(0.0);

    // Three iterations of Fisher-optimal IRLS (`weight_q = 1 / (gain * mu_q + var_read)²`)
    // projected onto the non-negative quadrant `{gain >= 0, var_read >= 0}`.
    let floor_var = {
        let mut v_copy = vars.to_vec();
        (median_f64(&mut v_copy) * 1e-3).max(1e-18)
    };

    for _ in 0..3 {
        let mut sw = 0.0;
        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut sxx = 0.0;
        let mut sxy = 0.0;

        for (&m, &v) in means.iter().zip(vars.iter()) {
            let pred = (gain * m + var_read).max(floor_var);
            // Downweight high-residual outlier bins (e.g. an intensity band dominated by texture)
            // using Huber-like capping on top of Fisher `1 / pred²` weights.
            let rel_err = ((v - pred) / pred).abs();
            let huber = if rel_err > 1.5 { 1.5 / rel_err } else { 1.0 };
            let w = huber / (pred * pred);

            sw += w;
            sx += w * m;
            sy += w * v;
            sxx += w * m * m;
            sxy += w * m * v;
        }

        let det = sw * sxx - sx * sx;
        if det <= 1e-24 || sw <= 0.0 {
            break;
        }

        let mut next_gain = (sw * sxy - sx * sy) / det;
        let mut next_var_read = (sxx * sy - sx * sxy) / det;

        if next_gain < 0.0 {
            next_gain = 0.0;
            next_var_read = (sy / sw).max(0.0);
        } else if next_var_read < 0.0 {
            next_var_read = 0.0;
            next_gain = if sxx > 0.0 { (sxy / sxx).max(0.0) } else { 0.0 };
        }

        gain = next_gain;
        var_read = next_var_read;
    }

    (gain, var_read)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestRng(u64);

    impl TestRng {
        fn next_f64(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        }

        fn next_gaussian(&mut self) -> f64 {
            let u1 = self.next_f64().max(1e-15);
            let u2 = self.next_f64();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }

        /// Knuth exact Poisson sampler for small `lambda` + transformed normal-accurate
        /// Ahrens-Dieter / PTRS approximation for large `lambda >= 30`.
        fn next_poisson(&mut self, lambda: f64) -> f64 {
            if lambda <= 0.0 {
                return 0.0;
            }
            if lambda < 30.0 {
                let l = (-lambda).exp();
                let mut k = 0u64;
                let mut p = 1.0;
                loop {
                    k += 1;
                    p *= self.next_f64().max(1e-15);
                    if p <= l {
                        return (k - 1) as f64;
                    }
                }
            } else {
                // Normal + skewness (Cornish-Fisher) approximation accurate for lambda >= 30
                let z = self.next_gaussian();
                let sample = lambda + lambda.sqrt() * z + (z * z - 1.0) / 6.0;
                sample.round().max(0.0)
            }
        }

        fn sample_poisson_gaussian(
            &mut self,
            clean_y: f64,
            gain: f64,
            sigma_read: f64,
            black_level: f64,
        ) -> f64 {
            let shot = if gain > 0.0 {
                gain * self.next_poisson((clean_y / gain).max(0.0))
            } else {
                clean_y
            };
            black_level + shot + sigma_read * self.next_gaussian()
        }
    }

    fn mse<F: Bm3dFloat>(a: ArrayView2<F>, b: ArrayView2<F>) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = x.to_f64().unwrap() - y.to_f64().unwrap();
                d * d
            })
            .sum::<f64>()
            / (a.len() as f64)
    }

    #[test]
    fn test_forward_gat_stabilizes_variance_to_unity_across_intensities() {
        let mut rng = TestRng(0x51AB_112E);
        let gain = 0.5_f64;
        let sigma_read = 2.0_f64;
        let black_level = 100.0_f64;
        let params = PoissonGaussianParams::with_black_level(gain, sigma_read, black_level);

        // Across 3 orders of magnitude of signal intensity (where raw variance grows from
        // 5.5 to 1004.0), forward GAT must stabilize variance close to 1.0.
        for &signal in &[3.0_f64, 15.0, 80.0, 500.0, 2000.0] {
            let n = 8_000usize;
            let mut vst_vals = Vec::with_capacity(n);
            for _ in 0..n {
                let z = rng.sample_poisson_gaussian(signal, gain, sigma_read, black_level);
                vst_vals.push(gat_forward_sample(z, &params));
            }
            let mean = vst_vals.iter().sum::<f64>() / (n as f64);
            let var = vst_vals
                .iter()
                .map(|&v| (v - mean) * (v - mean))
                .sum::<f64>()
                / ((n - 1) as f64);
            assert!(
                (var - 1.0).abs() < 0.08,
                "signal={signal}: expected stabilized variance ~1.0, got {var:.4}"
            );
        }
    }

    #[test]
    fn test_unbiased_inverse_eliminates_low_count_jensen_bias() {
        let mut rng = TestRng(0xBEEF_1234);
        let params = PoissonGaussianParams::<f64>::pure_poisson(1.0);

        // At low photon counts (lambda = 2.0), algebraic inversion of E[f(z)] suffers from
        // ~ -0.25 photon systematic downward bias, while Mäkitalo-Foi closed-form unbiased
        // inversion recovers lambda accurately.
        let true_lambda = 2.0_f64;
        let n = 20_000usize;
        let mean_d: f64 = (0..n)
            .map(|_| {
                let z = rng.next_poisson(true_lambda);
                gat_forward_sample(z, &params)
            })
            .sum::<f64>()
            / (n as f64);

        let unbiased = gat_inverse_sample(mean_d, &params, GatInverseMode::ClosedFormUnbiased);
        let algebraic = gat_inverse_sample(mean_d, &params, GatInverseMode::Algebraic);

        assert!(
            (unbiased - true_lambda).abs() < 0.03,
            "unbiased inverse {unbiased:.4} should closely match true_lambda {true_lambda}"
        );
        assert!(
            (unbiased - true_lambda).abs() < (algebraic - true_lambda).abs() * 0.25,
            "unbiased error {:.4} should be much smaller than algebraic bias {:.4}",
            (unbiased - true_lambda).abs(),
            (algebraic - true_lambda).abs()
        );

        // Zero-photon boundary: D = 2 * sqrt(3/8) maps cleanly to 0.0 without NaN or positive spike.
        let zero_d = gat_forward_sample(0.0, &params);
        assert!(
            gat_inverse_sample(zero_d, &params, GatInverseMode::ClosedFormUnbiased).abs() < 1e-12
        );
        assert_eq!(
            gat_inverse_sample(0.5, &params, GatInverseMode::ClosedFormUnbiased),
            0.0
        );
    }

    #[test]
    fn test_algebraic_inverse_exact_roundtrip() {
        let params = PoissonGaussianParams::<f64>::with_black_level(0.75, 1.8, 64.0);
        let src = Array2::from_shape_fn((6, 8), |(r, c)| 64.0 + (r * 8 + c) as f64 * 12.5);
        let fwd = gat_forward(src.view(), &params).unwrap();
        let inv = gat_inverse(fwd.view(), &params, GatInverseMode::Algebraic).unwrap();
        for (&a, &b) in src.iter().zip(inv.iter()) {
            assert!((a - b).abs() < 1e-11, "roundtrip mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn test_blind_poisson_gaussian_parameter_estimation() {
        let mut rng = TestRng(0xF01_2008);
        let true_gain = 1.6_f64;
        let true_read = 4.0_f64;
        let black_level = 256.0_f64;

        // 14-bit raw sensor scene spanning true dark shadows (y ≈ 0..20 ADU where read noise
        // dominates) up to 12_000 ADU highlights + a sharp step box.
        let clean = Array2::from_shape_fn((128, 128), |(r, c)| {
            if (40..70).contains(&r) && (50..85).contains(&c) {
                9_000.0
            } else if r < 24 {
                0.0
            } else {
                let t = (r - 24) as f64 / 103.0;
                12_000.0 * t * t
            }
        });
        let noisy =
            clean.mapv(|y| rng.sample_poisson_gaussian(y, true_gain, true_read, black_level));

        let est = estimate_poisson_gaussian_params(noisy.view(), black_level);
        assert!(
            (est.gain - true_gain).abs() < 0.25,
            "estimated gain {:.3} too far from true gain {true_gain}",
            est.gain
        );
        assert!(
            (est.sigma_read - true_read).abs() < 1.5,
            "estimated sigma_read {:.3} too far from true {true_read}",
            est.sigma_read
        );
        assert_eq!(est.black_level, black_level);
    }

    #[test]
    fn test_gat_denoise_works_across_14bit_raw_and_normalized_float_ranges() {
        // Test 1: 14-bit raw ADU image [256 .. 16383] (proving full >8-bit dynamic range support)
        let mut rng = TestRng(0x14B1_7DA7);
        let black = 256.0_f32;
        let gain_adu = 1.5_f32;
        let read_adu = 4.0_f32;

        let clean_14bit = Array2::from_shape_fn((64, 64), |(r, c)| {
            let y = if (16..48).contains(&r) && (16..48).contains(&c) {
                8_000.0_f32
            } else if r < 32 {
                120.0_f32
            } else {
                1_500.0_f32
            };
            let _ = c;
            black + y
        });
        let noisy_14bit = clean_14bit.mapv(|v| {
            rng.sample_poisson_gaussian(
                (v - black) as f64,
                gain_adu as f64,
                read_adu as f64,
                black as f64,
            ) as f32
        });

        let cfg_14bit = Bm3dGatConfig::<f32> {
            noise: Some(PoissonGaussianParams::with_black_level(
                gain_adu, read_adu, black,
            )),
            ..Default::default()
        };
        let out_14bit = bm3d_gat_denoise(noisy_14bit.view(), &cfg_14bit).unwrap();

        let in_mse_14 = mse(clean_14bit.view(), noisy_14bit.view());
        let out_mse_14 = mse(clean_14bit.view(), out_14bit.view());
        assert!(
            out_mse_14 < in_mse_14 * 0.15,
            "14-bit raw GAT MSE should drop >6x: in={in_mse_14:.1}, out={out_mse_14:.1}"
        );

        // Test 2: [0, 1] normalized linear float image via `from_full_well`
        let params_norm = PoissonGaussianParams::<f32>::from_full_well(2_000.0, 3.0).unwrap();
        let clean_norm = Array2::from_shape_fn((48, 48), |(r, c)| {
            if (12..36).contains(&r) && (10..38).contains(&c) {
                0.75_f32
            } else {
                0.04_f32
            }
        });
        let mut rng2 = TestRng(0xF10A_7320);
        let noisy_norm = clean_norm.mapv(|y| {
            rng2.sample_poisson_gaussian(
                y as f64,
                params_norm.gain as f64,
                params_norm.sigma_read as f64,
                0.0,
            ) as f32
        });
        let cfg_norm = Bm3dGatConfig::<f32> {
            noise: Some(params_norm),
            ..Default::default()
        };
        let out_norm = bm3d_gat_denoise(noisy_norm.view(), &cfg_norm).unwrap();
        assert!(
            mse(clean_norm.view(), out_norm.view())
                < mse(clean_norm.view(), noisy_norm.view()) * 0.2
        );
    }

    #[test]
    fn test_pure_gaussian_zero_gain_fallback_and_validation() {
        let mut rng = TestRng(9001);
        let clean = Array2::from_shape_fn(
            (40, 40),
            |(r, c)| {
                if r + c > 40 { 500.0_f64 } else { 100.0_f64 }
            },
        );
        let noisy = clean.mapv(|v| v + 15.0 * rng.next_gaussian());
        let cfg = Bm3dGatConfig::<f64> {
            noise: Some(PoissonGaussianParams::new(0.0, 15.0)),
            ..Default::default()
        };
        let denoised = bm3d_gat_denoise(noisy.view(), &cfg).unwrap();
        assert!(mse(clean.view(), denoised.view()) < mse(clean.view(), noisy.view()) * 0.25);

        // Validation rejections
        assert!(
            PoissonGaussianParams::<f32>::new(-1.0, 0.1)
                .validate()
                .is_err()
        );
        assert!(
            PoissonGaussianParams::<f32>::new(1.0, -0.1)
                .validate()
                .is_err()
        );
        assert!(PoissonGaussianParams::<f32>::from_full_well(0.0, 1.0).is_err());
        assert!(gat_forward(clean.view(), &PoissonGaussianParams::new(0.0, 1.0)).is_err());
    }
}
