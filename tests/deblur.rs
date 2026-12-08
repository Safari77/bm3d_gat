//! Integration tests for BM3D-DEB (`bm3d_deblur`) and wondermagick API compatibility.

use bm3d_core::{
    Bm3dDeblurConfig as CoreDeblurConfig, Bm3dFloat, Bm3dPlans, bm3d_deblur,
    bm3d_deblur_with_plans, boxcar_psf, estimate_white_noise_sigma, gaussian_psf,
};
use ndarray::{Array2, ArrayView2};

struct Lcg(u64);

impl Lcg {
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
}

fn reflect_idx(idx: isize, len: usize) -> usize {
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

fn blur_reflective<F: Bm3dFloat>(img: ArrayView2<F>, psf: ArrayView2<F>) -> Array2<F> {
    let (rows, cols) = img.dim();
    let (pr, pc) = psf.dim();
    let cr = (pr / 2) as isize;
    let cc = (pc / 2) as isize;
    Array2::from_shape_fn((rows, cols), |(r, c)| {
        let mut sum = F::zero();
        for kr in 0..pr {
            let sr = reflect_idx(r as isize - (kr as isize - cr), rows);
            for kc in 0..pc {
                let sc = reflect_idx(c as isize - (kc as isize - cc), cols);
                sum += img[[sr, sc]] * psf[[kr, kc]];
            }
        }
        sum
    })
}

fn psnr<F: Bm3dFloat>(clean: ArrayView2<F>, test: ArrayView2<F>) -> f64 {
    let mse = clean
        .iter()
        .zip(test.iter())
        .map(|(&a, &b)| {
            let d = a.to_f64().unwrap() - b.to_f64().unwrap();
            d * d
        })
        .sum::<f64>()
        / (clean.len() as f64);
    10.0 * (1.0 / mse.max(1e-15)).log10()
}

fn natural_like_scene<F: Bm3dFloat>(rows: usize, cols: usize) -> Array2<F> {
    Array2::from_shape_fn((rows, cols), |(r, c)| {
        let y = r as f64 / (rows as f64);
        let x = c as f64 / (cols as f64);
        // Smooth illumination + high-contrast shapes + fine oriented texture
        let base =
            0.15 + 0.15 * (std::f64::consts::PI * x).sin() * (std::f64::consts::PI * y).cos();
        let rect = if (0.2..0.55).contains(&y) && (0.18..0.48).contains(&x) {
            0.55
        } else {
            0.0
        };
        let dist_sq = (y - 0.68) * (y - 0.68) + (x - 0.68) * (x - 0.68);
        let ring = if (0.01..0.045).contains(&dist_sq) {
            0.45
        } else {
            0.0
        };
        let stripes = if y > 0.6 && x < 0.45 {
            0.20 * (2.0 * std::f64::consts::PI * (c as f64) / 7.0).cos()
        } else {
            0.0
        };
        F::from_f64_c((base + rect + ring + stripes).clamp(0.0, 1.0))
    })
}

#[test]
fn wondermagick_call_pattern_compatibility() {
    // Mirrors wondermagick's exact imports, struct construction, and auto-sigma flow.
    const MIN_AUTO_SIGMA: f32 = 1.0 / 255.0;
    let clean = natural_like_scene::<f32>(64, 80);
    let psf = gaussian_psf::<f32>(1.2, 1.2);
    let blurred = blur_reflective(clean.view(), psf.view());

    let mut rng = Lcg(0xCAFE_BABE);
    let true_sigma = 0.015_f32;
    let lightness =
        blurred.mapv(|v| (v + true_sigma * (rng.next_gaussian() as f32)).clamp(0.0, 1.0));

    let auto_sigma = estimate_white_noise_sigma(lightness.view()).max(MIN_AUTO_SIGMA);
    assert!(
        (auto_sigma - true_sigma).abs() < 0.006,
        "auto_sigma {auto_sigma} too far from {true_sigma}"
    );

    let core_config = CoreDeblurConfig::<f32> {
        sigma: auto_sigma,
        reg_ri: 1.0,
        reg_rwi: 1.0,
        patch_size: 8,
        step_size: 3,
        search_window: 32,
        max_matches: 32,
        ..Default::default()
    };

    let restored = bm3d_deblur(lightness.view(), psf.view(), &core_config).unwrap();
    assert_eq!(restored.dim(), (64, 80));

    let in_psnr = psnr(clean.view(), lightness.view());
    let out_psnr = psnr(clean.view(), restored.view());
    assert!(
        out_psnr > in_psnr + 2.5,
        "wondermagick pipeline expected PSNR gain: in={in_psnr:.2} dB, out={out_psnr:.2} dB"
    );
}

#[test]
fn auto_sigma_zero_in_config_restores_without_manual_estimate() {
    let clean = natural_like_scene::<f32>(56, 56);
    let psf = gaussian_psf::<f32>(1.1, 1.1);
    let mut rng = Lcg(99);
    let observed = blur_reflective(clean.view(), psf.view())
        .mapv(|v| v + 0.012_f32 * (rng.next_gaussian() as f32));

    // Default config has sigma == 0.0, triggering internal white-noise estimation.
    let cfg = CoreDeblurConfig::<f32>::default();
    let restored = bm3d_deblur(observed.view(), psf.view(), &cfg).unwrap();
    assert!(psnr(clean.view(), restored.view()) > psnr(clean.view(), observed.view()) + 2.0);
}

#[test]
fn anisotropic_directional_blur_recovery() {
    let clean = natural_like_scene::<f32>(48, 64);
    // Horizontal-only motion/defocus PSFs: 1 x W
    for psf in [gaussian_psf::<f32>(0.0, 1.8), boxcar_psf::<f32>(1, 5)] {
        assert_eq!(psf.dim().0, 1);
        let mut rng = Lcg(2026);
        let observed = blur_reflective(clean.view(), psf.view())
            .mapv(|v| v + 0.01_f32 * (rng.next_gaussian() as f32));
        let cfg = CoreDeblurConfig::<f32> {
            sigma: 0.01,
            reg_rwi: 0.1,
            ..Default::default()
        };
        let restored = bm3d_deblur(observed.view(), psf.view(), &cfg).unwrap();
        let in_psnr = psnr(clean.view(), observed.view());
        let out_psnr = psnr(clean.view(), restored.view());
        assert!(
            out_psnr > in_psnr + 2.5,
            "directional PSF {:?} expected PSNR gain: in={in_psnr:.2}, out={out_psnr:.2}",
            psf.dim()
        );
    }
}

#[test]
fn transpose_equivariance_on_rectangular_image_and_anisotropic_psf() {
    // Checks that rows/cols are never swapped across OTF embedding, padding, FFT plans,
    // or 2D patch basis variance projection: deblur(Z^T, V^T) == deblur(Z, V)^T.
    let clean = natural_like_scene::<f64>(36, 52);
    let psf = gaussian_psf::<f64>(1.6, 0.7);
    assert_ne!(psf.dim().0, psf.dim().1);

    let mut rng = Lcg(13579);
    let observed =
        blur_reflective(clean.view(), psf.view()).mapv(|v| v + 0.02 * rng.next_gaussian());

    let cfg = CoreDeblurConfig::<f64> {
        sigma: 0.02,
        patch_size: 8,
        step_size: 4,
        search_window: 16,
        max_matches: 16,
        ..Default::default()
    };

    let out = bm3d_deblur(observed.view(), psf.view(), &cfg).unwrap();

    let observed_t = observed.t().to_owned();
    let psf_t = psf.t().to_owned();
    let out_t = bm3d_deblur(observed_t.view(), psf_t.view(), &cfg).unwrap();
    let out_from_t = out_t.t();

    assert_eq!(out.dim(), out_from_t.dim());
    let max_diff = out
        .iter()
        .zip(out_from_t.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff < 1e-10,
        "transpose equivariance broken: max_diff = {max_diff:e}"
    );
}

#[test]
fn f32_and_f64_agree_closely_and_hadamard_fast_path_works() {
    let clean_f64 = natural_like_scene::<f64>(48, 48);
    let psf_f64 = gaussian_psf::<f64>(1.2, 1.2);
    let mut rng = Lcg(4242);
    let obs_f64 =
        blur_reflective(clean_f64.view(), psf_f64.view()).mapv(|v| v + 0.02 * rng.next_gaussian());
    let obs_f32 = obs_f64.mapv(|v| v as f32);
    let psf_f32 = psf_f64.mapv(|v| v as f32);

    let cfg64 = CoreDeblurConfig::<f64> {
        sigma: 0.02,
        use_hadamard_fast_path: Some(false),
        ..Default::default()
    };
    let cfg32 = CoreDeblurConfig::<f32> {
        sigma: 0.02,
        use_hadamard_fast_path: Some(false),
        ..Default::default()
    };
    let out64 = bm3d_deblur(obs_f64.view(), psf_f64.view(), &cfg64).unwrap();
    let out32 = bm3d_deblur(obs_f32.view(), psf_f32.view(), &cfg32).unwrap();

    let rms_diff = (out64
        .iter()
        .zip(out32.iter())
        .map(|(&a, &b)| {
            let d = a - (b as f64);
            d * d
        })
        .sum::<f64>()
        / (out64.len() as f64))
        .sqrt();
    assert!(
        rms_diff < 1e-3,
        "f32 and f64 outputs diverged: rms_diff = {rms_diff}"
    );

    // Also verify Hadamard 8x8 fast path improves PSNR cleanly.
    let cfg_hadamard = CoreDeblurConfig::<f32> {
        sigma: 0.02,
        use_hadamard_fast_path: Some(true),
        ..Default::default()
    };
    let out_hadamard = bm3d_deblur(obs_f32.view(), psf_f32.view(), &cfg_hadamard).unwrap();
    let clean_f32 = clean_f64.mapv(|v| v as f32);
    assert!(
        psnr(clean_f32.view(), out_hadamard.view()) > psnr(clean_f32.view(), obs_f32.view()) + 2.5
    );
}

#[test]
fn non_default_patch_sizes_and_plan_reuse_match_exactly() {
    let clean = natural_like_scene::<f32>(36, 44);
    let psf = boxcar_psf::<f32>(3, 3);
    let mut rng = Lcg(31415);
    let obs = blur_reflective(clean.view(), psf.view())
        .mapv(|v| v + 0.015_f32 * (rng.next_gaussian() as f32));

    for patch_size in [4usize, 6, 8, 10] {
        let cfg = CoreDeblurConfig::<f32> {
            sigma: 0.015,
            patch_size,
            step_size: patch_size / 2,
            search_window: 16,
            max_matches: 12,
            search_step: Some(2),
            reg_rwi: 0.5,
            ..Default::default()
        };
        let direct = bm3d_deblur(obs.view(), psf.view(), &cfg).unwrap();
        let plans = Bm3dPlans::<f32>::new(patch_size, 16);
        let with_plans = bm3d_deblur_with_plans(obs.view(), psf.view(), &cfg, &plans).unwrap();
        assert_eq!(direct, with_plans);
    }
}

#[test]
fn step_size_and_small_image_boundaries_enforced() {
    let psf = gaussian_psf::<f32>(1.0, 1.0);
    let mut rng = Lcg(888);
    let img = Array2::from_shape_fn((21, 23), |_| rng.next_f64() as f32);

    // step_size == patch_size must succeed and filter every pixel (including non-multiple edges).
    let cfg_max_step = CoreDeblurConfig::<f32> {
        sigma: 0.05,
        patch_size: 8,
        step_size: 8,
        ..Default::default()
    };
    let filtered = bm3d_deblur(img.view(), psf.view(), &cfg_max_step).unwrap();
    let unchanged = filtered
        .iter()
        .zip(img.iter())
        .filter(|&(a, b)| a == b)
        .count();
    assert_eq!(
        unchanged, 0,
        "every pixel including bottom/right border strips must be filtered"
    );

    // step_size > patch_size must be refused.
    let cfg_bad_step = CoreDeblurConfig::<f32> {
        sigma: 0.05,
        patch_size: 8,
        step_size: 9,
        ..Default::default()
    };
    assert!(bm3d_deblur(img.view(), psf.view(), &cfg_bad_step).is_err());

    // Image smaller than patch_size in either dimension must be refused.
    let tiny = Array2::<f32>::zeros((8, 7));
    assert!(bm3d_deblur(tiny.view(), psf.view(), &cfg_max_step).is_err());
}

#[test]
fn non_contiguous_and_fortran_memory_layouts_match_standard_layout() {
    use ndarray::{ShapeBuilder, s};

    let clean = natural_like_scene::<f32>(40, 48);
    let psf = gaussian_psf::<f32>(1.1, 0.9);
    let mut rng = Lcg(7171);
    let standard = blur_reflective(clean.view(), psf.view())
        .mapv(|v| v + 0.015_f32 * (rng.next_gaussian() as f32));

    // Fortran (column-major) layout for both image and PSF
    let mut fortran_img = Array2::<f32>::zeros((40, 48).f());
    fortran_img.assign(&standard);
    assert!(fortran_img.as_slice().is_none());

    let mut fortran_psf = Array2::<f32>::zeros(psf.dim().f());
    fortran_psf.assign(&psf);
    assert!(fortran_psf.as_slice().is_none());

    // Strided sub-slice inside a larger padded canvas
    let mut canvas = Array2::<f32>::zeros((50, 60));
    canvas.slice_mut(s![5..45, 6..54]).assign(&standard);
    let sliced_view = canvas.slice(s![5..45, 6..54]);
    assert!(sliced_view.as_slice().is_none());

    assert_eq!(
        estimate_white_noise_sigma(standard.view()),
        estimate_white_noise_sigma(fortran_img.view())
    );
    assert_eq!(
        estimate_white_noise_sigma(standard.view()),
        estimate_white_noise_sigma(sliced_view)
    );

    let cfg = CoreDeblurConfig::<f32> {
        sigma: 0.015,
        ..Default::default()
    };
    let expected = bm3d_deblur(standard.view(), psf.view(), &cfg).unwrap();
    let got_fortran = bm3d_deblur(fortran_img.view(), fortran_psf.view(), &cfg).unwrap();
    let got_sliced = bm3d_deblur(sliced_view, psf.view(), &cfg).unwrap();

    assert_eq!(expected, got_fortran);
    assert_eq!(expected, got_sliced);
}
