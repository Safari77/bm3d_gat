//! Integration tests for Generalized Anscombe Transform (GAT) and Poisson-Gaussian BM3D.

use bm3d_core::{
    Bm3dConfig, Bm3dFloat, Bm3dGatConfig, Bm3dPlans, GatInverseMode, PoissonGaussianParams,
    RingRemovalMode, bm3d_gat_denoise, bm3d_gat_denoise_with_plans, bm3d_ring_artifact_removal,
    estimate_poisson_gaussian_params, gat_forward, gat_inverse,
};
use ndarray::{Array2, ArrayView2, ShapeBuilder, s};

struct Rng(u64);

impl Rng {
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
            let z = self.next_gaussian();
            (lambda + lambda.sqrt() * z + (z * z - 1.0) / 6.0)
                .round()
                .max(0.0)
        }
    }

    fn corrupt<F: Bm3dFloat>(
        &mut self,
        clean: ArrayView2<F>,
        params: &PoissonGaussianParams<F>,
    ) -> Array2<F> {
        let gain = params.gain.to_f64().unwrap();
        let read = params.sigma_read.to_f64().unwrap();
        let black = params.black_level.to_f64().unwrap();

        clean.mapv(|v| {
            let y = (v.to_f64().unwrap() - black).max(0.0);
            let shot = if gain > 0.0 {
                gain * self.next_poisson(y / gain)
            } else {
                y
            };
            F::from_f64_c(black + shot + read * self.next_gaussian())
        })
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
fn gat_outperforms_homoscedastic_bm3d_on_wide_dynamic_range_shot_noise() {
    // Left half has low-photon shadow bars (2 vs 10 photons: low noise std ~1.4-3.2);
    // Right half has bright highlight plateaus (200 vs 500 photons: high noise std ~14-22).
    // Homoscedastic BM3D calibrated to global RMS noise (~13) wipes out the shadow bars,
    // whereas GAT stabilizes both halves to unit variance and preserves shadow detail while
    // smoothing highlight shot noise.
    let rows = 64usize;
    let cols = 64usize;
    let clean = Array2::from_shape_fn((rows, cols), |(r, c)| {
        if c < cols / 2 {
            // Fine shadow structure
            if (r / 4) % 2 == 0 { 10.0_f32 } else { 2.0_f32 }
        } else if r < rows / 2 {
            500.0_f32
        } else {
            220.0_f32
        }
    });

    let params = PoissonGaussianParams::<f32>::new(1.0, 0.5);
    let mut rng = Rng(0xABCD_EF01);
    let noisy = rng.corrupt(clean.view(), &params);

    let gat_cfg = Bm3dGatConfig::<f32> {
        noise: Some(params),
        ..Default::default()
    };
    let gat_out = bm3d_gat_denoise(noisy.view(), &gat_cfg).unwrap();

    // Homoscedastic generic BM3D using average global noise std (normalized to [0, 1] range ~550)
    let global_noise_rms = mse(clean.view(), noisy.view()).sqrt() as f32;
    let d_min = noisy.iter().copied().fold(f32::INFINITY, f32::min);
    let d_max = noisy.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let homoscedastic_cfg = Bm3dConfig::<f32> {
        sigma_random: global_noise_rms / (d_max - d_min),
        step_size: 3,
        ..Default::default()
    };
    let homo_out =
        bm3d_ring_artifact_removal(noisy.view(), RingRemovalMode::Generic, &homoscedastic_cfg)
            .unwrap();

    let shadow_clean = clean.slice(s![.., 0..cols / 2]);
    let gat_shadow_mse = mse(shadow_clean, gat_out.slice(s![.., 0..cols / 2]));
    let homo_shadow_mse = mse(shadow_clean, homo_out.slice(s![.., 0..cols / 2]));

    assert!(
        gat_shadow_mse < homo_shadow_mse * 0.65,
        "GAT should preserve low-count shadow detail much better than homoscedastic BM3D: gat={gat_shadow_mse:.2}, homo={homo_shadow_mse:.2}"
    );
    assert!(
        mse(clean.view(), gat_out.view()) < mse(clean.view(), noisy.view()) * 0.15,
        "overall GAT MSE should drop dramatically"
    );
}

#[test]
fn bit_depth_and_unit_scaling_equivariance_from_float01_to_16bit_adu() {
    // Multiplying intensities and (gain, sigma_read, black_level) by 65_535 (e.g. [0, 1] float
    // vs 16-bit raw ADU) must yield the exact scaled output to floating-point precision.
    let params_01 =
        PoissonGaussianParams::<f64>::with_black_level(1.0 / 4096.0, 2.5 / 4096.0, 0.02);
    let clean_01 = Array2::from_shape_fn((40, 48), |(r, c)| {
        let base = if (10..30).contains(&r) && (12..36).contains(&c) {
            0.80
        } else {
            0.05 + 0.25 * (c as f64 / 47.0)
        };
        params_01.black_level + base
    });

    let mut rng = Rng(20261208);
    let noisy_01 = rng.corrupt(clean_01.view(), &params_01);

    let cfg_01 = Bm3dGatConfig::<f64> {
        noise: Some(params_01),
        ..Default::default()
    };
    let out_01 = bm3d_gat_denoise(noisy_01.view(), &cfg_01).unwrap();

    let scale_16bit = 65_535.0_f64;
    let params_16 = PoissonGaussianParams::<f64>::with_black_level(
        params_01.gain * scale_16bit,
        params_01.sigma_read * scale_16bit,
        params_01.black_level * scale_16bit,
    );
    let noisy_16 = noisy_01.mapv(|v| v * scale_16bit);
    let cfg_16 = Bm3dGatConfig::<f64> {
        noise: Some(params_16),
        ..Default::default()
    };
    let out_16 = bm3d_gat_denoise(noisy_16.view(), &cfg_16).unwrap();

    let max_rel_err = out_01
        .iter()
        .zip(out_16.iter())
        .map(|(&u, &s)| ((s / scale_16bit) - u).abs())
        .fold(0.0_f64, f64::max);

    assert!(
        max_rel_err < 1e-10,
        "GAT scaling equivariance between [0,1] and 16-bit ADU violated: max_err={max_rel_err:e}"
    );
}

#[test]
fn blind_auto_mode_denoises_16bit_raw_sensor_frame() {
    let black = 1024.0_f32;
    let true_params = PoissonGaussianParams::<f32>::with_black_level(2.2, 6.5, black);

    let clean = Array2::from_shape_fn((80, 80), |(r, c)| {
        let ramp = 45_000.0 * (r as f32 / 79.0) * 0.6 + 15_000.0 * (c as f32 / 79.0) * 0.4;
        let patch = if (20..55).contains(&r) && (25..60).contains(&c) {
            12_000.0
        } else {
            ramp
        };
        black + patch
    });

    let mut rng = Rng(0x16B1_7000);
    let noisy = rng.corrupt(clean.view(), &true_params);

    // Blind config: `noise: None`, only black_level provided
    let blind_cfg = Bm3dGatConfig::<f32> {
        noise: None,
        black_level: black,
        ..Default::default()
    };
    let restored = bm3d_gat_denoise(noisy.view(), &blind_cfg).unwrap();

    let in_mse = mse(clean.view(), noisy.view());
    let out_mse = mse(clean.view(), restored.view());
    assert!(
        out_mse < in_mse * 0.15,
        "blind 16-bit GAT MSE should drop >6x: in={in_mse:.1}, out={out_mse:.1}"
    );
}

#[test]
fn low_photon_flux_conservation_unbiased_vs_algebraic() {
    let true_flux = 1.8_f64;
    let clean = Array2::from_elem((64, 64), true_flux);
    let params = PoissonGaussianParams::<f64>::pure_poisson(1.0);
    let mut rng = Rng(7777);
    let noisy = rng.corrupt(clean.view(), &params);

    let out_unbiased = bm3d_gat_denoise(
        noisy.view(),
        &Bm3dGatConfig {
            noise: Some(params),
            inverse_mode: GatInverseMode::ClosedFormUnbiased,
            ..Default::default()
        },
    )
    .unwrap();
    let out_algebraic = bm3d_gat_denoise(
        noisy.view(),
        &Bm3dGatConfig {
            noise: Some(params),
            inverse_mode: GatInverseMode::Algebraic,
            ..Default::default()
        },
    )
    .unwrap();

    let mean_unbiased = out_unbiased.mean().unwrap();
    let mean_algebraic = out_algebraic.mean().unwrap();

    assert!(
        (mean_unbiased - true_flux).abs() < 0.08,
        "unbiased GAT mean flux {mean_unbiased:.4} drifted from true {true_flux}"
    );
    assert!(
        (mean_unbiased - true_flux).abs() < (mean_algebraic - true_flux).abs() * 0.4,
        "unbiased flux error should beat algebraic dark bias ({mean_unbiased:.4} vs {mean_algebraic:.4})"
    );
}

#[test]
fn plans_reuse_hadamard_and_non_contiguous_layouts() {
    let params = PoissonGaussianParams::<f32>::from_full_well(4_000.0, 2.0).unwrap();
    let clean = Array2::from_shape_fn((36, 44), |(r, c)| {
        if (8..28).contains(&r) && (10..34).contains(&c) {
            0.70_f32
        } else {
            0.08_f32
        }
    });
    let mut rng = Rng(555);
    let noisy = rng.corrupt(clean.view(), &params);

    let mut fortran = Array2::<f32>::zeros((36, 44).f());
    fortran.assign(&noisy);
    assert!(fortran.as_slice().is_none());

    assert_eq!(
        gat_forward(noisy.view(), &params).unwrap(),
        gat_forward(fortran.view(), &params).unwrap()
    );
    let vst = gat_forward(fortran.view(), &params).unwrap();
    let mut vst_f = Array2::<f32>::zeros((36, 44).f());
    vst_f.assign(&vst);
    assert_eq!(
        gat_inverse(vst.view(), &params, GatInverseMode::ClosedFormUnbiased).unwrap(),
        gat_inverse(vst_f.view(), &params, GatInverseMode::ClosedFormUnbiased).unwrap()
    );
    assert_eq!(
        estimate_poisson_gaussian_params(noisy.view(), 0.0),
        estimate_poisson_gaussian_params(fortran.view(), 0.0)
    );

    let cfg = Bm3dGatConfig::<f32> {
        noise: Some(params),
        use_hadamard_fast_path: Some(true),
        ..Default::default()
    };
    let plans = Bm3dPlans::<f32>::new(8, 16);
    let out_std = bm3d_gat_denoise(noisy.view(), &cfg).unwrap();
    let out_plans = bm3d_gat_denoise_with_plans(fortran.view(), &cfg, &plans).unwrap();
    assert_eq!(out_std, out_plans);
}
