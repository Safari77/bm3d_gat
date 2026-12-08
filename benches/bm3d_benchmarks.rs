//! Criterion benchmarks for BM3D core operations.
//!
//! Run with: cargo bench -p bm3d_core

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use ndarray::Array2;
use rand::prelude::*;
use rustfft::FftPlanner;

use bm3d_core::block_matching::{compute_integral_images, find_similar_patches};
use bm3d_core::{
    Bm3dDeblurConfig, Bm3dGatConfig, Bm3dKernelConfig, Bm3dMode, Bm3dPlans, GatInverseMode,
    PoissonGaussianParams, bm3d_deblur_with_plans, bm3d_gat_denoise_with_plans, boxcar_psf,
    estimate_poisson_gaussian_params, estimate_streak_profile_impl, estimate_white_noise_sigma,
    fft2d, gat_forward, gat_inverse, gaussian_psf, ifft2d, run_bm3d_kernel, wht2d_8x8_forward,
    wht2d_8x8_inverse,
};

// =============================================================================
// Helper Functions for Test Data Generation
// =============================================================================

fn random_matrix_f32(rows: usize, cols: usize, seed: u64) -> Array2<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    Array2::from_shape_fn((rows, cols), |_| rng.r#gen())
}

fn random_matrix_f64(rows: usize, cols: usize, seed: u64) -> Array2<f64> {
    let mut rng = StdRng::seed_from_u64(seed);
    Array2::from_shape_fn((rows, cols), |_| rng.r#gen())
}

fn run_bm3d_kernel_compat<F: bm3d_core::Bm3dFloat>(
    input_noisy: ndarray::ArrayView2<F>,
    input_pilot: ndarray::ArrayView2<F>,
    mode: Bm3dMode,
    sigma_psd: ndarray::ArrayView2<F>,
    sigma_map: ndarray::ArrayView2<F>,
    sigma_random: F,
    threshold: F,
    patch_size: usize,
    step_size: usize,
    search_window: usize,
    max_matches: usize,
    plans: &Bm3dPlans<F>,
) -> Array2<F> {
    let config = Bm3dKernelConfig {
        sigma_random,
        threshold,
        patch_size,
        step_size,
        search_window,
        max_matches,
        search_step: step_size,
        use_hadamard_fast_path: None,
    };
    run_bm3d_kernel(
        input_noisy,
        input_pilot,
        mode,
        sigma_psd,
        sigma_map,
        &config,
        plans,
    )
}

// =============================================================================
// FFT Benchmarks
// =============================================================================

fn bench_fft2d(c: &mut Criterion) {
    let mut group = c.benchmark_group("fft2d");

    for size in [8, 16, 32, 64, 128, 256] {
        let input = random_matrix_f32(size, size, 42);
        let mut planner = FftPlanner::new();
        let fft_row = planner.plan_fft_forward(size);
        let fft_col = planner.plan_fft_forward(size);
        let ifft_row = planner.plan_fft_inverse(size);
        let ifft_col = planner.plan_fft_inverse(size);

        group.throughput(Throughput::Elements((size * size) as u64));

        group.bench_with_input(BenchmarkId::new("forward", size), &size, |b, _| {
            b.iter(|| fft2d(black_box(input.view()), &fft_row, &fft_col))
        });

        let freq = fft2d(input.view(), &fft_row, &fft_col);
        group.bench_with_input(BenchmarkId::new("inverse", size), &size, |b, _| {
            b.iter(|| ifft2d(black_box(&freq), &ifft_row, &ifft_col))
        });

        group.bench_with_input(BenchmarkId::new("roundtrip", size), &size, |b, _| {
            b.iter(|| {
                let f = fft2d(black_box(input.view()), &fft_row, &fft_col);
                ifft2d(&f, &ifft_row, &ifft_col)
            })
        });
    }

    group.finish();
}

// =============================================================================
// WHT Benchmarks
// =============================================================================

fn bench_wht_8x8(c: &mut Criterion) {
    let mut group = c.benchmark_group("wht_8x8");
    let input = random_matrix_f32(8, 8, 123);

    group.throughput(Throughput::Elements(64));

    group.bench_function("forward", |b| {
        b.iter(|| wht2d_8x8_forward(black_box(input.view())))
    });

    let freq = wht2d_8x8_forward(input.view());
    group.bench_function("inverse", |b| {
        b.iter(|| wht2d_8x8_inverse(black_box(&freq)))
    });

    group.bench_function("roundtrip", |b| {
        b.iter(|| {
            let f = wht2d_8x8_forward(black_box(input.view()));
            wht2d_8x8_inverse(&f)
        })
    });

    group.finish();
}

// =============================================================================
// Block Matching Benchmarks
// =============================================================================

fn bench_block_matching(c: &mut Criterion) {
    let mut group = c.benchmark_group("block_matching");

    for size in [64, 128, 256] {
        let image = random_matrix_f32(size, size, 42);
        let (integral_sum, integral_sq_sum) = compute_integral_images(image.view());

        group.throughput(Throughput::Elements((size * size) as u64));

        group.bench_with_input(BenchmarkId::new("integral_images", size), &size, |b, _| {
            b.iter(|| compute_integral_images(black_box(image.view())))
        });

        group.bench_with_input(
            BenchmarkId::new("find_similar_8x8_win24_max16", size),
            &size,
            |b, _| {
                b.iter(|| {
                    find_similar_patches(
                        black_box(image.view()),
                        &integral_sum,
                        &integral_sq_sum,
                        (size / 2, size / 2),
                        (8, 8),
                        (24, 24),
                        16,
                        2,
                    )
                })
            },
        );

        group.bench_with_input(
            BenchmarkId::new("find_similar_8x8_win40_max64", size),
            &size,
            |b, _| {
                b.iter(|| {
                    find_similar_patches(
                        black_box(image.view()),
                        &integral_sum,
                        &integral_sq_sum,
                        (size / 2, size / 2),
                        (8, 8),
                        (40, 40),
                        64,
                        2,
                    )
                })
            },
        );
    }

    group.finish();
}

// =============================================================================
// Streak Profile Benchmarks
// =============================================================================

fn bench_streak_profile(c: &mut Criterion) {
    let mut group = c.benchmark_group("streak_profile");
    group.sample_size(20);

    for (rows, cols) in [(180, 256), (360, 512)] {
        let sinogram_f32 = random_matrix_f32(rows, cols, 42);
        let sinogram_f64 = random_matrix_f64(rows, cols, 42);

        group.throughput(Throughput::Elements((rows * cols) as u64));

        // f32 benchmarks
        group.bench_with_input(
            BenchmarkId::new("f32/iter1", format!("{}x{}", rows, cols)),
            &(rows, cols),
            |b, _| {
                b.iter(|| estimate_streak_profile_impl(black_box(sinogram_f32.view()), 3.0f32, 1))
            },
        );

        group.bench_with_input(
            BenchmarkId::new("f32/iter3", format!("{}x{}", rows, cols)),
            &(rows, cols),
            |b, _| {
                b.iter(|| estimate_streak_profile_impl(black_box(sinogram_f32.view()), 3.0f32, 3))
            },
        );

        // f64 benchmarks
        group.bench_with_input(
            BenchmarkId::new("f64/iter1", format!("{}x{}", rows, cols)),
            &(rows, cols),
            |b, _| {
                b.iter(|| estimate_streak_profile_impl(black_box(sinogram_f64.view()), 3.0f64, 1))
            },
        );

        group.bench_with_input(
            BenchmarkId::new("f64/iter3", format!("{}x{}", rows, cols)),
            &(rows, cols),
            |b, _| {
                b.iter(|| estimate_streak_profile_impl(black_box(sinogram_f64.view()), 3.0f64, 3))
            },
        );
    }

    group.finish();
}

// =============================================================================
// Full BM3D Pipeline Benchmarks
// =============================================================================

fn bench_bm3d_full(c: &mut Criterion) {
    let mut group = c.benchmark_group("bm3d_full");
    group.sample_size(10);

    for (size, label) in [(128, "small_128"), (256, "medium_256")] {
        let image = random_matrix_f32(size, size, 42);
        let sigma_psd = Array2::<f32>::zeros((8, 8));
        let sigma_map = Array2::<f32>::zeros((1, 1));
        let plans: Bm3dPlans<f32> = Bm3dPlans::new(8, 64);

        group.throughput(Throughput::Elements((size * size) as u64));

        group.bench_with_input(BenchmarkId::new("hard_threshold", label), &size, |b, _| {
            b.iter(|| {
                run_bm3d_kernel_compat(
                    black_box(image.view()),
                    image.view(),
                    Bm3dMode::HardThreshold,
                    sigma_psd.view(),
                    sigma_map.view(),
                    0.1,
                    2.7,
                    8,
                    2,
                    24,
                    64,
                    &plans,
                )
            })
        });

        let pilot = run_bm3d_kernel_compat(
            image.view(),
            image.view(),
            Bm3dMode::HardThreshold,
            sigma_psd.view(),
            sigma_map.view(),
            0.1,
            2.7,
            8,
            2,
            24,
            64,
            &plans,
        );

        group.bench_with_input(BenchmarkId::new("wiener", label), &size, |b, _| {
            b.iter(|| {
                run_bm3d_kernel_compat(
                    black_box(image.view()),
                    pilot.view(),
                    Bm3dMode::Wiener,
                    sigma_psd.view(),
                    sigma_map.view(),
                    0.1,
                    0.0,
                    8,
                    2,
                    24,
                    64,
                    &plans,
                )
            })
        });

        group.bench_with_input(BenchmarkId::new("full_2pass", label), &size, |b, _| {
            b.iter(|| {
                let ht_result = run_bm3d_kernel_compat(
                    black_box(image.view()),
                    image.view(),
                    Bm3dMode::HardThreshold,
                    sigma_psd.view(),
                    sigma_map.view(),
                    0.1,
                    2.7,
                    8,
                    2,
                    24,
                    64,
                    &plans,
                );
                run_bm3d_kernel_compat(
                    image.view(),
                    ht_result.view(),
                    Bm3dMode::Wiener,
                    sigma_psd.view(),
                    sigma_map.view(),
                    0.1,
                    0.0,
                    8,
                    2,
                    24,
                    64,
                    &plans,
                )
            })
        });
    }

    group.finish();
}

// =============================================================================
// f32 vs f64 Precision Comparison Benchmarks
// =============================================================================

fn bench_precision_comparison(c: &mut Criterion) {
    let mut group = c.benchmark_group("f32_vs_f64");
    group.sample_size(10);

    // Benchmark full BM3D pipeline for both precisions
    let size = 128;
    let image_f32 = random_matrix_f32(size, size, 42);
    let image_f64 = random_matrix_f64(size, size, 42);
    let sigma_psd_f32 = Array2::<f32>::zeros((8, 8));
    let sigma_psd_f64 = Array2::<f64>::zeros((8, 8));
    let sigma_map_f32 = Array2::<f32>::zeros((1, 1));
    let sigma_map_f64 = Array2::<f64>::zeros((1, 1));
    let plans_f32: Bm3dPlans<f32> = Bm3dPlans::new(8, 64);
    let plans_f64: Bm3dPlans<f64> = Bm3dPlans::new(8, 64);

    group.throughput(Throughput::Elements((size * size) as u64));

    // f32 full 2-pass pipeline
    group.bench_function("bm3d_128_f32", |b| {
        b.iter(|| {
            let ht_result = run_bm3d_kernel_compat(
                black_box(image_f32.view()),
                image_f32.view(),
                Bm3dMode::HardThreshold,
                sigma_psd_f32.view(),
                sigma_map_f32.view(),
                0.1f32,
                2.7f32,
                8,
                2,
                24,
                64,
                &plans_f32,
            );
            run_bm3d_kernel_compat(
                image_f32.view(),
                ht_result.view(),
                Bm3dMode::Wiener,
                sigma_psd_f32.view(),
                sigma_map_f32.view(),
                0.1f32,
                0.0f32,
                8,
                2,
                24,
                64,
                &plans_f32,
            )
        })
    });

    // f64 full 2-pass pipeline
    group.bench_function("bm3d_128_f64", |b| {
        b.iter(|| {
            let ht_result = run_bm3d_kernel_compat(
                black_box(image_f64.view()),
                image_f64.view(),
                Bm3dMode::HardThreshold,
                sigma_psd_f64.view(),
                sigma_map_f64.view(),
                0.1f64,
                2.7f64,
                8,
                2,
                24,
                64,
                &plans_f64,
            );
            run_bm3d_kernel_compat(
                image_f64.view(),
                ht_result.view(),
                Bm3dMode::Wiener,
                sigma_psd_f64.view(),
                sigma_map_f64.view(),
                0.1f64,
                0.0f64,
                8,
                2,
                24,
                64,
                &plans_f64,
            )
        })
    });

    group.finish();
}

// =============================================================================
// BM3D-DEB Deblurring Benchmarks
// =============================================================================

fn bench_bm3d_deblur(c: &mut Criterion) {
    let mut group = c.benchmark_group("bm3d_deblur");
    group.sample_size(10);

    let psf_gauss_f32 = gaussian_psf::<f32>(1.2, 1.2);
    let psf_box_f32 = boxcar_psf::<f32>(3, 3);
    let psf_gauss_f64 = gaussian_psf::<f64>(1.2, 1.2);

    let config_f32 = Bm3dDeblurConfig::<f32> {
        sigma: 0.02,
        reg_ri: 1.0,
        reg_rwi: 1.0,
        patch_size: 8,
        step_size: 3,
        search_window: 24,
        max_matches: 16,
        ..Default::default()
    };
    let plans_f32 = Bm3dPlans::<f32>::new(config_f32.patch_size, config_f32.max_matches);

    for size in [64usize, 128, 256] {
        let image = random_matrix_f32(size, size, 2026);
        group.throughput(Throughput::Elements((size * size) as u64));
        group.bench_with_input(BenchmarkId::new("gauss_1.2_f32", size), &image, |b, img| {
            b.iter(|| {
                black_box(
                    bm3d_deblur_with_plans(
                        black_box(img.view()),
                        black_box(psf_gauss_f32.view()),
                        black_box(&config_f32),
                        &plans_f32,
                    )
                    .expect("valid benchmark inputs"),
                )
            })
        });
    }

    // Compare PSF type, Hadamard fast path, f64 precision, and white-noise sigma estimation at 128x128
    let size = 128usize;
    let image_128_f32 = random_matrix_f32(size, size, 128);
    let image_128_f64 = random_matrix_f64(size, size, 128);
    group.throughput(Throughput::Elements((size * size) as u64));

    group.bench_function("box_3x3_f32/128", |b| {
        b.iter(|| {
            black_box(
                bm3d_deblur_with_plans(
                    black_box(image_128_f32.view()),
                    black_box(psf_box_f32.view()),
                    black_box(&config_f32),
                    &plans_f32,
                )
                .expect("valid benchmark inputs"),
            )
        })
    });

    let config_hadamard = Bm3dDeblurConfig::<f32> {
        use_hadamard_fast_path: Some(true),
        ..config_f32.clone()
    };
    group.bench_function("gauss_1.2_hadamard_f32/128", |b| {
        b.iter(|| {
            black_box(
                bm3d_deblur_with_plans(
                    black_box(image_128_f32.view()),
                    black_box(psf_gauss_f32.view()),
                    black_box(&config_hadamard),
                    &plans_f32,
                )
                .expect("valid benchmark inputs"),
            )
        })
    });

    let config_f64 = Bm3dDeblurConfig::<f64> {
        sigma: 0.02,
        reg_ri: 1.0,
        reg_rwi: 1.0,
        patch_size: 8,
        step_size: 3,
        search_window: 24,
        max_matches: 16,
        ..Default::default()
    };
    let plans_f64 = Bm3dPlans::<f64>::new(config_f64.patch_size, config_f64.max_matches);
    group.bench_function("gauss_1.2_f64/128", |b| {
        b.iter(|| {
            black_box(
                bm3d_deblur_with_plans(
                    black_box(image_128_f64.view()),
                    black_box(psf_gauss_f64.view()),
                    black_box(&config_f64),
                    &plans_f64,
                )
                .expect("valid benchmark inputs"),
            )
        })
    });

    let image_512_f32 = random_matrix_f32(512, 512, 512);
    group.throughput(Throughput::Elements(512 * 512));
    group.bench_function("estimate_white_noise_sigma_f32/512", |b| {
        b.iter(|| black_box(estimate_white_noise_sigma(black_box(image_512_f32.view()))))
    });

    group.finish();
}

// =============================================================================
// Generalized Anscombe Transform (GAT) & Poisson-Gaussian BM3D Benchmarks
// =============================================================================

fn bench_bm3d_gat(c: &mut Criterion) {
    let mut group = c.benchmark_group("bm3d_gat");
    group.sample_size(10);

    let params_16bit = PoissonGaussianParams::<f32>::with_black_level(1.5, 4.0, 256.0);
    let raw_512 = random_matrix_f32(512, 512, 16384).mapv(|v| 256.0 + v * 16_000.0);

    group.throughput(Throughput::Elements(512 * 512));
    group.bench_function("gat_forward_inverse_unbiased_f32/512", |b| {
        b.iter(|| {
            let fwd = gat_forward(black_box(raw_512.view()), black_box(&params_16bit))
                .expect("valid GAT input");
            black_box(
                gat_inverse(
                    black_box(fwd.view()),
                    black_box(&params_16bit),
                    GatInverseMode::ClosedFormUnbiased,
                )
                .expect("valid GAT inverse"),
            )
        })
    });

    group.bench_function("estimate_poisson_gaussian_params_f32/512", |b| {
        b.iter(|| {
            black_box(estimate_poisson_gaussian_params(
                black_box(raw_512.view()),
                black_box(256.0_f32),
            ))
        })
    });

    let gat_cfg = Bm3dGatConfig::<f32> {
        noise: Some(params_16bit),
        patch_size: 8,
        step_size: 3,
        search_window: 24,
        max_matches: 16,
        ..Default::default()
    };
    let plans = Bm3dPlans::<f32>::new(gat_cfg.patch_size, gat_cfg.max_matches);

    for size in [64usize, 128, 256] {
        let raw_img = random_matrix_f32(size, size, 4096).mapv(|v| 256.0 + v * 16_000.0);
        group.throughput(Throughput::Elements((size * size) as u64));
        group.bench_with_input(
            BenchmarkId::new("known_params_f32", size),
            &raw_img,
            |b, img| {
                b.iter(|| {
                    black_box(
                        bm3d_gat_denoise_with_plans(
                            black_box(img.view()),
                            black_box(&gat_cfg),
                            &plans,
                        )
                        .expect("valid GAT denoise"),
                    )
                })
            },
        );
    }

    let raw_128 = random_matrix_f32(128, 128, 999).mapv(|v| 256.0 + v * 16_000.0);
    let blind_cfg = Bm3dGatConfig::<f32> {
        noise: None,
        black_level: 256.0,
        ..gat_cfg
    };
    group.throughput(Throughput::Elements(128 * 128));
    group.bench_function("blind_auto_params_f32/128", |b| {
        b.iter(|| {
            black_box(
                bm3d_gat_denoise_with_plans(
                    black_box(raw_128.view()),
                    black_box(&blind_cfg),
                    &plans,
                )
                .expect("valid blind GAT denoise"),
            )
        })
    });

    group.finish();
}

// =============================================================================
// Criterion Configuration
// =============================================================================

criterion_group!(
    benches,
    bench_fft2d,
    bench_wht_8x8,
    bench_block_matching,
    bench_streak_profile,
    bench_bm3d_full,
    bench_precision_comparison,
    bench_bm3d_deblur,
    bench_bm3d_gat,
);

criterion_main!(benches);
