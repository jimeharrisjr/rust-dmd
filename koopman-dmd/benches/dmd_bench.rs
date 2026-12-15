use criterion::{black_box, criterion_group, criterion_main, Criterion};
use koopman_dmd::*;

fn make_signal(n_vars: usize, n_time: usize) -> faer::Mat<f64> {
    let mut data = faer::Mat::<f64>::zeros(n_vars, n_time);
    for j in 0..n_time {
        let t = j as f64 * 0.05;
        for i in 0..n_vars {
            data[(i, j)] = ((i + 1) as f64 * t).sin() + 0.1 * ((i + 3) as f64 * t * 2.0).cos();
        }
    }
    data
}

fn bench_dmd(c: &mut Criterion) {
    let mut group = c.benchmark_group("dmd");

    for &(n_vars, n_time) in &[(5, 100), (10, 200), (20, 500), (50, 1000)] {
        let data = make_signal(n_vars, n_time);
        let config = DmdConfig::default();

        group.bench_function(format!("{n_vars}x{n_time}"), |b| {
            b.iter(|| dmd(black_box(&data), black_box(&config)).unwrap())
        });
    }

    group.finish();
}

fn bench_predict(c: &mut Criterion) {
    let data = make_signal(10, 200);
    let config = DmdConfig::default();
    let result = dmd(&data, &config).unwrap();

    let mut group = c.benchmark_group("predict");

    group.bench_function("modes_100", |b| {
        b.iter(|| predict_modes(black_box(&result), black_box(100), None).unwrap())
    });

    group.bench_function("matrix_100", |b| {
        b.iter(|| predict_matrix(black_box(&result), black_box(100), None).unwrap())
    });

    group.finish();
}

fn bench_hankel(c: &mut Criterion) {
    let mut group = c.benchmark_group("hankel_dmd");

    for &n_time in &[100, 500, 1000] {
        let mut data = faer::Mat::<f64>::zeros(1, n_time);
        for j in 0..n_time {
            let t = j as f64 * 0.05;
            data[(0, j)] = t.sin() + 0.5 * (3.0 * t).cos();
        }

        let config = HankelConfig {
            delays: Some(20),
            rank: Some(5),
            dt: 1.0,
        };

        group.bench_function(format!("1x{n_time}"), |b| {
            b.iter(|| hankel_dmd(black_box(&data), black_box(&config)).unwrap())
        });
    }

    group.finish();
}

fn bench_gla(c: &mut Criterion) {
    let mut data = faer::Mat::<f64>::zeros(2, 200);
    for j in 0..200 {
        let t = j as f64 * 0.1;
        data[(0, j)] = t.sin();
        data[(1, j)] = t.cos();
    }

    let config = GlaConfig {
        eigenvalues: None,
        n_eigenvalues: 3,
        tol: 1e-6,
        max_iter: None,
    };

    c.bench_function("gla_2x200_3eig", |b| {
        b.iter(|| gla(black_box(&data), black_box(&config)).unwrap())
    });
}

fn bench_mesochronic(c: &mut Criterion) {
    let map = StandardMap { epsilon: 0.12 };
    let obs = Observable::SinPi;

    c.bench_function("mesochronic_10x10_1000iter", |b| {
        b.iter(|| {
            mesochronic_compute(
                black_box(&map),
                (0.0, 1.0),
                (0.0, 1.0),
                black_box(10),
                black_box(&obs),
                0.1,
                black_box(1000),
            )
            .unwrap()
        })
    });
}

/// Wavelet filtering at the record length of the reference's Lorenz example
/// (240,001 samples), with its 1,201-tap kernel and an EEG-like 16,001-tap one.
/// `FFT_COST_RATIO` in `wavelet.rs` is calibrated from the direct/FFT pairs,
/// run with `RAYON_NUM_THREADS=1` so both sides are measured in total work.
fn bench_wavelet(c: &mut Criterion) {
    let n = 240_001;
    let dt = 0.2;
    let mut data = faer::Mat::<f64>::zeros(1, n);
    for j in 0..n {
        let t = j as f64 * dt;
        data[(0, j)] = (4.03 * t).sin() + 0.5 * (2.72 * t + 1.0).cos() + 0.2 * (0.31 * t).sin();
    }
    let signal: Vec<f64> = (0..n).map(|j| data[(0, j)]).collect();

    let mut group = c.benchmark_group("wavelet");
    group.sample_size(10);

    for &(taps, half_window) in &[(1201, 120.0), (16001, 1600.0)] {
        for (name, method) in [("direct", ConvMethod::Direct), ("fft", ConvMethod::Fft)] {
            let config = WaveletConfig {
                dt,
                half_window: Some(half_window),
                method,
                ..WaveletConfig::new(0.1)
            };
            group.bench_function(format!("filter_240k_{taps}taps_{name}"), |b| {
                b.iter(|| wavelet_filter(black_box(&data), 0.64, black_box(&config)).unwrap())
            });
        }
    }

    // 32 frequencies sharing one transform of the signal (967-tap kernel).
    let freqs: Vec<f64> = (1..=32).map(|j| j as f64 * 0.03).collect();
    let config = WaveletConfig {
        dt,
        ..WaveletConfig::new(0.01)
    };
    group.bench_function("scalogram_240k_32freqs", |b| {
        b.iter(|| wavelet_scalogram(black_box(&signal), black_box(&freqs), &config).unwrap())
    });

    // Koopman Wavelet Modes: three observables, eight bands.
    let mut three = faer::Mat::<f64>::zeros(3, n);
    for j in 0..n {
        let t = j as f64 * dt;
        three[(0, j)] = data[(0, j)];
        three[(1, j)] = (4.03 * t + 0.7).sin() + 0.3 * (1.3 * t).cos();
        three[(2, j)] = 0.6 * (2.72 * t).cos() - 0.4 * (0.31 * t + 0.2).sin();
    }
    let bands: Vec<f64> = (1..=8).map(|j| j as f64 * 0.1).collect();
    for (name, dual) in [
        ("kwm_3x240k_8bands", false),
        ("kwm_3x240k_8bands_dual", true),
    ] {
        let kwm_config = KwmConfig {
            dual,
            ..KwmConfig::new(config.clone())
        };
        group.bench_function(name, |b| {
            b.iter(|| kwm(black_box(&three), black_box(&bands), &kwm_config).unwrap())
        });
    }

    // Reconstruction from a tiling bank is one real filter per row, whatever
    // the number of bands.
    let bank = wavelet_filter_bank(33, WaveletKernel::BSpline, dt).unwrap();
    group.bench_function("reconstruct_240k_33band_bank", |b| {
        b.iter(|| wavelet_reconstruct(black_box(&data), &bank, None).unwrap())
    });

    group.finish();
}

/// Initial condition–frequency analysis: a section of a Lorenz trajectory
/// against frequency, and a grid of initial conditions of the standard map.
fn bench_iconfa(c: &mut Criterion) {
    let dt = 0.02;
    let flow = LorenzFlow {
        dt,
        ..LorenzFlow::default()
    };
    let mut start = vec![1.0, 1.0, 1.0];
    for _ in 0..5000 {
        start = flow.step(&start);
    }
    let states = generate_trajectory(&start, &flow, 60_000);
    let x: Vec<f64> = (0..states.ncols()).map(|k| states[(0, k)]).collect();
    let section = Section {
        coordinate: 2,
        level: 27.0,
        direction: CrossingDirection::Decreasing,
    };
    let freqs: Vec<f64> = (0..32).map(|j| 0.25 + 0.02 * j as f64).collect();
    let config = WaveletConfig {
        dt,
        ..WaveletConfig::new(0.0564)
    };

    let mut group = c.benchmark_group("iconfa");
    group.sample_size(10);

    group.bench_function("lorenz_trajectory_60k", |b| {
        b.iter(|| generate_trajectory(black_box(&start), &flow, 60_000))
    });
    group.bench_function("section_60k_32freqs", |b| {
        b.iter(|| {
            iconfa_section(black_box(&states), black_box(&x), &section, &freqs, &config).unwrap()
        })
    });

    let map = StandardMap { epsilon: 0.12 };
    let grid_config = WaveletConfig::new(0.01);
    group.bench_function("grid_64x64", |b| {
        b.iter(|| {
            iconfa_grid(
                black_box(&map),
                (0.0, 1.0),
                (0.0, 1.0),
                black_box(64),
                &Observable::Sin2Pi,
                1.0 / 3.0,
                &grid_config,
            )
            .unwrap()
        })
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_dmd,
    bench_predict,
    bench_hankel,
    bench_gla,
    bench_mesochronic,
    bench_wavelet,
    bench_iconfa
);
criterion_main!(benches);
