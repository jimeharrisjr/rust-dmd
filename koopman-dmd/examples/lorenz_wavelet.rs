//! Wavelet analysis of the Lorenz attractor: where on the attractor, and at
//! which initial conditions on a section, particular frequencies are expressed.
//!
//! The Lorenz flow is mixing, so no frequency has an eigenfunction and the
//! power spectrum of `x` shows nothing at the frequencies of the unstable
//! periodic orbits. Filtering onto a narrow band around such a frequency
//! nevertheless gives a function on the attractor that is large near the
//! orbit (Mezić 2026, arXiv:2612.16325, Figures 3 and 4).
//!
//! Run with
//!
//! ```text
//! cargo run --release --example lorenz_wavelet
//! ```
//!
//! and pass a directory to also write the results as CSV files for plotting:
//!
//! ```text
//! cargo run --release --example lorenz_wavelet -- out
//! ```

use std::fmt::Write as _;

use koopman_dmd::{
    generate_trajectory, iconfa_section, wavelet_scalogram, CrossingDirection, LorenzFlow, MapFn,
    Section, WaveletConfig, WaveletKernel,
};

/// Periods of the two shortest unstable periodic orbits: one turn around each
/// lobe (LR), and two turns around one lobe then one around the other (LLR).
const PERIOD_LR: f64 = 1.558652210716;
const PERIOD_LLR: f64 = 2.30590726394;
/// A point on the LR orbit, as printed in the paper.
const ON_LR: [f64; 3] = [9.56454905, 16.19193825, 17.00656638];

fn median(values: &[f64]) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let out_dir = std::env::args().nth(1);

    // ------------------------------------------------------------------
    // A long trajectory, sampled every 0.02 time units.
    // ------------------------------------------------------------------
    let dt = 0.02;
    let n = 300_001;
    let flow = LorenzFlow {
        dt,
        ..LorenzFlow::default()
    };
    let mut start = vec![1.0, 1.0, 1.0];
    for _ in 0..5000 {
        start = flow.step(&start); // discard the approach to the attractor
    }
    let states = generate_trajectory(&start, &flow, n - 1);
    let x: Vec<f64> = (0..n).map(|k| states[(0, k)]).collect();
    println!(
        "Lorenz trajectory: {n} states over {} time units",
        (n - 1) as f64 * dt
    );

    // The LR orbit itself, to compare with.
    let around = LorenzFlow {
        dt: PERIOD_LR / 2000.0,
        ..LorenzFlow::default()
    };
    let orbit = generate_trajectory(&ON_LR, &around, 2000);
    let closure = (0..3)
        .map(|r| (orbit[(r, 2000)] - orbit[(r, 0)]).powi(2))
        .sum::<f64>()
        .sqrt();
    println!("Shortest periodic orbit: period {PERIOD_LR}, closes to {closure:.1e}");

    // ------------------------------------------------------------------
    // 1. Response along the attractor.
    // ------------------------------------------------------------------
    // Filter x at the frequencies of the two orbits. Every tenth coefficient
    // is kept; each belongs to the state at `sample_index`.
    let freqs = [1.0 / PERIOD_LR, 1.0 / PERIOD_LLR];
    let kernel = WaveletKernel::Gabor;
    let config = WaveletConfig {
        kernel,
        dt,
        half_window: Some(120.0),
        stride: 10,
        ..WaveletConfig::new(kernel.bandwidth_from_hwhm(0.125))
    };
    let along = wavelet_scalogram(&x, &freqs, &config).unwrap();
    let distance: Vec<f64> = (0..along.n_out)
        .map(|c| {
            let k = along.sample_index(c);
            (0..orbit.ncols())
                .map(|p| {
                    (0..3)
                        .map(|r| (states[(r, k)] - orbit[(r, p)]).powi(2))
                        .sum::<f64>()
                })
                .fold(f64::INFINITY, f64::min)
                .sqrt()
        })
        .collect();
    let top_percent = |row: &[koopman_dmd::C64]| -> f64 {
        let mut order: Vec<usize> = (0..row.len()).collect();
        order.sort_by(|&a, &b| row[b].norm().partial_cmp(&row[a].norm()).unwrap());
        let chosen: Vec<f64> = order[..row.len() / 100]
            .iter()
            .map(|&c| distance[c])
            .collect();
        median(&chosen)
    };
    println!("\n1. Response along the attractor ({} states)", along.n_out);
    println!("   Median distance from the LR orbit");
    println!(
        "     all states                          {:.2}",
        median(&distance)
    );
    println!(
        "     strongest 1% at the LR frequency    {:.2}",
        top_percent(&along.coefficients[0])
    );
    println!(
        "     strongest 1% at the LLR frequency   {:.2}",
        top_percent(&along.coefficients[1])
    );

    // ------------------------------------------------------------------
    // 2. Initial conditions on a section, against frequency.
    // ------------------------------------------------------------------
    // Downward crossings of the plane z = 27.
    let section = Section {
        coordinate: 2,
        level: 27.0,
        direction: CrossingDirection::Decreasing,
    };
    let scan: Vec<f64> = (0..301).map(|j| 0.25 + 0.002 * j as f64).collect();
    let config = WaveletConfig {
        dt,
        ..WaveletConfig::new(0.0564)
    };
    let result = iconfa_section(&states, &x, &section, &scan, &config).unwrap();

    // Keep the lobe x > 0 and order its points by x.
    let mut order: Vec<usize> = (0..result.n_points)
        .filter(|&i| result.states[(0, i)] > 0.0)
        .collect();
    order.sort_by(|&a, &b| {
        result.states[(0, a)]
            .partial_cmp(&result.states[(0, b)])
            .unwrap()
    });
    let n_points = order.len();
    let magnitude = result.magnitudes();
    println!(
        "\n2. Section z = 27, crossed downward with x > 0: {n_points} initial conditions, {} frequencies",
        scan.len()
    );

    // Strongest response.
    let (mut best, mut best_j, mut best_q) = (0.0, 0, 0);
    for (j, row) in magnitude.iter().enumerate() {
        for (q, &i) in order.iter().enumerate() {
            if row[i] > best {
                (best, best_j, best_q) = (row[i], j, q);
            }
        }
    }
    // Where the LR orbit crosses the same section.
    let mut orbit_x = f64::NAN;
    for p in 0..orbit.ncols() - 1 {
        let (z0, z1) = (orbit[(2, p)], orbit[(2, p + 1)]);
        if z0 > 27.0 && z1 <= 27.0 && orbit[(0, p)] > 0.0 {
            let theta = (z0 - 27.0) / (z0 - z1);
            orbit_x = (1.0 - theta) * orbit[(0, p)] + theta * orbit[(0, p + 1)];
        }
    }
    let orbit_q = order
        .iter()
        .filter(|&&i| result.states[(0, i)] < orbit_x)
        .count();
    let label = |q: usize| (q as f64 + 0.5) / n_points as f64;
    println!(
        "   Strongest response |φ| = {best:.3} at frequency {:.3}, x = {:.3} (q = {:.3})",
        scan[best_j],
        result.states[(0, order[best_q])],
        label(best_q)
    );
    println!(
        "   The LR orbit has frequency   {:.3}  and crosses at x = {orbit_x:.3} (q = {:.3})",
        freqs[0],
        label(orbit_q)
    );

    // A coarse picture: frequency upward, initial condition across. Each
    // character is the mean of |φ| over a block of neighbouring initial
    // conditions and frequencies.
    let (columns, rows) = (72, 20);
    let mut cells = vec![vec![0.0; columns]; rows];
    for (r, cell_row) in cells.iter_mut().enumerate() {
        let (j_lo, j_hi) = (r * scan.len() / rows, (r + 1) * scan.len() / rows);
        for (c, cell) in cell_row.iter_mut().enumerate() {
            let (q_lo, q_hi) = (c * n_points / columns, (c + 1) * n_points / columns);
            let mut sum = 0.0;
            for row in &magnitude[j_lo..j_hi] {
                sum += order[q_lo..q_hi].iter().map(|&i| row[i]).sum::<f64>();
            }
            *cell = sum / ((j_hi - j_lo) * (q_hi - q_lo)) as f64;
        }
    }
    let brightest = cells.iter().flatten().fold(0.0, |a: f64, &b| a.max(b));
    let shades: Vec<char> = " .:-=+*#%@".chars().collect();
    println!("\n   Mean |φ| over initial condition (across, by increasing x) and frequency (up)");
    for (r, cell_row) in cells.iter().enumerate().rev() {
        let line: String = cell_row
            .iter()
            .map(|&v| shades[(v / brightest * (shades.len() - 1) as f64).round() as usize])
            .collect();
        let mid = (r * scan.len() / rows + (r + 1) * scan.len() / rows) / 2;
        println!("   {:.2} |{line}|", scan[mid]);
    }
    println!(
        "        {}^ LR orbit",
        " ".repeat(orbit_q * columns / n_points)
    );

    // ------------------------------------------------------------------
    // Optional output for plotting.
    // ------------------------------------------------------------------
    if let Some(dir) = out_dir {
        std::fs::create_dir_all(&dir).expect("cannot create the output directory");

        // One row per state: where it is, and the response at each frequency.
        let mut text = String::from("x,y,z,magnitude_lr,magnitude_llr\n");
        for c in 0..along.n_out {
            let k = along.sample_index(c);
            writeln!(
                text,
                "{:.6},{:.6},{:.6},{:.6},{:.6}",
                states[(0, k)],
                states[(1, k)],
                states[(2, k)],
                along.coefficients[0][c].norm(),
                along.coefficients[1][c].norm()
            )
            .unwrap();
        }
        let path = format!("{dir}/lorenz_attractor.csv");
        std::fs::write(&path, text).expect("cannot write the attractor file");
        println!("\nWrote {path}");

        // One row per frequency, one column per initial condition; the header
        // holds the x coordinate of each initial condition.
        let mut text = String::from("frequency");
        for &i in &order {
            write!(text, ",{:.6}", result.states[(0, i)]).unwrap();
        }
        text.push('\n');
        for (j, row) in magnitude.iter().enumerate() {
            write!(text, "{:.3}", scan[j]).unwrap();
            for &i in &order {
                write!(text, ",{:.6}", row[i]).unwrap();
            }
            text.push('\n');
        }
        let path = format!("{dir}/lorenz_section.csv");
        std::fs::write(&path, text).expect("cannot write the section file");
        println!("Wrote {path}");
    }
}
