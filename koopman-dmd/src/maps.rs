use std::f64::consts::PI;

use faer::Mat;

/// Trait for dynamical system maps.
///
/// A map takes a state vector and returns the next state.
pub trait MapFn: Send + Sync {
    /// Apply one iteration of the map.
    fn step(&self, state: &[f64]) -> Vec<f64>;

    /// State space dimension.
    fn dim(&self) -> usize;

    /// Map name.
    fn name(&self) -> &str;

    /// Apply one iteration of the inverse map: the state that [`step`](Self::step)
    /// sends to `state`.
    ///
    /// Returns `None` if the map has no inverse, which is the default. Needed
    /// by analyses that look both ways in time from an initial condition, such
    /// as [`iconfa_map`](crate::iconfa_map).
    ///
    /// Having an inverse does not make long backward orbits usable. A
    /// dissipative system contracts forward in time and so expands backward:
    /// rounding errors grow until the backward orbit leaves the attractor,
    /// typically within a few dozen iterations (Hénon) or a few time units
    /// (Lorenz).
    fn step_back(&self, _state: &[f64]) -> Option<Vec<f64>> {
        None
    }
}

/// Chirikov standard map (2D, symplectic/area-preserving).
///
/// y' = (y + ε sin(2πx)) mod 1
/// x' = (x + y') mod 1
#[derive(Debug, Clone)]
pub struct StandardMap {
    pub epsilon: f64,
}

impl Default for StandardMap {
    fn default() -> Self {
        Self { epsilon: 0.12 }
    }
}

impl MapFn for StandardMap {
    fn step(&self, state: &[f64]) -> Vec<f64> {
        let x = state[0];
        let y = state[1];
        let y_new = (y + self.epsilon * (2.0 * PI * x).sin()).rem_euclid(1.0);
        let x_new = (x + y_new).rem_euclid(1.0);
        vec![x_new, y_new]
    }
    fn dim(&self) -> usize {
        2
    }
    fn name(&self) -> &str {
        "standard_map"
    }
    fn step_back(&self, state: &[f64]) -> Option<Vec<f64>> {
        let x = (state[0] - state[1]).rem_euclid(1.0);
        let y = (state[1] - self.epsilon * (2.0 * PI * x).sin()).rem_euclid(1.0);
        Some(vec![x, y])
    }
}

/// Froeschlé map (4D, symplectic) — two coupled standard maps.
///
/// y1' = (y1 + ε1 sin(2πx1) + η sin(2π(x1+x2))) mod 1
/// x1' = (x1 + y1') mod 1
/// y2' = (y2 + ε2 sin(2πx2) + η sin(2π(x1+x2))) mod 1
/// x2' = (x2 + y2') mod 1
#[derive(Debug, Clone)]
pub struct FroeschleMap {
    pub epsilon1: f64,
    pub epsilon2: f64,
    pub eta: f64,
}

impl Default for FroeschleMap {
    fn default() -> Self {
        Self {
            epsilon1: 0.02,
            epsilon2: 0.02,
            eta: 0.01,
        }
    }
}

impl MapFn for FroeschleMap {
    fn step(&self, state: &[f64]) -> Vec<f64> {
        let (x1, y1, x2, y2) = (state[0], state[1], state[2], state[3]);
        let coupling = self.eta * (2.0 * PI * x1 + 2.0 * PI * x2).sin();

        let y1_new = (y1 + self.epsilon1 * (2.0 * PI * x1).sin() + coupling).rem_euclid(1.0);
        let x1_new = (x1 + y1_new).rem_euclid(1.0);
        let y2_new = (y2 + self.epsilon2 * (2.0 * PI * x2).sin() + coupling).rem_euclid(1.0);
        let x2_new = (x2 + y2_new).rem_euclid(1.0);

        vec![x1_new, y1_new, x2_new, y2_new]
    }
    fn dim(&self) -> usize {
        4
    }
    fn name(&self) -> &str {
        "froeschle_map"
    }
    fn step_back(&self, state: &[f64]) -> Option<Vec<f64>> {
        let x1 = (state[0] - state[1]).rem_euclid(1.0);
        let x2 = (state[2] - state[3]).rem_euclid(1.0);
        let coupling = self.eta * (2.0 * PI * x1 + 2.0 * PI * x2).sin();
        let y1 = (state[1] - self.epsilon1 * (2.0 * PI * x1).sin() - coupling).rem_euclid(1.0);
        let y2 = (state[3] - self.epsilon2 * (2.0 * PI * x2).sin() - coupling).rem_euclid(1.0);
        Some(vec![x1, y1, x2, y2])
    }
}

/// Extended standard map (3D, action-action-angle).
///
/// x' = (x + ε sin(2πz) + δ sin(2πy)) mod 1
/// y' = (y + ε sin(2πz)) mod 1
/// z' = (z + x') mod 1
#[derive(Debug, Clone)]
pub struct ExtendedStandardMap {
    pub epsilon: f64,
    pub delta: f64,
}

impl Default for ExtendedStandardMap {
    fn default() -> Self {
        Self {
            epsilon: 0.01,
            delta: 0.001,
        }
    }
}

impl MapFn for ExtendedStandardMap {
    fn step(&self, state: &[f64]) -> Vec<f64> {
        let (x, y, z) = (state[0], state[1], state[2]);
        let x_new = (x + self.epsilon * (2.0 * PI * z).sin() + self.delta * (2.0 * PI * y).sin())
            .rem_euclid(1.0);
        let y_new = (y + self.epsilon * (2.0 * PI * z).sin()).rem_euclid(1.0);
        let z_new = (z + x_new).rem_euclid(1.0);
        vec![x_new, y_new, z_new]
    }
    fn dim(&self) -> usize {
        3
    }
    fn name(&self) -> &str {
        "extended_standard_map"
    }
    fn step_back(&self, state: &[f64]) -> Option<Vec<f64>> {
        let z = (state[2] - state[0]).rem_euclid(1.0);
        let kick = self.epsilon * (2.0 * PI * z).sin();
        let y = (state[1] - kick).rem_euclid(1.0);
        let x = (state[0] - kick - self.delta * (2.0 * PI * y).sin()).rem_euclid(1.0);
        Some(vec![x, y, z])
    }
}

/// Hénon map (2D, dissipative).
///
/// x' = 1 - a·x² + y
/// y' = b·x
#[derive(Debug, Clone)]
pub struct HenonMap {
    pub a: f64,
    pub b: f64,
}

impl Default for HenonMap {
    fn default() -> Self {
        Self { a: 1.4, b: 0.3 }
    }
}

impl MapFn for HenonMap {
    fn step(&self, state: &[f64]) -> Vec<f64> {
        let x = state[0];
        let y = state[1];
        vec![1.0 - self.a * x * x + y, self.b * x]
    }
    fn dim(&self) -> usize {
        2
    }
    fn name(&self) -> &str {
        "henon_map"
    }
    /// `None` when `b` is zero, where the map collapses the plane onto a line.
    fn step_back(&self, state: &[f64]) -> Option<Vec<f64>> {
        if self.b == 0.0 {
            return None;
        }
        let x = state[1] / self.b;
        Some(vec![x, state[0] - 1.0 + self.a * x * x])
    }
}

/// Logistic map (1D, dissipative).
///
/// x' = r·x·(1-x)
///
/// Two states map to each one, so there is no inverse and
/// [`step_back`](MapFn::step_back) returns `None`.
#[derive(Debug, Clone)]
pub struct LogisticMap {
    pub r: f64,
}

impl Default for LogisticMap {
    fn default() -> Self {
        Self { r: 3.9 }
    }
}

impl MapFn for LogisticMap {
    fn step(&self, state: &[f64]) -> Vec<f64> {
        let x = state[0];
        vec![self.r * x * (1.0 - x)]
    }
    fn dim(&self) -> usize {
        1
    }
    fn name(&self) -> &str {
        "logistic_map"
    }
}

/// Boxed closure for the optional inverse of a [`ClosureMap`].
type InverseFn = Box<dyn Fn(&[f64]) -> Vec<f64> + Send + Sync>;

/// A wrapper that turns a closure into a MapFn.
pub struct ClosureMap<F: Fn(&[f64]) -> Vec<f64> + Send + Sync> {
    func: F,
    inverse: Option<InverseFn>,
    dim: usize,
    name: String,
}

impl<F: Fn(&[f64]) -> Vec<f64> + Send + Sync> ClosureMap<F> {
    pub fn new(func: F, dim: usize, name: impl Into<String>) -> Self {
        Self {
            func,
            inverse: None,
            dim,
            name: name.into(),
        }
    }

    /// Supply the inverse map, which [`step_back`](MapFn::step_back) then uses.
    ///
    /// ```
    /// use koopman_dmd::{ClosureMap, MapFn};
    ///
    /// // A rotation of the circle by a quarter turn, and its inverse.
    /// let map = ClosureMap::new(|s: &[f64]| vec![(s[0] + 0.25).rem_euclid(1.0)], 1, "rotation")
    ///     .with_inverse(|s: &[f64]| vec![(s[0] - 0.25).rem_euclid(1.0)]);
    /// assert_eq!(map.step_back(&map.step(&[0.5])), Some(vec![0.5]));
    /// ```
    pub fn with_inverse(
        mut self,
        inverse: impl Fn(&[f64]) -> Vec<f64> + Send + Sync + 'static,
    ) -> Self {
        self.inverse = Some(Box::new(inverse));
        self
    }
}

impl<F: Fn(&[f64]) -> Vec<f64> + Send + Sync> MapFn for ClosureMap<F> {
    fn step(&self, state: &[f64]) -> Vec<f64> {
        (self.func)(state)
    }
    fn dim(&self) -> usize {
        self.dim
    }
    fn name(&self) -> &str {
        &self.name
    }
    fn step_back(&self, state: &[f64]) -> Option<Vec<f64>> {
        self.inverse.as_ref().map(|inverse| inverse(state))
    }
}

/// A continuous-time system `dx/dt = f(x)` sampled every `dt`, as a map.
///
/// One [`step`](MapFn::step) advances the state by `dt` using `substeps`
/// classical fourth-order Runge–Kutta steps of length `dt / substeps`.
/// [`step_back`](MapFn::step_back) integrates the same distance backward in
/// time. The two are inverse to each other up to the integration error, which
/// falls as the fourth power of the step length.
///
/// The vector field is a closure that reads the state and writes its time
/// derivative into the second argument:
///
/// ```
/// use koopman_dmd::{generate_trajectory, Rk4Flow};
///
/// // A pendulum: angle and angular velocity.
/// let pendulum = Rk4Flow::new(
///     |s: &[f64], ds: &mut [f64]| {
///         ds[0] = s[1];
///         ds[1] = -s[0].sin();
///     },
///     2,    // dimension
///     0.05, // time between samples
///     4,    // Runge–Kutta steps per sample
///     "pendulum",
/// );
/// let trajectory = generate_trajectory(&[1.0, 0.0], &pendulum, 400);
/// assert_eq!((trajectory.nrows(), trajectory.ncols()), (2, 401));
///
/// // Energy is conserved along the trajectory.
/// let energy = |k: usize| 0.5 * trajectory[(1, k)].powi(2) - trajectory[(0, k)].cos();
/// assert!((energy(400) - energy(0)).abs() < 1e-8);
/// ```
pub struct Rk4Flow<F: Fn(&[f64], &mut [f64]) + Send + Sync> {
    field: F,
    dim: usize,
    /// Time between samples: one `step` advances the state by this much.
    pub dt: f64,
    /// Runge–Kutta steps per sample. Zero is treated as one.
    pub substeps: usize,
    name: String,
}

impl<F: Fn(&[f64], &mut [f64]) + Send + Sync> Rk4Flow<F> {
    /// Wrap a vector field.
    ///
    /// # Arguments
    /// * `field` - Writes the time derivative of the state (first argument)
    ///   into its second argument; both have length `dim`.
    /// * `dim` - State space dimension.
    /// * `dt` - Time between samples.
    /// * `substeps` - Runge–Kutta steps per sample. More gives a more accurate
    ///   trajectory at proportionally higher cost.
    /// * `name` - Name reported by [`MapFn::name`].
    pub fn new(field: F, dim: usize, dt: f64, substeps: usize, name: impl Into<String>) -> Self {
        Self {
            field,
            dim,
            dt,
            substeps,
            name: name.into(),
        }
    }

    fn advance(&self, state: &[f64], span: f64) -> Vec<f64> {
        let n = state.len();
        let substeps = self.substeps.max(1);
        let h = span / substeps as f64;
        let mut s = state.to_vec();
        let mut probe = vec![0.0; n];
        let (mut k1, mut k2, mut k3, mut k4) =
            (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        for _ in 0..substeps {
            (self.field)(&s, &mut k1);
            for i in 0..n {
                probe[i] = s[i] + 0.5 * h * k1[i];
            }
            (self.field)(&probe, &mut k2);
            for i in 0..n {
                probe[i] = s[i] + 0.5 * h * k2[i];
            }
            (self.field)(&probe, &mut k3);
            for i in 0..n {
                probe[i] = s[i] + h * k3[i];
            }
            (self.field)(&probe, &mut k4);
            for i in 0..n {
                s[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            }
        }
        s
    }
}

impl<F: Fn(&[f64], &mut [f64]) + Send + Sync> MapFn for Rk4Flow<F> {
    fn step(&self, state: &[f64]) -> Vec<f64> {
        self.advance(state, self.dt)
    }
    fn dim(&self) -> usize {
        self.dim
    }
    fn name(&self) -> &str {
        &self.name
    }
    fn step_back(&self, state: &[f64]) -> Option<Vec<f64>> {
        Some(self.advance(state, -self.dt))
    }
}

/// The Lorenz system sampled every `dt` (3D, dissipative, chaotic at the
/// default parameters).
///
/// dx/dt = σ·(y − x)
/// dy/dt = x·(ρ − z) − y
/// dz/dt = x·y − β·z
///
/// Integrated like [`Rk4Flow`]: `substeps` fourth-order Runge–Kutta steps per
/// sample.
///
/// ```
/// use koopman_dmd::{generate_trajectory, LorenzFlow};
///
/// let flow = LorenzFlow::default(); // σ = 10, ρ = 28, β = 8/3, dt = 0.01
/// let trajectory = generate_trajectory(&[1.0, 1.0, 1.0], &flow, 5000);
/// assert_eq!(trajectory.ncols(), 5001);
/// // The attractor is bounded.
/// assert!((0..5001).all(|k| trajectory[(2, k)].abs() < 60.0));
/// ```
///
/// [`step_back`](MapFn::step_back) integrates backward in time. Because the
/// flow contracts volume at the rate `σ + 1 + β`, backward orbits are unstable
/// and leave the attractor within a few time units; it is not a way to recover
/// a long past. Take states from a forward trajectory instead.
#[derive(Debug, Clone)]
pub struct LorenzFlow {
    pub sigma: f64,
    pub rho: f64,
    pub beta: f64,
    /// Time between samples: one `step` advances the state by this much.
    pub dt: f64,
    /// Runge–Kutta steps per sample. Zero is treated as one.
    pub substeps: usize,
}

impl Default for LorenzFlow {
    fn default() -> Self {
        Self {
            sigma: 10.0,
            rho: 28.0,
            beta: 8.0 / 3.0,
            dt: 0.01,
            substeps: 10,
        }
    }
}

impl LorenzFlow {
    /// Time derivative of the state `[x, y, z]`.
    pub fn field(&self, state: [f64; 3]) -> [f64; 3] {
        let [x, y, z] = state;
        [
            self.sigma * (y - x),
            x * (self.rho - z) - y,
            x * y - self.beta * z,
        ]
    }

    fn advance(&self, state: &[f64], span: f64) -> Vec<f64> {
        fn shifted(s: [f64; 3], h: f64, k: [f64; 3]) -> [f64; 3] {
            [s[0] + h * k[0], s[1] + h * k[1], s[2] + h * k[2]]
        }
        let substeps = self.substeps.max(1);
        let h = span / substeps as f64;
        let mut s = [state[0], state[1], state[2]];
        for _ in 0..substeps {
            let k1 = self.field(s);
            let k2 = self.field(shifted(s, 0.5 * h, k1));
            let k3 = self.field(shifted(s, 0.5 * h, k2));
            let k4 = self.field(shifted(s, h, k3));
            for i in 0..3 {
                s[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            }
        }
        s.to_vec()
    }
}

impl MapFn for LorenzFlow {
    fn step(&self, state: &[f64]) -> Vec<f64> {
        self.advance(state, self.dt)
    }
    fn dim(&self) -> usize {
        3
    }
    fn name(&self) -> &str {
        "lorenz_flow"
    }
    fn step_back(&self, state: &[f64]) -> Option<Vec<f64>> {
        Some(self.advance(state, -self.dt))
    }
}

/// Generate a trajectory by iterating a map from an initial condition.
///
/// Returns a matrix (n_dim × n_iter+1) where column 0 is the initial condition.
pub fn generate_trajectory(initial_condition: &[f64], map: &dyn MapFn, n_iter: usize) -> Mat<f64> {
    let n_dim = initial_condition.len();
    let mut traj = Mat::<f64>::zeros(n_dim, n_iter + 1);

    // Store initial condition
    for i in 0..n_dim {
        traj[(i, 0)] = initial_condition[i];
    }

    let mut state = initial_condition.to_vec();
    for k in 1..=n_iter {
        state = map.step(&state);
        for i in 0..n_dim {
            traj[(i, k)] = state[i];
        }
    }

    traj
}

/// Generate a 2D grid of initial conditions.
///
/// Returns (x_coords, y_coords) vectors.
pub fn generate_phase_grid(
    x_range: (f64, f64),
    y_range: (f64, f64),
    resolution: usize,
) -> (Vec<f64>, Vec<f64>) {
    let x_coords: Vec<f64> = (0..resolution)
        .map(|i| x_range.0 + (x_range.1 - x_range.0) * i as f64 / (resolution - 1) as f64)
        .collect();
    let y_coords: Vec<f64> = (0..resolution)
        .map(|i| y_range.0 + (y_range.1 - y_range.0) * i as f64 / (resolution - 1) as f64)
        .collect();
    (x_coords, y_coords)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_near(a: f64, b: f64, eps: f64) {
        assert!(
            (a - b).abs() < eps,
            "expected {a} ≈ {b} (diff = {})",
            (a - b).abs()
        );
    }

    #[test]
    fn test_standard_map_integrable() {
        // With epsilon=0, orbits lie on lines of constant y
        let map = StandardMap { epsilon: 0.0 };
        let state = vec![0.3, 0.2];
        let next = map.step(&state);
        assert_near(next[1], 0.2, 1e-12); // y unchanged
        assert_near(next[0], 0.5, 1e-12); // x = 0.3 + 0.2 = 0.5
    }

    #[test]
    fn test_standard_map_modular() {
        let map = StandardMap { epsilon: 0.12 };
        let state = vec![0.9, 0.9];
        let next = map.step(&state);
        assert!(next[0] >= 0.0 && next[0] < 1.0);
        assert!(next[1] >= 0.0 && next[1] < 1.0);
    }

    #[test]
    fn test_henon_map_fixed_point() {
        // The Henon map with a=0, b=0 has fixed point at (1, 0)
        let map = HenonMap { a: 0.0, b: 0.0 };
        let state = vec![0.5, 0.0];
        let next = map.step(&state);
        assert_near(next[0], 1.0, 1e-12); // 1 - 0 + 0 = 1
        assert_near(next[1], 0.0, 1e-12);
    }

    #[test]
    fn test_logistic_map_fixed_point() {
        // r=2 has fixed point at x=0.5
        let map = LogisticMap { r: 2.0 };
        let state = vec![0.5];
        let next = map.step(&state);
        assert_near(next[0], 0.5, 1e-12); // 2*0.5*0.5 = 0.5
    }

    #[test]
    fn test_logistic_map_chaos() {
        let map = LogisticMap { r: 4.0 };
        let state = vec![0.1];
        let next = map.step(&state);
        assert_near(next[0], 0.36, 1e-12); // 4*0.1*0.9 = 0.36
    }

    #[test]
    fn test_froeschle_map_uncoupled() {
        // With eta=0, subsystems are independent
        let map = FroeschleMap {
            epsilon1: 0.0,
            epsilon2: 0.0,
            eta: 0.0,
        };
        let state = vec![0.3, 0.2, 0.5, 0.1];
        let next = map.step(&state);
        // Subsystem 1: x1'=0.3+0.2=0.5, y1'=0.2
        assert_near(next[0], 0.5, 1e-12);
        assert_near(next[1], 0.2, 1e-12);
        // Subsystem 2: x2'=0.5+0.1=0.6, y2'=0.1
        assert_near(next[2], 0.6, 1e-12);
        assert_near(next[3], 0.1, 1e-12);
    }

    #[test]
    fn test_extended_standard_map() {
        let map = ExtendedStandardMap::default();
        let state = vec![0.5, 0.3, 0.2];
        let next = map.step(&state);
        assert_eq!(next.len(), 3);
        // All coordinates should be in [0, 1)
        for &v in &next {
            assert!(v >= 0.0 && v < 1.0);
        }
    }

    #[test]
    fn test_generate_trajectory() {
        let map = StandardMap { epsilon: 0.12 };
        let traj = generate_trajectory(&[0.5, 0.3], &map, 100);
        assert_eq!(traj.nrows(), 2);
        assert_eq!(traj.ncols(), 101); // initial + 100 steps
        assert_near(traj[(0, 0)], 0.5, 1e-12);
        assert_near(traj[(1, 0)], 0.3, 1e-12);
    }

    #[test]
    fn test_generate_phase_grid() {
        let (x, y) = generate_phase_grid((0.0, 1.0), (0.0, 1.0), 10);
        assert_eq!(x.len(), 10);
        assert_eq!(y.len(), 10);
        assert_near(x[0], 0.0, 1e-12);
        assert_near(x[9], 1.0, 1e-12);
    }

    #[test]
    fn test_closure_map() {
        let map = ClosureMap::new(|state: &[f64]| vec![state[0] * 2.0], 1, "doubling");
        assert_eq!(map.dim(), 1);
        assert_eq!(map.name(), "doubling");
        let next = map.step(&[0.25]);
        assert_near(next[0], 0.5, 1e-12);
        // No inverse unless one is supplied.
        assert!(map.step_back(&[0.5]).is_none());
        let map = map.with_inverse(|state: &[f64]| vec![state[0] / 2.0]);
        assert_near(map.step_back(&[0.5]).unwrap()[0], 0.25, 1e-15);
    }

    /// Deterministic pseudo-random values in [0, 1).
    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Largest coordinate difference; on the unit torus when `periodic`.
    fn distance(a: &[f64], b: &[f64], periodic: bool) -> f64 {
        a.iter()
            .zip(b)
            .map(|(&u, &v)| {
                let d = (u - v).abs();
                if periodic {
                    d.min(1.0 - d)
                } else {
                    d
                }
            })
            .fold(0.0, f64::max)
    }

    #[test]
    fn test_step_back_inverts_step() {
        let torus_maps: [Box<dyn MapFn>; 5] = [
            Box::new(StandardMap { epsilon: 0.12 }),
            Box::new(StandardMap { epsilon: 0.97 }),
            Box::new(FroeschleMap::default()),
            Box::new(FroeschleMap {
                epsilon1: 0.3,
                epsilon2: 0.2,
                eta: 0.15,
            }),
            Box::new(ExtendedStandardMap {
                epsilon: 0.2,
                delta: 0.1,
            }),
        ];
        let mut seed = 5;
        let mut worst: f64 = 0.0;
        for map in &torus_maps {
            for _ in 0..500 {
                let state: Vec<f64> = (0..map.dim()).map(|_| lcg(&mut seed)).collect();
                // Both orders: the inverse on the left and on the right.
                let there_and_back = map.step_back(&map.step(&state)).unwrap();
                let back_and_there = map.step(&map.step_back(&state).unwrap());
                assert_eq!(there_and_back.len(), map.dim());
                worst = worst
                    .max(distance(&there_and_back, &state, true))
                    .max(distance(&back_and_there, &state, true));
            }
        }
        assert!(worst < 1e-12, "torus maps: {worst}");

        let henon = HenonMap::default();
        let mut worst: f64 = 0.0;
        for _ in 0..500 {
            let state = vec![3.0 * lcg(&mut seed) - 1.5, 0.8 * lcg(&mut seed) - 0.4];
            let there_and_back = henon.step_back(&henon.step(&state)).unwrap();
            let back_and_there = henon.step(&henon.step_back(&state).unwrap());
            worst = worst
                .max(distance(&there_and_back, &state, false))
                .max(distance(&back_and_there, &state, false));
        }
        assert!(worst < 1e-12, "henon: {worst}");
    }

    #[test]
    fn test_maps_without_an_inverse_say_so() {
        assert!(LogisticMap::default().step_back(&[0.3]).is_none());
        // b = 0 collapses the plane onto a line.
        assert!(HenonMap { a: 1.4, b: 0.0 }.step_back(&[0.3, 0.0]).is_none());
    }

    #[test]
    fn test_backward_orbit_retraces_forward_orbit() {
        // On a regular orbit of an area-preserving map, rounding errors grow
        // slowly and a long orbit can be retraced.
        let map = StandardMap { epsilon: 0.12 };
        let retrace = |start: [f64; 2], n: usize| {
            let mut state = start.to_vec();
            for _ in 0..n {
                state = map.step(&state);
            }
            for _ in 0..n {
                state = map.step_back(&state).unwrap();
            }
            distance(&state, &start, true)
        };
        assert!(retrace([0.3, 0.35], 1000) < 1e-10);
        // In a chaotic layer they grow exponentially, as they do forward in
        // time: a short orbit retraces, a long one does not.
        assert!(retrace([0.37, 0.21], 100) < 1e-10);
        assert!(retrace([0.37, 0.21], 1000) > 1e-6);
    }

    #[test]
    fn test_rk4_flow_matches_exact_solution() {
        // Harmonic oscillator at angular frequency 2: the exact flow is a rotation.
        let omega = 2.0;
        let flow = Rk4Flow::new(
            move |s: &[f64], ds: &mut [f64]| {
                ds[0] = s[1];
                ds[1] = -omega * omega * s[0];
            },
            2,
            0.1,
            10,
            "oscillator",
        );
        assert_eq!(flow.dim(), 2);
        assert_eq!(flow.name(), "oscillator");
        let traj = generate_trajectory(&[1.0, 0.0], &flow, 200);
        for k in [1, 50, 200] {
            let t = k as f64 * 0.1;
            assert_near(traj[(0, k)], (omega * t).cos(), 1e-6);
            assert_near(traj[(1, k)], -omega * (omega * t).sin(), 1e-6);
        }
        // Fourth order: halving the step cuts the error sixteenfold.
        let error = |substeps: usize| {
            let flow = Rk4Flow::new(
                move |s: &[f64], ds: &mut [f64]| {
                    ds[0] = s[1];
                    ds[1] = -omega * omega * s[0];
                },
                2,
                0.5,
                substeps,
                "oscillator",
            );
            (flow.step(&[1.0, 0.0])[0] - (omega * 0.5).cos()).abs()
        };
        let ratio = error(4) / error(8);
        assert!(ratio > 14.0 && ratio < 18.0, "ratio {ratio}");
        // Zero substeps is treated as one.
        assert_eq!(error(0), error(1));
    }

    #[test]
    fn test_flow_round_trip() {
        // Forward one sample and back again, from points on the attractor.
        let flow = LorenzFlow::default();
        let mut state = vec![1.0, 1.0, 1.0];
        for _ in 0..2000 {
            state = flow.step(&state);
        }
        let mut worst: f64 = 0.0;
        for _ in 0..500 {
            state = flow.step(&state);
            let back = flow.step_back(&flow.step(&state)).unwrap();
            worst = worst.max(distance(&back, &state, false));
        }
        assert!(worst < 1e-8, "lorenz round trip {worst}");

        // A conservative flow can be followed back a long way.
        let pendulum = Rk4Flow::new(
            |s: &[f64], ds: &mut [f64]| {
                ds[0] = s[1];
                ds[1] = -s[0].sin();
            },
            2,
            0.05,
            4,
            "pendulum",
        );
        let start = vec![1.0, 0.3];
        let mut state = start.clone();
        for _ in 0..2000 {
            state = pendulum.step(&state);
        }
        for _ in 0..2000 {
            state = pendulum.step_back(&state).unwrap();
        }
        assert!(distance(&state, &start, false) < 1e-8);
    }

    #[test]
    fn test_lorenz_flow_matches_generic_integrator() {
        let lorenz = LorenzFlow {
            dt: 0.02,
            substeps: 8,
            ..LorenzFlow::default()
        };
        let generic = Rk4Flow::new(
            |s: &[f64], ds: &mut [f64]| {
                ds[0] = 10.0 * (s[1] - s[0]);
                ds[1] = s[0] * (28.0 - s[2]) - s[1];
                ds[2] = s[0] * s[1] - 8.0 / 3.0 * s[2];
            },
            3,
            0.02,
            8,
            "lorenz",
        );
        assert_eq!(lorenz.dim(), 3);
        assert_eq!(lorenz.name(), "lorenz_flow");
        let (mut a, mut b) = (vec![1.0, 1.0, 1.0], vec![1.0, 1.0, 1.0]);
        for _ in 0..50 {
            a = lorenz.step(&a);
            b = generic.step(&b);
        }
        assert!(distance(&a, &b, false) < 1e-10);
        let field = lorenz.field([1.0, 2.0, 3.0]);
        assert_near(field[0], 10.0, 1e-12);
        assert_near(field[1], 23.0, 1e-12);
        assert_near(field[2], -6.0, 1e-12);
    }

    #[test]
    fn test_lorenz_shortest_periodic_orbit_closes() {
        // The orbit and period printed in Mezić (2026), Appendix E.1.1.
        let period = 1.558652210716;
        let start = vec![9.56454905, 16.19193825, 17.00656638];
        let flow = LorenzFlow {
            dt: period / 4000.0,
            substeps: 1,
            ..LorenzFlow::default()
        };
        let mut state = start.clone();
        for _ in 0..4000 {
            state = flow.step(&state);
        }
        assert!(distance(&state, &start, false) < 1e-6);
    }
}
