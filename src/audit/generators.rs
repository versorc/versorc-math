//! Deterministic sample generators for auditing `Cl3Rotor` across $S^2$,
//! the antiparallel polar boundary, and long composition chains.

use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};

/// Deterministic Fibonacci lattice on $S^2$ of `n` unit vectors.
pub fn fibonacci_sphere(n: usize) -> Vec<[f64; 3]> {
    let golden_angle = core::f64::consts::PI * (3.0 - 5.0f64.sqrt());
    let mut pts = Vec::with_capacity(n);
    let denom = n as f64;
    for i in 0..n {
        let y = 1.0 - (2.0 * (i as f64) + 1.0) / denom;
        let r = (1.0 - y * y).max(0.0).sqrt();
        let theta = golden_angle * (i as f64);
        let (s, c) = theta.sin_cos();
        pts.push([c * r, y, s * r]);
    }
    pts
}

/// Logarithmic polar sweep approaching the antiparallel singularity $\hat{\mathbf{u}} \to -\mathbf{e}_3$:
/// $\theta = \pi - 10^{-k}$ for $k \in \{1..16\}$, across multiple azimuths, plus exact poles.
pub fn polar_log_sweep() -> Vec<[f64; 3]> {
    let mut pts = Vec::with_capacity(16 * 5 + 2);
    pts.push([0.0, 0.0, 1.0]);
    pts.push([0.0, 0.0, -1.0]);

    let azimuths = [
        0.0,
        core::f64::consts::FRAC_PI_4,
        core::f64::consts::FRAC_PI_2,
        2.3,
        core::f64::consts::PI,
    ];
    for k in 1..=16 {
        let eps = 10.0f64.powi(-k);
        // sin(pi - eps) = sin(eps), cos(pi - eps) = -cos(eps)
        let sin_t = eps.sin();
        let cos_t = -eps.cos();
        for &phi in &azimuths {
            let (sp, cp) = phi.sin_cos();
            pts.push([sin_t * cp, sin_t * sp, cos_t]);
        }
    }
    pts
}

/// Generates `count` deterministic unit vectors on $S^2$ using `ChaCha8Rng` with a fixed seed.
pub fn chacha_unit_vectors(seed: u64, count: usize) -> Vec<[f64; 3]> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut next_f64_unit = || -> f64 {
        // Uniform in [-1, 1) using 53 bits of precision
        let bits = rng.next_u64() >> 11;
        let u = (bits as f64) * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    };

    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let x = next_f64_unit();
        let y = next_f64_unit();
        let z = next_f64_unit();
        let n2 = x * x + y * y + z * z;
        if n2 > 1e-6 && n2 <= 1.0 {
            let inv = 1.0 / n2.sqrt();
            out.push([x * inv, y * inv, z * inv]);
        }
    }
    out
}
