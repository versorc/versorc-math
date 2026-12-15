// ============================================================================
// VERSORC-MATH: ORTHOGONAL PLANAR SPINOR BANKS (Cl-RoPE GENERALIZATION)
// License: Apache-2.0
// ============================================================================

use super::VersorAction;

/// Bank of mutually orthogonal 2-versors (Planar Spinors) acting on disjoint 2D planes:
/// (x_{2i}, x_{2i+1}) |-> R_i * (x_{2i}, x_{2i+1}) * R_i~
/// Evaluates in strictly O(N) operations and exactly preserves L2 norm.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanarSpinorBank {
    pub dim: usize,
    /// Cosine of each planar rotation
    pub cos_thetas: Vec<f32>,
    /// Sine of each planar rotation
    pub sin_thetas: Vec<f32>,
}

impl PlanarSpinorBank {
    /// Constructs a planar spinor bank from an array of angles theta_i (radians) for each 2D plane.
    /// Dimension `dim` must be even (2 * num_planes).
    pub fn from_angles(angles: &[f32]) -> Self {
        let num_planes = angles.len();
        let dim = num_planes * 2;
        let mut cos_thetas = Vec::with_capacity(num_planes);
        let mut sin_thetas = Vec::with_capacity(num_planes);
        for &th in angles {
            cos_thetas.push(th.cos());
            sin_thetas.push(th.sin());
        }
        Self {
            dim,
            cos_thetas,
            sin_thetas,
        }
    }

    /// Constructs a multi-frequency Geometric Spinor Bank (RoPE geometric formulation):
    /// theta_i = position * freq_base^(-2i / dim)
    pub fn from_rope(dim: usize, position: usize, freq_base: f32) -> Self {
        assert_eq!(dim % 2, 0, "Dimension must be even for planar spinor bank");
        let num_planes = dim / 2;
        let mut angles = Vec::with_capacity(num_planes);
        for i in 0..num_planes {
            let freq = 1.0 / freq_base.powf((2 * i) as f32 / dim as f32);
            angles.push(position as f32 * freq);
        }
        Self::from_angles(&angles)
    }

    /// Constructs a YaRN-scaled Geometric Spinor Bank (Peng et al. 2023) supporting context
    /// extension (`scale_factor > 1.0`) and partial/half-RoPE (`rotary_dim <= head_dim`).
    /// Smoothly blends high-frequency planes (NTK-by-parts unchanged) with low-frequency planes
    /// (linearly interpolated by `1 / scale_factor`).
    pub fn from_rope_yarn(
        rotary_dim: usize,
        position: usize,
        freq_base: f32,
        scale_factor: f32,
        orig_max_pos: usize,
        beta_fast: f32,
        beta_slow: f32,
    ) -> Self {
        assert_eq!(
            rotary_dim % 2,
            0,
            "Rotary dimension must be even for planar spinor bank"
        );
        assert!(freq_base > 1.0, "YaRN freq_base must be > 1.0");
        assert!(
            beta_fast > 0.0 && beta_slow > 0.0,
            "YaRN beta_fast and beta_slow must be strictly positive"
        );
        if scale_factor <= 1.0 {
            return Self::from_rope(rotary_dim, position, freq_base);
        }
        let num_planes = rotary_dim / 2;
        let max_plane = (num_planes.saturating_sub(1)) as f32;
        let two_pi = core::f32::consts::TAU;
        let orig_ctx = (orig_max_pos.max(1)) as f32;
        let corr_dim = |n_rot: f32| -> f32 {
            (rotary_dim as f32) * (orig_ctx / (n_rot * two_pi)).ln() / (2.0 * freq_base.ln())
        };
        let raw_low = corr_dim(beta_fast).floor();
        let raw_high = corr_dim(beta_slow).ceil();
        let low = raw_low.clamp(0.0, max_plane);
        let high = raw_high.clamp(0.0, max_plane);
        let span = (high - low).max(1e-3);

        let mut angles = Vec::with_capacity(num_planes);
        for i in 0..num_planes {
            let base_freq = 1.0 / freq_base.powf((2 * i) as f32 / rotary_dim as f32);
            let ramp = if raw_high <= 0.0 {
                1.0
            } else if raw_low >= max_plane {
                0.0
            } else {
                (((i as f32) - low) / span).clamp(0.0, 1.0)
            };
            let inv_freq = (1.0 - ramp) * base_freq + ramp * (base_freq / scale_factor);
            angles.push(position as f32 * inv_freq);
        }
        Self::from_angles(&angles)
    }

    /// Applies the 2-versor spinor bank in-place on the leading `self.dim` rotary coordinates
    /// of a full head vector `x` (`x.len() >= self.dim`), leaving tail coordinates unrotated
    /// (supports partial/half-RoPE models such as GLM/Ling-mini/DeepSeek-MLA).
    #[inline]
    pub fn apply_in_place_partial_neox(&self, x: &mut [f32]) {
        assert!(
            x.len() >= self.dim,
            "Head slice length {} < rotary dim {}",
            x.len(),
            self.dim
        );
        self.apply_in_place_neox(&mut x[..self.dim]);
    }

    /// Applies the 2-versor spinor bank in-place across all planes in O(N) FLOPs (LLaMA interleaved layout: [2i, 2i+1]).
    #[inline]
    pub fn apply_in_place(&self, x: &mut [f32]) {
        assert_eq!(x.len(), self.dim, "Input slice dimension mismatch");
        let num_planes = self.cos_thetas.len();
        for i in 0..num_planes {
            let idx0 = i * 2;
            let idx1 = idx0 + 1;
            let u = x[idx0];
            let v = x[idx1];
            let cos_th = self.cos_thetas[i];
            let sin_th = self.sin_thetas[i];

            x[idx0] = u * cos_th - v * sin_th;
            x[idx1] = u * sin_th + v * cos_th;
        }
    }

    /// Applies the 2-versor spinor bank in-place using NeoX split-half layout: [i, i + half_dim]
    /// (Compatible with OLMoE, Qwen, and NeoX-style RoPE rotations).
    #[inline]
    pub fn apply_in_place_neox(&self, x: &mut [f32]) {
        assert_eq!(x.len(), self.dim, "Input slice dimension mismatch");
        let half_dim = self.cos_thetas.len();
        for i in 0..half_dim {
            let idx0 = i;
            let idx1 = i + half_dim;
            let u = x[idx0];
            let v = x[idx1];
            let cos_th = self.cos_thetas[i];
            let sin_th = self.sin_thetas[i];

            x[idx0] = u * cos_th - v * sin_th;
            x[idx1] = u * sin_th + v * cos_th;
        }
    }
}

impl VersorAction<[f32]> for PlanarSpinorBank {
    #[inline]
    fn transform_in_place(&self, target: &mut [f32]) {
        self.apply_in_place(target);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_from_rope_yarn_scaling_regimes_and_edge_cases() {
        // 1. scale_factor <= 1.0 matches standard RoPE bit-for-bit
        let base = PlanarSpinorBank::from_rope(64, 128, 10_000.0);
        let yarn_unit = PlanarSpinorBank::from_rope_yarn(64, 128, 10_000.0, 1.0, 4096, 32.0, 1.0);
        assert_eq!(base, yarn_unit);

        // 2. Context extension (4x): high-freq plane 0 stays unscaled; low-freq tail plane scales by 1/4
        let scale = 4.0f32;
        let pos = 512usize;
        let rotary_dim = 64usize;
        let yarn =
            PlanarSpinorBank::from_rope_yarn(rotary_dim, pos, 10_000.0, scale, 4096, 32.0, 1.0);
        let rope_pos = PlanarSpinorBank::from_rope(rotary_dim, pos, 10_000.0);
        let rope_scaled = PlanarSpinorBank::from_rope(rotary_dim, pos / (scale as usize), 10_000.0);

        // Plane 0 (highest frequency) -> unchanged
        assert!((yarn.cos_thetas[0] - rope_pos.cos_thetas[0]).abs() < 1e-6);
        assert!((yarn.sin_thetas[0] - rope_pos.sin_thetas[0]).abs() < 1e-6);
        // Last plane (lowest frequency) -> linearly interpolated by 1 / scale
        let last = rotary_dim / 2 - 1;
        assert!((yarn.cos_thetas[last] - rope_scaled.cos_thetas[last]).abs() < 1e-6);
        assert!((yarn.sin_thetas[last] - rope_scaled.sin_thetas[last]).abs() < 1e-6);

        // 3. Very short orig_max_pos (raw_high <= 0): all planes interpolate by 1 / scale
        let yarn_short = PlanarSpinorBank::from_rope_yarn(16, 100, 10_000.0, 2.0, 2, 32.0, 1.0);
        let rope_half = PlanarSpinorBank::from_rope(16, 50, 10_000.0);
        for i in 0..8 {
            assert!((yarn_short.cos_thetas[i] - rope_half.cos_thetas[i]).abs() < 1e-6);
            assert!((yarn_short.sin_thetas[i] - rope_half.sin_thetas[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn test_apply_in_place_partial_neox_rotates_prefix_and_preserves_tail() {
        let rotary_dim = 8usize;
        let head_dim = 16usize;
        let bank = PlanarSpinorBank::from_rope_yarn(rotary_dim, 37, 10_000.0, 2.0, 4096, 32.0, 1.0);

        let orig: Vec<f32> = (0..head_dim).map(|i| (i as f32) * 0.35 - 2.1).collect();
        let mut head = orig.clone();
        bank.apply_in_place_partial_neox(&mut head);

        // Leading rotary_dim matches exact NeoX split-half rotation
        let mut expected_prefix = orig[..rotary_dim].to_vec();
        bank.apply_in_place_neox(&mut expected_prefix);
        for i in 0..rotary_dim {
            assert_eq!(head[i].to_bits(), expected_prefix[i].to_bits());
        }
        // Tail coordinates must remain bit-for-bit untouched
        for i in rotary_dim..head_dim {
            assert_eq!(head[i].to_bits(), orig[i].to_bits());
        }
        // Exact L2 norm preservation
        let n_before: f32 = orig.iter().map(|v| v * v).sum::<f32>().sqrt();
        let n_after: f32 = head.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((n_before - n_after).abs() < 1e-5);
    }
}
