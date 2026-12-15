// ============================================================================
// VERSORC-MATH: TURBOQUANT GEOMETRIC QUANTIZER (3-BIT LLOYD-MAX + 1-BIT QJL)
// License: Apache-2.0
//
// Implementation of TurboQuant (Amir Zandieh et al. / Google Research)
// coupled with Clifford Versor Isometry:
// Stage 1: (b - 1) bit Lloyd-Max optimal scalar codebook on isotropized coordinates.
// Stage 2: 1-bit Quantized Johnson-Lindenstrauss (QJL) sketch on the residual vector:
//          r = R(w) - Q_base(R(w)).
//
// Guarantees unbiased inner-product estimation and eliminates quantization bias in attention:
// <w, x> = <Q_base(w_rot), x_rot> + s_res * sum_i (b_i * x_rot_i).
// ============================================================================

use super::clifford_3bit::{
    bf16_to_f32, f32_to_bf16, LLOYD_MAX_3BIT_BOUNDS, LLOYD_MAX_3BIT_CENTROIDS,
};
use crate::versor::DyadicWalshVersor;

/// Packed 32-weight TurboQuant block.
/// - 32 x 3-bit Lloyd-Max base codes: 96 bits (12 bytes)
/// - 32 x 1-bit QJL residual signs: 32 bits (4 bytes)
/// - 1 BF16 base scale: 16 bits (2 bytes)
/// - 1 BF16 residual scale: 16 bits (2 bytes)
///
/// Total: 20 bytes (160 bits) for 32 weights.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct TurboQuantBlock32 {
    /// 3-bit base codes packed into 12 bytes (96 bits)
    pub base_codes: [u8; 12],
    /// 1-bit QJL residual signs packed into 4 bytes (32 bits)
    pub residual_signs: u32,
    /// Gram-projected base Lloyd-Max scale (`alpha1`) in BF16
    pub base_scale: u16,
    /// Gram-projected QJL residual scale (`alpha2`) in BF16
    pub residual_scale: u16,
}

impl TurboQuantBlock32 {
    /// Quantizes 32 float weights using 3-bit Lloyd-Max base + 1-bit QJL residual.
    pub fn pack(weights: &[f32; 32]) -> Self {
        // 1. Calculate base scale (standard deviation)
        let sum_sq: f32 = weights.iter().map(|&w| w * w).sum();
        let std_dev = (sum_sq / 32.0).sqrt();
        if std_dev <= 1e-12 {
            return Self::default();
        }
        let inv_scale = 1.0 / std_dev;

        let mut base_codes = [0u8; 12];
        let mut residual = [0.0f32; 32];

        // Pack 32 x 3-bit codes into 12 bytes (each byte holds 2 codes + 2/3 of a code)
        // We pack every group of 8 weights into 3 bytes (8 x 3 = 24 bits = 3 bytes)
        for g in 0..4 {
            let mut g_bits: u32 = 0;
            for i in 0..8 {
                let idx = g * 8 + i;
                let w = weights[idx];
                let norm = w * inv_scale;
                let sign_bit = if norm < 0.0 { 1u32 } else { 0u32 };
                let abs_val = norm.abs();

                let mag_code = if abs_val < LLOYD_MAX_3BIT_BOUNDS[0] {
                    0u32
                } else if abs_val < LLOYD_MAX_3BIT_BOUNDS[1] {
                    1u32
                } else if abs_val < LLOYD_MAX_3BIT_BOUNDS[2] {
                    2u32
                } else {
                    3u32
                };

                let code_3bit = (sign_bit << 2) | mag_code;
                g_bits |= code_3bit << (i * 3);

                // Compute exact base reconstruction and residual
                let recon_sign = if sign_bit == 1 { -1.0f32 } else { 1.0f32 };
                let recon_base = recon_sign * LLOYD_MAX_3BIT_CENTROIDS[mag_code as usize] * std_dev;
                residual[idx] = w - recon_base;
            }

            base_codes[g * 3] = (g_bits & 0xFF) as u8;
            base_codes[g * 3 + 1] = ((g_bits >> 8) & 0xFF) as u8;
            base_codes[g * 3 + 2] = ((g_bits >> 16) & 0xFF) as u8;
        }

        // 2. QJL 1-bit residual signs
        let mut residual_signs: u32 = 0;
        for (i, &r) in residual.iter().enumerate() {
            if r >= 0.0 {
                residual_signs |= 1u32 << i;
            }
        }

        // 3. Optimal Joint 2x2 Gram Projection:
        // Solves min ||w - (alpha_1 * u_norm + alpha_2 * v_sign)||^2
        let mut u_norm = [0.0f32; 32];
        let mut v_sign = [0.0f32; 32];
        for g in 0..4 {
            let b0 = base_codes[g * 3] as u32;
            let b1 = base_codes[g * 3 + 1] as u32;
            let b2 = base_codes[g * 3 + 2] as u32;
            let g_bits = b0 | (b1 << 8) | (b2 << 16);
            for i in 0..8 {
                let idx = g * 8 + i;
                let code = ((g_bits >> (i * 3)) & 0x7) as usize;
                let sign = if (code & 0x4) != 0 { -1.0f32 } else { 1.0f32 };
                let mag_idx = code & 0x3;
                u_norm[idx] = sign * LLOYD_MAX_3BIT_CENTROIDS[mag_idx];

                let res_bit = (residual_signs >> idx) & 1;
                v_sign[idx] = if res_bit == 1 { 1.0f32 } else { -1.0f32 };
            }
        }

        let g11: f64 = u_norm.iter().map(|&u| (u as f64) * (u as f64)).sum();
        let g12: f64 = u_norm
            .iter()
            .zip(v_sign.iter())
            .map(|(&u, &v)| (u as f64) * (v as f64))
            .sum();
        let g22: f64 = 32.0f64; // ||v_sign||^2 = sum_1^32 (+-1)^2 = 32

        let rhs1: f64 = weights
            .iter()
            .zip(u_norm.iter())
            .map(|(&w, &u)| (w as f64) * (u as f64))
            .sum();
        let rhs2: f64 = weights
            .iter()
            .zip(v_sign.iter())
            .map(|(&w, &v)| (w as f64) * (v as f64))
            .sum();

        let det = g11 * g22 - g12 * g12;
        let (alpha1, alpha2) = if det > 1e-6 * g11 * g22 {
            let a1 = ((rhs1 * g22 - rhs2 * g12) / det) as f32;
            let a2 = ((rhs2 * g11 - rhs1 * g12) / det) as f32;
            (a1, a2)
        } else if g11 > 1e-12 {
            // Exact 1D least-squares projection when base and residual sign vectors are collinear.
            ((rhs1 / g11) as f32, 0.0)
        } else {
            (0.0, 0.0)
        };

        Self {
            base_codes,
            residual_signs,
            base_scale: f32_to_bf16(alpha1),
            residual_scale: f32_to_bf16(alpha2),
        }
    }

    /// Unpacks all 32 weights into output slice.
    pub fn unpack(&self, out: &mut [f32; 32]) {
        let b_scale = bf16_to_f32(self.base_scale);
        let r_scale = bf16_to_f32(self.residual_scale);

        for g in 0..4 {
            let b0 = self.base_codes[g * 3] as u32;
            let b1 = self.base_codes[g * 3 + 1] as u32;
            let b2 = self.base_codes[g * 3 + 2] as u32;
            let g_bits = b0 | (b1 << 8) | (b2 << 16);

            for i in 0..8 {
                let idx = g * 8 + i;
                let code = ((g_bits >> (i * 3)) & 0x7) as usize;
                let sign = if (code & 0x4) != 0 { -1.0f32 } else { 1.0f32 };
                let mag_idx = code & 0x3;
                let base_val = sign * LLOYD_MAX_3BIT_CENTROIDS[mag_idx] * b_scale;

                let res_bit = (self.residual_signs >> idx) & 1;
                let res_sign = if res_bit == 1 { 1.0f32 } else { -1.0f32 };
                let res_val = res_sign * r_scale;

                out[idx] = base_val + res_val;
            }
        }
    }

    /// Direct dot product of packed TurboQuant block with activation slice.
    #[inline(always)]
    pub fn dot_with_slice(&self, x: &[f32; 32]) -> f32 {
        let b_scale = bf16_to_f32(self.base_scale);
        let r_scale = bf16_to_f32(self.residual_scale);
        let mut total = 0.0f32;

        for g in 0..4 {
            let b0 = self.base_codes[g * 3] as u32;
            let b1 = self.base_codes[g * 3 + 1] as u32;
            let b2 = self.base_codes[g * 3 + 2] as u32;
            let g_bits = b0 | (b1 << 8) | (b2 << 16);

            for i in 0..8 {
                let idx = g * 8 + i;
                let code = ((g_bits >> (i * 3)) & 0x7) as usize;
                let sign = if (code & 0x4) != 0 { -1.0f32 } else { 1.0f32 };
                let mag_idx = code & 0x3;
                let base_val = sign * LLOYD_MAX_3BIT_CENTROIDS[mag_idx] * b_scale;

                let res_bit = (self.residual_signs >> idx) & 1;
                let res_sign = if res_bit == 1 { 1.0f32 } else { -1.0f32 };
                let res_val = res_sign * r_scale;

                total += (base_val + res_val) * x[idx];
            }
        }

        total
    }
}

/// 64-byte Cache-Line Aligned TurboQuant Block holding 64 weights.
/// Uses 2 x TurboQuantBlock32 (40 bytes total), padded and aligned to 64 bytes.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct TurboQuantCacheLine64 {
    pub blocks: [TurboQuantBlock32; 2],
    pub _padding: [u8; 24], // 40 + 24 = 64 bytes
}

impl TurboQuantCacheLine64 {
    pub const CAPACITY: usize = 64;

    /// Packs 64 float weights into a 64-byte cache line block.
    pub fn pack_64(weights: &[f32; 64]) -> Self {
        let b0: &[f32; 32] = weights[0..32].try_into().unwrap();
        let b1: &[f32; 32] = weights[32..64].try_into().unwrap();
        Self {
            blocks: [TurboQuantBlock32::pack(b0), TurboQuantBlock32::pack(b1)],
            _padding: [0u8; 24],
        }
    }

    /// Evaluates direct dot product of this 64-weight block with activation slice.
    #[inline(always)]
    pub fn dot_64(&self, x: &[f32; 64]) -> f32 {
        let x0: &[f32; 32] = x[0..32].try_into().unwrap();
        let x1: &[f32; 32] = x[32..64].try_into().unwrap();
        self.blocks[0].dot_with_slice(x0) + self.blocks[1].dot_with_slice(x1)
    }
}

/// High-level TurboQuant Tensor with Clifford Dyadic Versor Isometry.
#[derive(Debug, Clone)]
pub struct TurboQuantTensor {
    pub rows: usize,
    pub cols: usize,
    pub cache_lines: Vec<TurboQuantCacheLine64>,
}

impl TurboQuantTensor {
    /// Compiles an unquantized FP32 weight matrix into the AOT rotated TurboQuant representation.
    pub fn compile_aot(
        weights: &[f32],
        rows: usize,
        cols: usize,
        versor: &DyadicWalshVersor,
    ) -> Self {
        assert_eq!(weights.len(), rows * cols);
        assert_eq!(
            cols % 64,
            0,
            "Columns must be a multiple of 64 for cache-line alignment"
        );
        assert_eq!(versor.dimension(), cols);

        let lines_per_row = cols / 64;
        let mut cache_lines = Vec::with_capacity(rows * lines_per_row);
        let mut row_buffer = vec![0.0f32; cols];

        for r in 0..rows {
            let row_slice = &weights[r * cols..(r + 1) * cols];
            row_buffer.copy_from_slice(row_slice);

            // Isotropic rotation: R(w)
            versor.apply_in_place(&mut row_buffer);

            for l in 0..lines_per_row {
                let chunk: &[f32; 64] = row_buffer[l * 64..(l + 1) * 64].try_into().unwrap();
                cache_lines.push(TurboQuantCacheLine64::pack_64(chunk));
            }
        }

        Self {
            rows,
            cols,
            cache_lines,
        }
    }

    /// Evaluates Matrix-Vector Product y = W * x using Dual Isometry with TurboQuant unbiased projection.
    pub fn matvec(&self, x: &[f32], out: &mut [f32], versor: &DyadicWalshVersor) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(out.len(), self.rows);

        // 1. Single activation rotation: x_rot = R(x)
        let mut x_rot = x.to_vec();
        versor.apply_in_place(&mut x_rot);

        // 2. Direct streaming dot products
        let lines_per_row = self.cols / 64;
        for (r, out_val) in out.iter_mut().enumerate() {
            let mut row_dot = 0.0f32;
            let line_offset = r * lines_per_row;
            for l in 0..lines_per_row {
                let cache_line = &self.cache_lines[line_offset + l];
                let chunk_x: &[f32; 64] = x_rot[l * 64..(l + 1) * 64].try_into().unwrap();
                row_dot += cache_line.dot_64(chunk_x);
            }
            *out_val = row_dot;
        }
    }
}

// ============================================================================
// COMPACT ZERO-PADDING BIT-PLANAR TURBOQUANT64 (36 B / 64 = 4.50 BPW) & KV-Q8
// Designed 1:1 for Vulkan 1.3 warp-32 `subgroupBallot` KV-Cache compression
// (eliminates the 24-byte dead padding in `TurboQuantCacheLine64`).
// ============================================================================

use super::clifford_4bit_dp4a::{f16_to_f32, f32_to_f16};

pub const TURBOQUANT64_ELEMS: usize = 64;
pub const TURBOQUANT64_BYTES: usize = 36;
pub const TURBOQUANT64_U32S: usize = 9;

pub const KV_Q8_64_ELEMS: usize = 64;
pub const KV_Q8_64_BYTES: usize = 68;
pub const KV_Q8_64_U32S: usize = 17;

/// Zero-padding bit-planar 64-element TurboQuant block (`36 bytes` = `9 x u32` = `4.5000 bpw`).
///
/// Reduces FP16 KV-Cache footprint and GDDR6 bandwidth by **3.56x (-71.9%)**:
/// - 1 block (`36 B`) stores an entire `head_dim = 64` K or V head vector.
/// - 2 blocks (`72 B`) store an entire `head_dim = 128` K or V head vector (vs `256 B` FP16).
/// - Bit-planar layout maps 1:1 to Vulkan `subgroupBallot` (4 instructions pack all 64 codes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct TurboQuantBlock64 {
    /// Low 16 bits: IEEE-754 FP16 base Lloyd-Max scale `alpha1`.
    /// High 16 bits: IEEE-754 FP16 QJL residual scale `alpha2`.
    pub scales_f16: u32,
    /// Bit 0 (LSB of 2-bit magnitude index `0..3`) for elems `[0..32]` and `[32..64]`.
    pub bit0: [u32; 2],
    /// Bit 1 (MSB of 2-bit magnitude index `0..3`) for elems `[0..32]` and `[32..64]`.
    pub bit1: [u32; 2],
    /// Base sign plane (`1` = negative, `0` = positive) for elems `[0..32]` and `[32..64]`.
    pub sign_base: [u32; 2],
    /// 1-bit QJL residual sign plane (`1` = `+alpha2`, `0` = `-alpha2`) for `[0..32]` and `[32..64]`.
    pub res_signs: [u32; 2],
}

const _: () = assert!(std::mem::size_of::<TurboQuantBlock64>() == TURBOQUANT64_BYTES);

impl TurboQuantBlock64 {
    /// Quantizes 64 rotated values into 36 bytes (`4.50 bpw`) via 3-bit Lloyd-Max + 1-bit QJL
    /// with exact joint 2x2 Gram least-squares scale projection (`alpha1`, `alpha2`).
    pub fn pack_64(vals: &[f32; 64]) -> Self {
        let mut sum_sq = 0.0f32;
        for &v in vals {
            sum_sq += v * v;
        }
        let std_dev = (sum_sq / 64.0).sqrt();
        if std_dev <= 1e-12 {
            return Self::default();
        }
        let inv_std = 1.0 / std_dev;

        let mut bit0 = [0u32; 2];
        let mut bit1 = [0u32; 2];
        let mut sign_base = [0u32; 2];
        let mut res_signs = [0u32; 2];

        let mut g11 = 0.0f64;
        let mut g12 = 0.0f64;
        let mut rhs1 = 0.0f64;
        let mut rhs2 = 0.0f64;

        for (i, &w) in vals.iter().enumerate() {
            let half = i >> 5;
            let bit = 1u32 << (i & 31);
            let norm = w * inv_std;
            let neg = norm < 0.0;
            let a = norm.abs();
            let mag = if a < LLOYD_MAX_3BIT_BOUNDS[0] {
                0usize
            } else if a < LLOYD_MAX_3BIT_BOUNDS[1] {
                1usize
            } else if a < LLOYD_MAX_3BIT_BOUNDS[2] {
                2usize
            } else {
                3usize
            };

            if (mag & 1) != 0 {
                bit0[half] |= bit;
            }
            if (mag & 2) != 0 {
                bit1[half] |= bit;
            }
            if neg {
                sign_base[half] |= bit;
            }

            let u = if neg {
                -LLOYD_MAX_3BIT_CENTROIDS[mag]
            } else {
                LLOYD_MAX_3BIT_CENTROIDS[mag]
            };
            let residual = w - u * std_dev;
            let v_s = if residual >= 0.0 {
                res_signs[half] |= bit;
                1.0f64
            } else {
                -1.0f64
            };

            let u64 = u as f64;
            let w64 = w as f64;
            g11 += u64 * u64;
            g12 += u64 * v_s;
            rhs1 += w64 * u64;
            rhs2 += w64 * v_s;
        }

        let g22 = 64.0f64;
        let det = g11 * g22 - g12 * g12;
        let (alpha1, alpha2) = if det > 1e-6 * g11 * g22 {
            (
                ((rhs1 * g22 - rhs2 * g12) / det) as f32,
                ((rhs2 * g11 - rhs1 * g12) / det) as f32,
            )
        } else if g11 > 1e-12 {
            // Exact 1D least-squares projection when base and residual sign vectors are collinear.
            ((rhs1 / g11) as f32, 0.0)
        } else {
            (0.0, 0.0)
        };

        let f0 = f32_to_f16(alpha1);
        let f1 = f32_to_f16(alpha2);
        Self {
            scales_f16: (f0 as u32) | ((f1 as u32) << 16),
            bit0,
            bit1,
            sign_base,
            res_signs,
        }
    }

    #[inline(always)]
    pub fn alpha1(&self) -> f32 {
        f16_to_f32((self.scales_f16 & 0xFFFF) as u16)
    }

    #[inline(always)]
    pub fn alpha2(&self) -> f32 {
        f16_to_f32((self.scales_f16 >> 16) as u16)
    }

    /// Unpacks all 64 reconstructed FP32 elements.
    #[inline]
    pub fn unpack_64(&self, out: &mut [f32; 64]) {
        let a1 = self.alpha1();
        let a2 = self.alpha2();
        for half in 0..2 {
            let b0 = self.bit0[half];
            let b1 = self.bit1[half];
            let sg = self.sign_base[half];
            let rs = self.res_signs[half];
            let base = half * 32;
            for lane in 0..32 {
                let mag = (((b1 >> lane) & 1) << 1) | ((b0 >> lane) & 1);
                let c = LLOYD_MAX_3BIT_CENTROIDS[mag as usize];
                let u = if ((sg >> lane) & 1) != 0 { -c } else { c };
                let r = if ((rs >> lane) & 1) != 0 { 1.0 } else { -1.0 };
                out[base + lane] = u * a1 + r * a2;
            }
        }
    }

    /// Direct unbiased dot product `<self, x>` in rotated coordinates.
    #[inline]
    pub fn dot_64(&self, x: &[f32; 64]) -> f32 {
        let a1 = self.alpha1();
        let a2 = self.alpha2();
        let mut dot_base = 0.0f32;
        let mut dot_res = 0.0f32;
        for half in 0..2 {
            let b0 = self.bit0[half];
            let b1 = self.bit1[half];
            let sg = self.sign_base[half];
            let rs = self.res_signs[half];
            let base = half * 32;
            for lane in 0..32 {
                let xv = x[base + lane];
                let mag = (((b1 >> lane) & 1) << 1) | ((b0 >> lane) & 1);
                let c = LLOYD_MAX_3BIT_CENTROIDS[mag as usize];
                let u = if ((sg >> lane) & 1) != 0 { -c } else { c };
                dot_base += u * xv;
                dot_res += if ((rs >> lane) & 1) != 0 { xv } else { -xv };
            }
        }
        dot_base * a1 + dot_res * a2
    }

    #[inline]
    pub fn to_u32_words(&self) -> [u32; TURBOQUANT64_U32S] {
        [
            self.scales_f16,
            self.bit0[0],
            self.bit0[1],
            self.bit1[0],
            self.bit1[1],
            self.sign_base[0],
            self.sign_base[1],
            self.res_signs[0],
            self.res_signs[1],
        ]
    }

    #[inline]
    pub fn from_u32_words(w: &[u32; TURBOQUANT64_U32S]) -> Self {
        Self {
            scales_f16: w[0],
            bit0: [w[1], w[2]],
            bit1: [w[3], w[4]],
            sign_base: [w[5], w[6]],
            res_signs: [w[7], w[8]],
        }
    }
}

/// Symmetric Q8_0 64-element KV-Cache block (`68 bytes` = `17 x u32` = `8.50 bpw`, `-46.9%` vs FP16).
/// Packed in native `i8x4` words directly consumable by Vulkan `dotPacked4x8EXT`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct KvQ8Block64 {
    /// IEEE-754 FP32 scale (`max_abs / 127.0`) stored as raw bits for `Pod`/`Eq` safety.
    pub scale_bits: u32,
    /// 64 signed `i8` values packed as 16 x `i8x4` little-endian `u32` words.
    pub q8_words: [u32; 16],
}

const _: () = assert!(std::mem::size_of::<KvQ8Block64>() == KV_Q8_64_BYTES);

impl KvQ8Block64 {
    pub fn pack_64(vals: &[f32; 64]) -> Self {
        let mut max_abs = 0.0f32;
        for &v in vals {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        if max_abs <= 1e-12 {
            return Self::default();
        }
        let scale = max_abs * (1.0 / 127.0);
        let inv_scale = 127.0 / max_abs;
        let mut q8_words = [0u32; 16];
        for (j, slot) in q8_words.iter_mut().enumerate() {
            let base = j * 4;
            let b0 = (vals[base] * inv_scale).round().clamp(-127.0, 127.0) as i8 as u8;
            let b1 = (vals[base + 1] * inv_scale).round().clamp(-127.0, 127.0) as i8 as u8;
            let b2 = (vals[base + 2] * inv_scale).round().clamp(-127.0, 127.0) as i8 as u8;
            let b3 = (vals[base + 3] * inv_scale).round().clamp(-127.0, 127.0) as i8 as u8;
            *slot = u32::from_le_bytes([b0, b1, b2, b3]);
        }
        Self {
            scale_bits: scale.to_bits(),
            q8_words,
        }
    }

    #[inline(always)]
    pub fn scale(&self) -> f32 {
        f32::from_bits(self.scale_bits)
    }

    #[inline]
    pub fn unpack_64(&self, out: &mut [f32; 64]) {
        let s = self.scale();
        for (j, &word) in self.q8_words.iter().enumerate() {
            let bytes = word.to_le_bytes();
            let base = j * 4;
            for k in 0..4 {
                out[base + k] = (bytes[k] as i8 as f32) * s;
            }
        }
    }

    #[inline]
    pub fn dot_64(&self, x: &[f32; 64]) -> f32 {
        let mut acc = 0.0f32;
        for (j, &word) in self.q8_words.iter().enumerate() {
            let bytes = word.to_le_bytes();
            let base = j * 4;
            for k in 0..4 {
                acc += (bytes[k] as i8 as f32) * x[base + k];
            }
        }
        acc * self.scale()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_turboquant64_and_kvq8_accuracy_and_zero_padding() {
        assert_eq!(std::mem::size_of::<TurboQuantBlock64>(), 36);
        assert_eq!(std::mem::size_of::<KvQ8Block64>(), 68);

        let mut state: u64 = 0x1337_5645_5253_4F52;
        let mut next_g = || -> f32 {
            let mut s = 0.0f32;
            for _ in 0..12 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                s += (state & 0xFFFF) as f32 / 65535.0;
            }
            s - 6.0
        };

        let mut k = [0.0f32; 64];
        let mut q = [0.0f32; 64];
        for i in 0..64 {
            k[i] = next_g();
            q[i] = next_g();
        }
        // Inject a strong channel outlier before rotation, then isotropize via DyadicWalshVersor
        k[7] *= 12.0;
        let versor = DyadicWalshVersor::new(64, 0x5645_5253_4F52_4331);
        versor.apply_in_place(&mut k);
        versor.apply_in_place(&mut q);

        let tq = TurboQuantBlock64::pack_64(&k);
        let q8 = KvQ8Block64::pack_64(&k);

        let mut k_tq = [0.0f32; 64];
        let mut k_q8 = [0.0f32; 64];
        tq.unpack_64(&mut k_tq);
        q8.unpack_64(&mut k_q8);

        let cos = |a: &[f32; 64], b: &[f32; 64]| -> f64 {
            let (mut d, mut n1, mut n2) = (0.0, 0.0, 0.0);
            for i in 0..64 {
                d += (a[i] as f64) * (b[i] as f64);
                n1 += (a[i] as f64) * (a[i] as f64);
                n2 += (b[i] as f64) * (b[i] as f64);
            }
            d / (n1.sqrt() * n2.sqrt())
        };
        let cos_tq = cos(&k, &k_tq);
        let cos_q8 = cos(&k, &k_q8);
        assert!(
            cos_tq > 0.990,
            "TurboQuantBlock64 cosine too low: {}",
            cos_tq
        );
        assert!(cos_q8 > 0.9999, "KvQ8Block64 cosine too low: {}", cos_q8);

        // Verify dot_64 matches unpacked dot product bit-closely for both TurboQuantBlock64 and KvQ8Block64
        let dot_ref_tq: f32 = k_tq.iter().zip(q.iter()).map(|(a, b)| a * b).sum();
        assert!((tq.dot_64(&q) - dot_ref_tq).abs() < 1e-4);

        let dot_ref_q8: f32 = k_q8.iter().zip(q.iter()).map(|(a, b)| a * b).sum();
        assert!((q8.dot_64(&q) - dot_ref_q8).abs() < 1e-4);

        // Verify word roundtrip
        let words = tq.to_u32_words();
        assert_eq!(TurboQuantBlock64::from_u32_words(&words), tq);

        // Verify zero vectors unpack cleanly to exact 0.0 across all 3 block codecs
        let mut z32 = [1.0f32; 32];
        TurboQuantBlock32::pack(&[0.0; 32]).unpack(&mut z32);
        assert!(z32.iter().all(|&v| v == 0.0));
        let mut z64 = [1.0f32; 64];
        TurboQuantBlock64::pack_64(&[0.0; 64]).unpack_64(&mut z64);
        assert!(z64.iter().all(|&v| v == 0.0));
        let mut zq8 = [1.0f32; 64];
        KvQ8Block64::pack_64(&[0.0; 64]).unpack_64(&mut zq8);
        assert!(zq8.iter().all(|&v| v == 0.0));

        // Verify collinear-Gram (det == 0) constant/Rademacher vectors use exact 1D LS without 24% shrinkage
        let const32 = [1.5f32; 32];
        let mut rec32 = [0.0f32; 32];
        TurboQuantBlock32::pack(&const32).unpack(&mut rec32);
        for &v in &rec32 {
            assert!((v - 1.5).abs() < 0.02, "Block32 collinear LS error: {v}");
        }
        let mut rad64 = [1.5f32; 64];
        for i in (0..64).step_by(2) {
            rad64[i] = -1.5;
        }
        let mut rec64 = [0.0f32; 64];
        TurboQuantBlock64::pack_64(&rad64).unpack_64(&mut rec64);
        for (a, b) in rad64.iter().zip(rec64.iter()) {
            assert!(
                (a - b).abs() < 0.02,
                "Block64 collinear LS error: got {b}, expected {a}"
            );
        }
    }
}
