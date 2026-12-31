// ============================================================================
// VERSORC-MATH: GOSSET E8-DP4A 2.25 BPW HARDWARE INT8 DOT-PRODUCT QUANTIZER
// License: Apache-2.0
//
// Combines Dyadic Walsh-Hadamard Versor isotropization with the 8-dimensional
// Gosset E8 lattice shifted coset (D8 + 1/2 * 1) at 2 bits/coordinate:
//   - 128 weights per pair block = 36 bytes (9 x u32) = 2.2500 bpw exact!
//   - 47.1% smaller than Clifford4-DP4A (68 B) and 30.8% smaller than
//     Clifford3-G64 (52 B) — tailored for cold MoE experts in UMA DDR5 and
//     Tier-3 NVMe SSD streaming.
//   - Quantized levels per coordinate:
//       q in {0, 1, 2, 3}  <->  w_hat = scale * (2*q - 3) in scale * {-3, -1, +1, +3}
//     Because {-3, -1, +1, +3} are exact signed i8 integers, unpacking 16
//     weights from a single `u32` word into four `i8x4` words for Vulkan
//     `dotPacked4x8EXT` (hardware DP4A) takes ZERO LUT and ZERO carry:
//       s_lane = (((v >> shift) & 0x03030303u) << 1) + 0x7D7D7D7Du ^ 0x80808080u
//     Verify every 2-bit code u in 0..3:
//       u=0 -> (0x00 + 0x7D) ^ 0x80 = 0xFD = -3 (i8)
//       u=1 -> (0x02 + 0x7D) ^ 0x80 = 0xFF = -1 (i8)
//       u=2 -> (0x04 + 0x7D) ^ 0x80 = 0x01 = +1 (i8)
//       u=3 -> (0x06 + 0x7D) ^ 0x80 = 0x03 = +3 (i8)
//   - Uses the exact same `PreparedClifford4Input` Q8_0 activation layout so
//     VRAM hot experts (Clifford4-DP4A) and UMA/NVMe cold experts (E8-DP4A)
//     share one pre-quantized rotated activation vector per layer!
// ============================================================================

use super::clifford_4bit_dp4a::{f16_to_f32, f32_to_f16, PreparedClifford4Input};
use crate::lattice::E8_DIMENSION;

pub const E8_DP4A_PAIR_WEIGHTS: usize = 128;
pub const E8_DP4A_GROUP_SIZE: usize = 64;
pub const E8_DP4A_PAIR_BYTES: usize = 36;
pub const E8_DP4A_PAIR_U32S: usize = 9;

/// Packed 128-weight (2 x 64-weight group, 16 x E8 8D vectors) Gosset E8-DP4A block
/// occupying exactly 36 bytes (`9 x u32` = `2.2500 bpw`, zero padding).
///
/// Word layout inside each `g{0,1}_codes[j]` (`j = 0..4`, covering weights `16*j .. 16*j + 15`):
/// - byte `k` (`0..4`), bits `[1:0]` = `q[16*j +  0 + k]`
/// - byte `k` (`0..4`), bits `[3:2]` = `q[16*j +  4 + k]`
/// - byte `k` (`0..4`), bits `[5:4]` = `q[16*j +  8 + k]`
/// - byte `k` (`0..4`), bits `[7:6]` = `q[16*j + 12 + k]`
///
/// Reconstructed value: `w_hat = scale * (2 * q - 3)` where `scale` is the group FP16 half-step
/// (`scale = lattice_step / 2.0`, so `w_hat = lattice_step * {-1.5, -0.5, +0.5, +1.5}`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct E8Dp4aPair128 {
    /// Low 16 bits: IEEE-754 FP16 half-step scale for group 0 (weights 0..63).
    /// High 16 bits: IEEE-754 FP16 half-step scale for group 1 (weights 64..127).
    pub scales_f16: u32,
    /// Group 0: 64 x 2-bit E8 lattice codes packed in 4 x u32 for zero-LUT DP4A.
    pub g0_codes: [u32; 4],
    /// Group 1: 64 x 2-bit E8 lattice codes packed in 4 x u32 for zero-LUT DP4A.
    pub g1_codes: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<E8Dp4aPair128>() == E8_DP4A_PAIR_BYTES);

/// Branchless SWAR unpack of one 2-bit lane across 4 packed bytes into 4 signed `i8` values
/// in `{-3, -1, +1, +3}` — exact CPU mirror of the Vulkan GPU `dotPacked4x8EXT` unpack.
#[inline(always)]
pub const fn swar_unpack_e8_i8x4(word: u32, bit_shift: u32) -> u32 {
    let u = (word >> bit_shift) & 0x0303_0303;
    ((u << 1).wrapping_add(0x7D7D_7D7D)) ^ 0x8080_8080
}

/// Closest point in the bounded shifted-E8 box `[-2, 1]^8 ∩ D_8` (even coordinate sum).
///
/// Guarantees every returned integer vector stays strictly inside `{-2, -1, 0, +1}^8`
/// (corresponding to 2-bit codes `{0, 1, 2, 3}` / signed `{-3, -1, +1, +3}`) AND satisfies
/// exact `D_8` even-sum parity without post-projection clamping breaking parity.
#[inline]
fn project_to_d8_box(x: &[f32; E8_DIMENSION]) -> [i32; E8_DIMENSION] {
    let mut f = [0i32; E8_DIMENSION];
    let mut sum = 0i32;
    for i in 0..E8_DIMENSION {
        let rounded = x[i].round().clamp(-2.0, 1.0) as i32;
        f[i] = rounded;
        sum += rounded;
    }
    if (sum & 1) != 0 {
        // Choose the coordinate whose legal ±1 flip inside [-2, 1] minimizes squared error delta:
        // delta_err = (x[i] - candidate)^2 - (x[i] - f[i])^2 = 1 - 2 * step * (x[i] - f[i]).
        let mut best_idx = 0usize;
        let mut best_cand = f[0];
        let mut best_delta = f32::INFINITY;
        for i in 0..E8_DIMENSION {
            let fi = f[i];
            let diff = x[i] - (fi as f32);
            if fi < 1 {
                let delta = 1.0 - 2.0 * diff;
                if delta < best_delta {
                    best_delta = delta;
                    best_idx = i;
                    best_cand = fi + 1;
                }
            }
            if fi > -2 {
                let delta = 1.0 + 2.0 * diff;
                if delta < best_delta {
                    best_delta = delta;
                    best_idx = i;
                    best_cand = fi - 1;
                }
            }
        }
        f[best_idx] = best_cand;
    }
    f
}

#[inline]
fn quantize_e8_group64_step(w: &[f32; 64], half_step: f32) -> ([u8; 64], f32) {
    // Lattice unit spacing is `step = 2 * half_step`, so levels `{-1.5, -0.5, +0.5, +1.5} * step`
    // equal `{-3, -1, +1, +3} * half_step`.
    let step = (2.0 * half_step).max(1e-12);
    let inv_step = 1.0 / step;
    let mut codes = [0u8; 64];
    let mut dot_wq = 0.0f32;
    let mut norm_q_sq = 0.0f32;

    for blk in 0..8 {
        let base = blk * E8_DIMENSION;
        let mut shifted = [0.0f32; E8_DIMENSION];
        for d in 0..E8_DIMENSION {
            // Clamp inside the representable shifted D8 cube [-2.0, +1.0] before bounded
            // Conway-Sloane projection so extreme outliers don't flip parity on an unrelated coordinate.
            shifted[d] = (w[base + d] * inv_step - 0.5).clamp(-2.0, 1.0);
        }
        let p_int = project_to_d8_box(&shifted);
        for d in 0..E8_DIMENSION {
            // p_int in {-2, -1, 0, 1} -> p_int + 0.5 in {-1.5, -0.5, +0.5, +1.5} -> q in {0,1,2,3}
            let q = (p_int[d] + 2) as u8;
            codes[base + d] = q;
            let q_signed = (2 * (q as i32) - 3) as f32;
            dot_wq += w[base + d] * q_signed;
            norm_q_sq += q_signed * q_signed;
        }
    }

    let next_half_step = if norm_q_sq > 1e-12 {
        (dot_wq / norm_q_sq).max(1e-8)
    } else {
        half_step
    };
    (codes, next_half_step)
}

#[inline]
fn e8_group64_sse(w: &[f32; 64], codes: &[u8; 64], half_step: f32) -> f32 {
    let mut sse = 0.0f32;
    for i in 0..64 {
        let q_signed = (2 * (codes[i] as i32) - 3) as f32;
        let d = w[i] - q_signed * half_step;
        sse += d * d;
    }
    sse
}

fn pack_e8_group64_refined(w: &[f32; 64]) -> (u16, [u32; 4]) {
    let mut max_abs = 0.0f32;
    let mut sum_sq = 0.0f32;
    for &v in w {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
        sum_sq += v * v;
    }
    if max_abs <= 1e-12 {
        return (0, [0x5555_5555u32; 4]);
    }
    let rms = (sum_sq / 64.0).sqrt().max(1e-8);

    // Multi-initialization ALS around Gaussian-optimal 2-bit Lloyd-Max spacing (~0.498 * rms)
    // plus range-preserving max_abs / 3.0.
    let init_half_steps = [
        (rms * 0.498).max(1e-8),
        (rms * 0.620).max(1e-8),
        (max_abs / 3.0).max(1e-8),
    ];

    let mut best_sse = f32::INFINITY;
    let mut best_f16 = 0u16;
    let mut best_codes = [0u8; 64];

    for &init_hs in &init_half_steps {
        let (c1, hs1) = quantize_e8_group64_step(w, init_hs);
        let f1 = f32_to_f16(hs1);
        let s1 = f16_to_f32(f1);
        let sse1 = e8_group64_sse(w, &c1, s1);
        if sse1 < best_sse {
            best_sse = sse1;
            best_f16 = f1;
            best_codes = c1;
        }

        let (c2, hs2) = quantize_e8_group64_step(w, hs1);
        let f2 = f32_to_f16(hs2);
        let s2 = f16_to_f32(f2);
        let sse2 = e8_group64_sse(w, &c2, s2);
        if sse2 < best_sse {
            best_sse = sse2;
            best_f16 = f2;
            best_codes = c2;
        }

        if s2 > 0.0 {
            let (c3, _) = quantize_e8_group64_step(w, s2);
            let sse3 = e8_group64_sse(w, &c3, s2);
            if sse3 < best_sse {
                best_sse = sse3;
                best_f16 = f2;
                best_codes = c3;
            }
        }
    }

    let mut packed = [0u32; 4];
    for (j, slot) in packed.iter_mut().enumerate() {
        let base = j * 16;
        let mut word = 0u32;
        for k in 0..4 {
            let q0 = (best_codes[base + k] & 0x3) as u32;
            let q1 = (best_codes[base + 4 + k] & 0x3) as u32;
            let q2 = (best_codes[base + 8 + k] & 0x3) as u32;
            let q3 = (best_codes[base + 12 + k] & 0x3) as u32;
            let byte = q0 | (q1 << 2) | (q2 << 4) | (q3 << 6);
            word |= byte << (k * 8);
        }
        *slot = word;
    }

    (best_f16, packed)
}

#[inline(always)]
fn dot_e8_group64_f32(codes: &[u32; 4], half_step: f32, x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (j, &v) in codes.iter().enumerate() {
        let base = j * 16;
        let w0 = swar_unpack_e8_i8x4(v, 0).to_le_bytes();
        let w1 = swar_unpack_e8_i8x4(v, 2).to_le_bytes();
        let w2 = swar_unpack_e8_i8x4(v, 4).to_le_bytes();
        let w3 = swar_unpack_e8_i8x4(v, 6).to_le_bytes();
        for k in 0..4 {
            acc += (w0[k] as i8 as f32) * x[base + k]
                + (w1[k] as i8 as f32) * x[base + 4 + k]
                + (w2[k] as i8 as f32) * x[base + 8 + k]
                + (w3[k] as i8 as f32) * x[base + 12 + k];
        }
    }
    acc * half_step
}

#[inline(always)]
fn dot_e8_group64_q8(codes: &[u32; 4], w_half_step: f32, x: &[f32]) -> f32 {
    let mut max_abs = 0.0f32;
    for &xv in &x[..64] {
        let a = xv.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs <= 1e-12 {
        return 0.0;
    }
    let inv_m = 1.0 / max_abs;
    let x_scale = max_abs * (1.0 / 127.0);
    let mut acc_i: i32 = 0;

    for (j, &v) in codes.iter().enumerate() {
        let base = j * 16;
        let w0 = swar_unpack_e8_i8x4(v, 0).to_le_bytes();
        let w1 = swar_unpack_e8_i8x4(v, 2).to_le_bytes();
        let w2 = swar_unpack_e8_i8x4(v, 4).to_le_bytes();
        let w3 = swar_unpack_e8_i8x4(v, 6).to_le_bytes();
        for k in 0..4 {
            let x0 = ((x[base + k] * inv_m).clamp(-1.0, 1.0) * 127.0).round() as i32;
            let x1 = ((x[base + 4 + k] * inv_m).clamp(-1.0, 1.0) * 127.0).round() as i32;
            let x2 = ((x[base + 8 + k] * inv_m).clamp(-1.0, 1.0) * 127.0).round() as i32;
            let x3 = ((x[base + 12 + k] * inv_m).clamp(-1.0, 1.0) * 127.0).round() as i32;
            acc_i += (w0[k] as i8 as i32) * x0
                + (w1[k] as i8 as i32) * x1
                + (w2[k] as i8 as i32) * x2
                + (w3[k] as i8 as i32) * x3;
        }
    }
    (acc_i as f32) * (w_half_step * x_scale)
}

impl E8Dp4aPair128 {
    /// Quantizes 128 rotated weights into 36 bytes (`2.25 bpw`) using Conway-Sloane E8
    /// projection with multi-init 2-step ALS scale refinement.
    pub fn pack_128_refined(weights: &[f32; 128]) -> Self {
        let g0: &[f32; 64] = weights[0..64].try_into().unwrap();
        let g1: &[f32; 64] = weights[64..128].try_into().unwrap();
        let (f0, g0_codes) = pack_e8_group64_refined(g0);
        let (f1, g1_codes) = pack_e8_group64_refined(g1);
        Self {
            scales_f16: (f0 as u32) | ((f1 as u32) << 16),
            g0_codes,
            g1_codes,
        }
    }

    #[inline(always)]
    pub fn scale0(&self) -> f32 {
        f16_to_f32((self.scales_f16 & 0xFFFF) as u16)
    }

    #[inline(always)]
    pub fn scale1(&self) -> f32 {
        f16_to_f32((self.scales_f16 >> 16) as u16)
    }

    /// Unpacks all 128 reconstructed FP32 weights.
    pub fn unpack_128(&self, out: &mut [f32; 128]) {
        let s0 = self.scale0();
        let s1 = self.scale1();
        for j in 0..4 {
            let base = j * 16;
            for (src_word, dst_off, s) in [
                (self.g0_codes[j], base, s0),
                (self.g1_codes[j], 64 + base, s1),
            ] {
                let w0 = swar_unpack_e8_i8x4(src_word, 0).to_le_bytes();
                let w1 = swar_unpack_e8_i8x4(src_word, 2).to_le_bytes();
                let w2 = swar_unpack_e8_i8x4(src_word, 4).to_le_bytes();
                let w3 = swar_unpack_e8_i8x4(src_word, 6).to_le_bytes();
                for k in 0..4 {
                    out[dst_off + k] = (w0[k] as i8 as f32) * s;
                    out[dst_off + 4 + k] = (w1[k] as i8 as f32) * s;
                    out[dst_off + 8 + k] = (w2[k] as i8 as f32) * s;
                    out[dst_off + 12 + k] = (w3[k] as i8 as f32) * s;
                }
            }
        }
    }

    /// Exact FP32 dot product against 128 pre-rotated activations.
    #[inline(always)]
    pub fn dot_128_f32(&self, x: &[f32; 128]) -> f32 {
        dot_e8_group64_f32(&self.g0_codes, self.scale0(), &x[0..64])
            + dot_e8_group64_f32(&self.g1_codes, self.scale1(), &x[64..128])
    }

    /// Bit-exact CPU mirror of the GPU `packSnorm4x8` + `dotPacked4x8EXT` E8-DP4A dot product.
    #[inline(always)]
    pub fn dot_128_q8(&self, x: &[f32; 128]) -> f32 {
        dot_e8_group64_q8(&self.g0_codes, self.scale0(), &x[0..64])
            + dot_e8_group64_q8(&self.g1_codes, self.scale1(), &x[64..128])
    }

    #[inline]
    pub fn to_le_bytes(&self) -> [u8; E8_DP4A_PAIR_BYTES] {
        let mut out = [0u8; E8_DP4A_PAIR_BYTES];
        out[0..4].copy_from_slice(&self.scales_f16.to_le_bytes());
        for (i, w) in self.g0_codes.iter().enumerate() {
            let off = 4 + i * 4;
            out[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
        for (i, w) in self.g1_codes.iter().enumerate() {
            let off = 20 + i * 4;
            out[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    #[inline]
    pub fn slice_to_le_bytes(pairs: &[Self]) -> Vec<u8> {
        let mut out = Vec::with_capacity(pairs.len() * E8_DP4A_PAIR_BYTES);
        for p in pairs {
            out.extend_from_slice(&p.to_le_bytes());
        }
        out
    }

    #[inline]
    pub fn from_le_bytes(bytes: &[u8; E8_DP4A_PAIR_BYTES]) -> Self {
        let rd = |idx: usize| -> u32 {
            let chunk: [u8; 4] = bytes[idx * 4..(idx + 1) * 4].try_into().unwrap();
            u32::from_le_bytes(chunk)
        };
        Self {
            scales_f16: rd(0),
            g0_codes: [rd(1), rd(2), rd(3), rd(4)],
            g1_codes: [rd(5), rd(6), rd(7), rd(8)],
        }
    }
}

#[inline(always)]
fn dot_e8_group64_prepared_scalar(codes: &[u32; 4], x_lo: &[i8; 32], x_hi: &[i8; 32]) -> i32 {
    // Aligns 1:1 with `PreparedClifford4Input`:
    //   lane 0 -> `[16*w +  0.. 4]` == `x_lo[8*w + 0..4]`
    //   lane 1 -> `[16*w +  4.. 8]` == `x_hi[8*w + 0..4]`
    //   lane 2 -> `[16*w +  8..12]` == `x_lo[8*w + 4..8]`
    //   lane 3 -> `[16*w + 12..16]` == `x_hi[8*w + 4..8]`
    let mut acc = 0i32;
    for (w_idx, &word) in codes.iter().enumerate() {
        let base = w_idx * 8;
        let q0 = swar_unpack_e8_i8x4(word, 0).to_le_bytes();
        let q1 = swar_unpack_e8_i8x4(word, 2).to_le_bytes();
        let q2 = swar_unpack_e8_i8x4(word, 4).to_le_bytes();
        let q3 = swar_unpack_e8_i8x4(word, 6).to_le_bytes();
        for k in 0..4 {
            acc += (q0[k] as i8 as i32) * (x_lo[base + k] as i32)
                + (q1[k] as i8 as i32) * (x_hi[base + k] as i32)
                + (q2[k] as i8 as i32) * (x_lo[base + 4 + k] as i32)
                + (q3[k] as i8 as i32) * (x_hi[base + 4 + k] as i32);
        }
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_e8_group64_avx2(
    codes_ptr: *const u8,
    xl: core::arch::x86_64::__m256i,
    xh: core::arch::x86_64::__m256i,
    sum_x: i32,
) -> i32 {
    use core::arch::x86_64::*;
    let m03 = _mm_set1_epi8(0x03);
    let ones_16 = _mm256_set1_epi16(1);
    let v = _mm_loadu_si128(codes_ptr as *const __m128i);
    let u0 = _mm_and_si128(v, m03);
    let u1 = _mm_and_si128(_mm_srli_epi16(v, 2), m03);
    let u2 = _mm_and_si128(_mm_srli_epi16(v, 4), m03);
    let u3 = _mm_and_si128(_mm_srli_epi16(v, 6), m03);
    let u_lo = _mm256_set_m128i(_mm_unpackhi_epi32(u0, u2), _mm_unpacklo_epi32(u0, u2));
    let u_hi = _mm256_set_m128i(_mm_unpackhi_epi32(u1, u3), _mm_unpacklo_epi32(u1, u3));
    let sum_u = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_maddubs_epi16(u_lo, xl), ones_16),
        _mm256_madd_epi16(_mm256_maddubs_epi16(u_hi, xh), ones_16),
    );
    let s128 = _mm_add_epi32(
        _mm256_castsi256_si128(sum_u),
        _mm256_extracti128_si256(sum_u, 1),
    );
    let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
    let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
    let dot_u = _mm_cvtsi128_si32(s32);
    (dot_u << 1) - 3 * sum_x
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_row_e8_prepared_avx2(
    row_bytes: &[u8],
    pairs: usize,
    prep: &PreparedClifford4Input,
) -> f32 {
    use core::arch::x86_64::*;
    let mut sum = 0.0f32;
    let base_ptr = row_bytes.as_ptr();
    for p in 0..pairs {
        let p_ptr = base_ptr.add(p * E8_DP4A_PAIR_BYTES);
        let sc_bits = (p_ptr as *const u32).read_unaligned();
        let ws0 = f16_to_f32((sc_bits & 0xFFFF) as u16);
        let ws1 = f16_to_f32((sc_bits >> 16) as u16);
        let g0 = p * 2;
        let xs0 = *prep.scales.get_unchecked(g0);
        if xs0 > 0.0 {
            let xl = _mm256_loadu_si256(prep.q8_lo.get_unchecked(g0).as_ptr() as *const __m256i);
            let xh = _mm256_loadu_si256(prep.q8_hi.get_unchecked(g0).as_ptr() as *const __m256i);
            let a0 =
                dot_e8_group64_avx2(p_ptr.add(4), xl, xh, *prep.q8_sum_x8.get_unchecked(g0) >> 3);
            sum += (a0 as f32) * (ws0 * xs0);
        }
        let g1 = g0 + 1;
        let xs1 = *prep.scales.get_unchecked(g1);
        if xs1 > 0.0 {
            let xl = _mm256_loadu_si256(prep.q8_lo.get_unchecked(g1).as_ptr() as *const __m256i);
            let xh = _mm256_loadu_si256(prep.q8_hi.get_unchecked(g1).as_ptr() as *const __m256i);
            let a1 =
                dot_e8_group64_avx2(p_ptr.add(20), xl, xh, *prep.q8_sum_x8.get_unchecked(g1) >> 3);
            sum += (a1 as f32) * (ws1 * xs1);
        }
    }
    sum
}

/// 4-row register-blocked AVX2 + FMA + F16C E8-DP4A matvec kernel.
/// Reuses `prep.q8_lo` / `prep.q8_hi` once per 4 rows, decodes all 8 FP16 scales in a single
/// hardware `vcvtph2ps`, reduces 4 rows in parallel via `_mm256_hadd_epi32`, and subtracts
/// `3 * sum_x` once per 4 rows (`2 * u - 3`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn matvec_e8_prepared_avx2_fma_f16c(
    bytes: &[u8],
    rows: usize,
    pairs_per_row: usize,
    prep: &PreparedClifford4Input,
    out: &mut [f32],
) {
    use core::arch::x86_64::*;
    let row_bytes = pairs_per_row * E8_DP4A_PAIR_BYTES;
    let m03 = _mm_set1_epi8(0x03);
    let ones_16 = _mm256_set1_epi16(1);
    let base_ptr = bytes.as_ptr();
    let out_ptr = out.as_mut_ptr();

    #[inline(always)]
    unsafe fn unpack_and_madd(
        ptr: *const u8,
        m03: __m128i,
        ones_16: __m256i,
        xl: __m256i,
        xh: __m256i,
    ) -> __m256i {
        let v = _mm_loadu_si128(ptr as *const __m128i);
        let u0 = _mm_and_si128(v, m03);
        let u1 = _mm_and_si128(_mm_srli_epi16(v, 2), m03);
        let u2 = _mm_and_si128(_mm_srli_epi16(v, 4), m03);
        let u3 = _mm_and_si128(_mm_srli_epi16(v, 6), m03);
        let u_lo = _mm256_set_m128i(_mm_unpackhi_epi32(u0, u2), _mm_unpacklo_epi32(u0, u2));
        let u_hi = _mm256_set_m128i(_mm_unpackhi_epi32(u1, u3), _mm_unpacklo_epi32(u1, u3));
        _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_maddubs_epi16(u_lo, xl), ones_16),
            _mm256_madd_epi16(_mm256_maddubs_epi16(u_hi, xh), ones_16),
        )
    }

    let mut r = 0usize;
    while r + 4 <= rows {
        let mut p0 = base_ptr.add(r * row_bytes);
        let mut p1 = p0.add(row_bytes);
        let mut p2 = p1.add(row_bytes);
        let mut p3 = p2.add(row_bytes);
        let mut acc4 = _mm_setzero_ps();

        for p in 0..pairs_per_row {
            if p + 4 < pairs_per_row {
                let pf = 4 * E8_DP4A_PAIR_BYTES;
                _mm_prefetch(p0.add(pf) as *const i8, _MM_HINT_T0);
                _mm_prefetch(p1.add(pf) as *const i8, _MM_HINT_T0);
                _mm_prefetch(p2.add(pf) as *const i8, _MM_HINT_T0);
                _mm_prefetch(p3.add(pf) as *const i8, _MM_HINT_T0);
            }

            let s0 = (p0 as *const i32).read_unaligned();
            let s1 = (p1 as *const i32).read_unaligned();
            let s2 = (p2 as *const i32).read_unaligned();
            let s3 = (p3 as *const i32).read_unaligned();
            let ws8 = _mm256_cvtph_ps(_mm_set_epi32(s3, s2, s1, s0));
            let ws_lo = _mm256_castps256_ps128(ws8);
            let ws_hi = _mm256_extractf128_ps(ws8, 1);

            let g0 = p * 2;
            let xs0 = *prep.scales.get_unchecked(g0);
            if xs0 > 0.0 {
                let xl = _mm256_loadu_si256(prep.q8_lo.get_unchecked(g0).as_ptr() as *const __m256i);
                let xh = _mm256_loadu_si256(prep.q8_hi.get_unchecked(g0).as_ptr() as *const __m256i);
                let sum0 = unpack_and_madd(p0.add(4), m03, ones_16, xl, xh);
                let sum1 = unpack_and_madd(p1.add(4), m03, ones_16, xl, xh);
                let sum2 = unpack_and_madd(p2.add(4), m03, ones_16, xl, xh);
                let sum3 = unpack_and_madd(p3.add(4), m03, ones_16, xl, xh);
                let h01 = _mm256_hadd_epi32(sum0, sum1);
                let h23 = _mm256_hadd_epi32(sum2, sum3);
                let h0123 = _mm256_hadd_epi32(h01, h23);
                let dots4 = _mm_add_epi32(
                    _mm256_castsi256_si128(h0123),
                    _mm256_extracti128_si256(h0123, 1),
                );
                let bias0 = 3 * (*prep.q8_sum_x8.get_unchecked(g0) >> 3);
                let dots4_sub = _mm_sub_epi32(_mm_slli_epi32(dots4, 1), _mm_set1_epi32(bias0));
                let ws0_vec = _mm_shuffle_ps(ws_lo, ws_hi, 0b10_00_10_00);
                acc4 = _mm_fmadd_ps(
                    _mm_cvtepi32_ps(dots4_sub),
                    _mm_mul_ps(ws0_vec, _mm_set1_ps(xs0)),
                    acc4,
                );
            }

            let g1 = g0 + 1;
            let xs1 = *prep.scales.get_unchecked(g1);
            if xs1 > 0.0 {
                let xl = _mm256_loadu_si256(prep.q8_lo.get_unchecked(g1).as_ptr() as *const __m256i);
                let xh = _mm256_loadu_si256(prep.q8_hi.get_unchecked(g1).as_ptr() as *const __m256i);
                let sum0 = unpack_and_madd(p0.add(20), m03, ones_16, xl, xh);
                let sum1 = unpack_and_madd(p1.add(20), m03, ones_16, xl, xh);
                let sum2 = unpack_and_madd(p2.add(20), m03, ones_16, xl, xh);
                let sum3 = unpack_and_madd(p3.add(20), m03, ones_16, xl, xh);
                let h01 = _mm256_hadd_epi32(sum0, sum1);
                let h23 = _mm256_hadd_epi32(sum2, sum3);
                let h0123 = _mm256_hadd_epi32(h01, h23);
                let dots4 = _mm_add_epi32(
                    _mm256_castsi256_si128(h0123),
                    _mm256_extracti128_si256(h0123, 1),
                );
                let bias1 = 3 * (*prep.q8_sum_x8.get_unchecked(g1) >> 3);
                let dots4_sub = _mm_sub_epi32(_mm_slli_epi32(dots4, 1), _mm_set1_epi32(bias1));
                let ws1_vec = _mm_shuffle_ps(ws_lo, ws_hi, 0b11_01_11_01);
                acc4 = _mm_fmadd_ps(
                    _mm_cvtepi32_ps(dots4_sub),
                    _mm_mul_ps(ws1_vec, _mm_set1_ps(xs1)),
                    acc4,
                );
            }

            p0 = p0.add(E8_DP4A_PAIR_BYTES);
            p1 = p1.add(E8_DP4A_PAIR_BYTES);
            p2 = p2.add(E8_DP4A_PAIR_BYTES);
            p3 = p3.add(E8_DP4A_PAIR_BYTES);
        }

        _mm_storeu_ps(out_ptr.add(r), acc4);
        r += 4;
    }

    while r < rows {
        let row_slice = &bytes[r * row_bytes..(r + 1) * row_bytes];
        *out_ptr.add(r) = dot_row_e8_prepared_avx2(row_slice, pairs_per_row, prep);
        r += 1;
    }
}

/// Evaluates `y = W * x` for an E8-DP4A packed row slice using a pre-quantized
/// `PreparedClifford4Input` activation vector (zero activation re-quantization!),
/// automatically dispatching to AVX2 `vpmaddubsw` when supported by the host CPU.
#[inline]
pub fn dot_row_e8_dp4a_prepared(row_bytes: &[u8], prep: &PreparedClifford4Input) -> f32 {
    let pairs = prep.padded_cols / E8_DP4A_PAIR_WEIGHTS;
    assert_eq!(
        row_bytes.len(),
        pairs * E8_DP4A_PAIR_BYTES,
        "row_bytes length mismatch for E8-DP4A"
    );
    let groups = pairs * 2;
    assert!(
        prep.scales.len() >= groups
            && prep.q8_lo.len() >= groups
            && prep.q8_hi.len() >= groups
            && prep.q8_sum_x8.len() >= groups,
        "PreparedClifford4Input buffer length too short for {} groups",
        groups
    );
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { dot_row_e8_prepared_avx2(row_bytes, pairs, prep) };
        }
    }
    let mut sum = 0.0f32;
    for p in 0..pairs {
        let off = p * E8_DP4A_PAIR_BYTES;
        let blk = E8Dp4aPair128::from_le_bytes(
            row_bytes[off..off + E8_DP4A_PAIR_BYTES].try_into().unwrap(),
        );
        let g0_idx = p * 2;
        let g1_idx = g0_idx + 1;
        let a0 =
            dot_e8_group64_prepared_scalar(&blk.g0_codes, &prep.q8_lo[g0_idx], &prep.q8_hi[g0_idx]);
        let a1 =
            dot_e8_group64_prepared_scalar(&blk.g1_codes, &prep.q8_lo[g1_idx], &prep.q8_hi[g1_idx]);
        sum += (a0 as f32) * (blk.scale0() * prep.scales[g0_idx])
            + (a1 as f32) * (blk.scale1() * prep.scales[g1_idx]);
    }
    sum
}

/// Evaluates `out = W * x_prep` over a packed E8-DP4A matrix (`rows x padded_cols`),
/// using 4-row register-blocked AVX2 + FMA + F16C when supported by the host CPU.
pub fn matvec_e8_dp4a_prepared(
    weights_bytes: &[u8],
    rows: usize,
    prep: &PreparedClifford4Input,
    out: &mut [f32],
) {
    let pairs_per_row = prep.padded_cols / E8_DP4A_PAIR_WEIGHTS;
    let row_bytes = pairs_per_row * E8_DP4A_PAIR_BYTES;
    let groups = pairs_per_row * 2;
    assert!(weights_bytes.len() >= rows * row_bytes);
    assert!(out.len() >= rows);
    assert!(
        prep.scales.len() >= groups
            && prep.q8_lo.len() >= groups
            && prep.q8_hi.len() >= groups
            && prep.q8_sum_x8.len() >= groups,
        "PreparedClifford4Input buffer length too short for {} groups",
        groups
    );
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            unsafe {
                matvec_e8_prepared_avx2_fma_f16c(weights_bytes, rows, pairs_per_row, prep, out);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            for r in 0..rows {
                let slice = &weights_bytes[r * row_bytes..(r + 1) * row_bytes];
                out[r] = unsafe { dot_row_e8_prepared_avx2(slice, pairs_per_row, prep) };
            }
            return;
        }
    }
    for r in 0..rows {
        let slice = &weights_bytes[r * row_bytes..(r + 1) * row_bytes];
        out[r] = dot_row_e8_dp4a_prepared(slice, prep);
    }
}

/// Convenience matrix-vector multiply over packed E8-DP4A bytes using raw pre-rotated FP32 activations.
pub fn matvec_e8_dp4a_bytes_prerotated(
    weights_bytes: &[u8],
    rows: usize,
    padded_cols: usize,
    x_rot: &[f32],
    out: &mut [f32],
) {
    assert_eq!(x_rot.len(), padded_cols);
    let prep = PreparedClifford4Input::from_prerotated(&x_rot[..padded_cols]);
    matvec_e8_dp4a_prepared(weights_bytes, rows, &prep, out);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::versor::DyadicWalshVersor;

    #[test]
    fn test_swar_e8_unpack_exact_all_four_codes() {
        // Test every combination of u in {0, 1, 2, 3} across all 4 byte lanes & 4 shifts
        let mut word = 0u32;
        for k in 0..4u32 {
            // byte k holds (q0=k, q1=(k+1)%4, q2=(k+2)%4, q3=(k+3)%4)
            let q0 = k & 3;
            let q1 = (k + 1) & 3;
            let q2 = (k + 2) & 3;
            let q3 = (k + 3) & 3;
            let byte = q0 | (q1 << 2) | (q2 << 4) | (q3 << 6);
            word |= byte << (k * 8);
        }
        for shift_idx in 0..4u32 {
            let unpacked = swar_unpack_e8_i8x4(word, shift_idx * 2).to_le_bytes();
            for k in 0..4u32 {
                let q = (k + shift_idx) & 3;
                let expected = (2 * (q as i32) - 3) as i8;
                assert_eq!(unpacked[k as usize] as i8, expected);
            }
        }
    }

    #[test]
    fn test_e8_dp4a_roundtrip_cosine_and_prepared_parity() {
        let mut state: u64 = 0x5645_5253_4F52_E801;
        let mut next_gauss = || -> f32 {
            // Box-Muller / Irwin-Hall 12-uniform approximate N(0, 1)
            let mut s = 0.0f32;
            for _ in 0..12 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                s += (state & 0xFFFF) as f32 / 65535.0;
            }
            s - 6.0
        };

        let mut w = [0.0f32; 128];
        let mut x = [0.0f32; 128];
        for i in 0..128 {
            w[i] = next_gauss();
            x[i] = next_gauss();
        }
        let versor = DyadicWalshVersor::new(128, 0xCAFE_BABE);
        versor.apply_in_place(&mut w);
        versor.apply_in_place(&mut x);

        let pair = E8Dp4aPair128::pack_128_refined(&w);
        let mut w_hat = [0.0f32; 128];
        pair.unpack_128(&mut w_hat);

        let mut dot = 0.0f64;
        let mut n1 = 0.0f64;
        let mut n2 = 0.0f64;
        for i in 0..128 {
            dot += (w[i] as f64) * (w_hat[i] as f64);
            n1 += (w[i] as f64) * (w[i] as f64);
            n2 += (w_hat[i] as f64) * (w_hat[i] as f64);
        }
        let cos = dot / (n1.sqrt() * n2.sqrt());
        assert!(cos > 0.935, "E8-DP4A 2.25 bpw cosine too low: {}", cos);

        // Exact parity between `dot_128_q8` and `dot_row_e8_dp4a_prepared`
        let prep = PreparedClifford4Input::from_prerotated(&x);
        let bytes = pair.to_le_bytes();
        let d_direct = pair.dot_128_q8(&x);
        let d_prep = dot_row_e8_dp4a_prepared(&bytes, &prep);
        assert!(
            (d_direct - d_prep).abs() < 1e-4,
            "Prepared parity mismatch: {} vs {}",
            d_direct,
            d_prep
        );

        // Verify exact FP32 dot matches unpacked dot product
        let dot_f32_direct = pair.dot_128_f32(&x);
        let dot_f32_ref: f32 = w_hat.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        assert!((dot_f32_direct - dot_f32_ref).abs() < 1e-4);
    }

    #[test]
    fn test_e8_dp4a_d8_parity_under_outliers_and_matvec_api() {
        // 1. Extreme clamped outlier pattern that previously broke D8 even-sum parity
        let mut w_out = [0.0f32; 128];
        for blk in 0..16 {
            w_out[blk * 8] = 100.0;
            w_out[blk * 8 + 1] = 100.0;
            w_out[blk * 8 + 2] = 100.0;
        }
        let pair_out = E8Dp4aPair128::pack_128_refined(&w_out);
        for codes in [&pair_out.g0_codes, &pair_out.g1_codes] {
            let mut q = [0i32; 64];
            for (j, &word) in codes.iter().enumerate() {
                let base = j * 16;
                for shift in 0..4u32 {
                    let bytes = swar_unpack_e8_i8x4(word, shift * 2).to_le_bytes();
                    for k in 0..4 {
                        let signed = bytes[k] as i8 as i32; // in {-3, -1, +1, +3}
                        q[base + (shift as usize) * 4 + k] = (signed - 1) / 2; // in {-2, -1, 0, +1}
                    }
                }
            }
            for blk in 0..8 {
                let sum: i32 = q[blk * 8..(blk + 1) * 8].iter().sum();
                assert_eq!(
                    sum & 1,
                    0,
                    "Block {blk} violated D8 even-sum parity (sum = {sum})"
                );
            }
        }

        // 2. Zero-weight block reconstructs to exact 0.0
        let zero_pair = E8Dp4aPair128::pack_128_refined(&[0.0f32; 128]);
        let mut zero_out = [1.0f32; 128];
        zero_pair.unpack_128(&mut zero_out);
        assert!(zero_out.iter().all(|&v| v == 0.0));

        // 3. Multi-row, multi-pair matvec_e8_dp4a_bytes_prerotated & slice_to_le_bytes parity
        let rows = 4usize;
        let cols = 256usize;
        let mut pairs = Vec::with_capacity(rows * 2);
        for r in 0..rows {
            for p in 0..2 {
                let mut blk = [0.0f32; 128];
                for (i, dst) in blk.iter_mut().enumerate() {
                    let t = ((r * 2 + p) * 128 + i) as f32 * 0.13;
                    *dst = t.sin() * 0.8 + (t * 0.37).cos() * 0.4;
                }
                pairs.push(E8Dp4aPair128::pack_128_refined(&blk));
            }
        }
        let bytes = E8Dp4aPair128::slice_to_le_bytes(&pairs);
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.09).cos()).collect();
        let mut out_mv = vec![0.0f32; rows];
        matvec_e8_dp4a_bytes_prerotated(&bytes, rows, cols, &x, &mut out_mv);
        for r in 0..rows {
            let x0: &[f32; 128] = x[0..128].try_into().unwrap();
            let x1: &[f32; 128] = x[128..256].try_into().unwrap();
            let expected = pairs[r * 2].dot_128_q8(x0) + pairs[r * 2 + 1].dot_128_q8(x1);
            assert!((out_mv[r] - expected).abs() < 1e-4);
        }
    }

    #[test]
    fn test_e8_dp4a_avx2_matches_scalar_reference() {
        let mut s: u64 = 0xE8A7_2026_1234_5678;
        let mut next = || -> f32 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };
        for &cols in &[128usize, 512, 2048] {
            for &rows in &[1usize, 3, 4, 7, 13] {
                let mut w = vec![0.0f32; rows * cols];
                for v in &mut w {
                    *v = next();
                }
                let mut x = vec![0.0f32; cols];
                for (i, v) in x.iter_mut().enumerate() {
                    *v = if cols >= 256 && (64..128).contains(&i) {
                        0.0
                    } else {
                        next() * 3.0
                    };
                }
                let mut packed = Vec::with_capacity((rows * cols / 128) * E8_DP4A_PAIR_BYTES);
                for chunk in w.chunks_exact(128) {
                    let arr: &[f32; 128] = chunk.try_into().unwrap();
                    packed.extend_from_slice(&E8Dp4aPair128::pack_128_refined(arr).to_le_bytes());
                }
                let prep = PreparedClifford4Input::from_prerotated(&x);
                let mut out_mv = vec![0.0f32; rows];
                matvec_e8_dp4a_prepared(&packed, rows, &prep, &mut out_mv);
                let row_b = (cols / 128) * E8_DP4A_PAIR_BYTES;
                for r in 0..rows {
                    let rb = &packed[r * row_b..(r + 1) * row_b];
                    let mut ref_scalar = 0.0f32;
                    for p in 0..(cols / 128) {
                        let off = p * E8_DP4A_PAIR_BYTES;
                        let blk = E8Dp4aPair128::from_le_bytes(
                            rb[off..off + E8_DP4A_PAIR_BYTES].try_into().unwrap(),
                        );
                        let g0 = p * 2;
                        let g1 = g0 + 1;
                        let a0 = dot_e8_group64_prepared_scalar(
                            &blk.g0_codes,
                            &prep.q8_lo[g0],
                            &prep.q8_hi[g0],
                        );
                        let a1 = dot_e8_group64_prepared_scalar(
                            &blk.g1_codes,
                            &prep.q8_lo[g1],
                            &prep.q8_hi[g1],
                        );
                        ref_scalar += (a0 as f32) * (blk.scale0() * prep.scales[g0])
                            + (a1 as f32) * (blk.scale1() * prep.scales[g1]);
                    }
                    let d_row = dot_row_e8_dp4a_prepared(rb, &prep);
                    assert!(
                        (d_row - ref_scalar).abs() < 1e-3,
                        "AVX2 row mismatch cols={cols} r={r}: {d_row} vs {ref_scalar}"
                    );
                    assert!(
                        (out_mv[r] - ref_scalar).abs() < 1e-3,
                        "AVX2 matvec4 mismatch cols={cols} r={r}: {} vs {ref_scalar}",
                        out_mv[r]
                    );
                }
            }
        }
    }
}
