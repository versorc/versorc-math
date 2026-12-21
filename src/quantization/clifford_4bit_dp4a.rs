// ============================================================================
// VERSORC-MATH: CLIFFORD4-SYM-DP4A 4.25 BPW HARDWARE INT8 DOT-PRODUCT QUANTIZER
// License: Apache-2.0
//
// Group-64 symmetric offset-8 INT4 (q in [-8..+7]) paired with Dyadic Walsh-
// Hadamard Versor rotation and Vulkan `VK_KHR_shader_integer_dot_product`
// (`dotPacked4x8EXT` / SM 6.1+ hardware INT8 DP4A):
//   - 128 weights per pair block = 68 bytes (17 x u32) = 4.2500 bpw exactly
//   - -5.6% smaller than VrcAsym64 (4.50 bpw) with ~3x lower MSE than Clifford3
//   - Layout:
//       * scales_f16: u32 (lo16 = group 0 IEEE-754 FP16 scale, hi16 = group 1 FP16)
//       * g{0,1}_nibbles: [u32; 8] — word j holds 8 consecutive weights w[8j..8j+7]:
//           byte k (0..3) low nibble  = (q[8j + k]     + 8) & 0xF
//           byte k (0..3) high nibble = (q[8j + 4 + k] + 8) & 0xF
//     On GPU, unpacking 8 signed i8 weights into two i8x4 words takes only:
//       s_lo = ((v & 0x0F0F0F0F) + 0x78787878) ^ 0x80808080
//       s_hi = (((v >> 4) & 0x0F0F0F0F) + 0x78787878) ^ 0x80808080
//     followed directly by 2x `dotPacked4x8EXT` (zero x_sum, zero m_bias).
// ============================================================================

pub const CLIFFORD4_DP4A_PAIR_WEIGHTS: usize = 128;
pub const CLIFFORD4_DP4A_GROUP_SIZE: usize = 64;
pub const CLIFFORD4_DP4A_PAIR_BYTES: usize = 68;
pub const CLIFFORD4_DP4A_PAIR_U32S: usize = 17;

/// IEEE-754 binary32 -> binary16 (round-to-nearest-even, finite overflow clamped to max finite f16).
#[inline(always)]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        if mant != 0 {
            return sign | 0x7E00 | ((mant >> 13) as u16); // quiet NaN
        }
        return sign | 0x7C00; // Inf
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7BFF; // clamp finite overflow to max finite f16 (65504.0)
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        // Subnormal binary16: align 24-bit significand (1.mant) with exact RNE + sticky bit.
        let full_mant = mant | 0x0080_0000;
        let shift = (14 - new_exp) as u32; // in 14..=24
        let q = full_mant >> shift;
        let rem = full_mant & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let round_up = u32::from(rem > half || (rem == half && (q & 1) != 0));
        // Carry from 0x03FF -> 0x0400 seamlessly produces smallest normal (exp=1, mant=0).
        return sign | (q + round_up) as u16;
    }
    // Normal binary16 with exact round-to-nearest-even bias (0x0FFF + lsb).
    let round_bias = 0x0FFF + ((mant >> 13) & 1);
    let rounded = mant + round_bias;
    if (rounded & 0x0080_0000) != 0 {
        let e = new_exp + 1;
        if e >= 31 {
            return sign | 0x7BFF;
        }
        sign | ((e as u16) << 10)
    } else {
        sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
    }
}

/// IEEE-754 binary16 -> binary32.
#[inline(always)]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (mant << 13))
}

/// Packed 128-weight (2 x 64-weight group) Clifford4-Sym-DP4A block (68 bytes = 4.25 bpw).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Clifford4Dp4aPair128 {
    /// Low 16 bits: IEEE-754 FP16 scale for group 0 (weights 0..63).
    /// High 16 bits: IEEE-754 FP16 scale for group 1 (weights 64..127).
    pub scales_f16: u32,
    /// Group 0: 64 x 4-bit offset-8 weights packed for DP4A `dotPacked4x8EXT`.
    pub g0_nibbles: [u32; 8],
    /// Group 1: 64 x 4-bit offset-8 weights packed for DP4A `dotPacked4x8EXT`.
    pub g1_nibbles: [u32; 8],
}

const _: () = assert!(std::mem::size_of::<Clifford4Dp4aPair128>() == CLIFFORD4_DP4A_PAIR_BYTES);

#[inline]
fn quantize_group64_step(w: &[f32; 64], alpha: f32) -> ([i8; 64], f32) {
    let inv_a = if alpha > 1e-12 { 1.0 / alpha } else { 0.0 };
    let mut q = [0i8; 64];
    let mut dot_wq = 0.0f32;
    let mut norm_q_sq = 0.0f32;
    for i in 0..64 {
        let qi = (w[i] * inv_a).round().clamp(-8.0, 7.0) as i8;
        q[i] = qi;
        let qf = qi as f32;
        dot_wq += w[i] * qf;
        norm_q_sq += qf * qf;
    }
    let next_alpha = if norm_q_sq > 1e-12 {
        (dot_wq / norm_q_sq).max(1e-8)
    } else {
        alpha
    };
    (q, next_alpha)
}

#[inline]
fn group64_q_sse(w: &[f32; 64], q: &[i8; 64], scale: f32) -> f32 {
    let mut sse = 0.0f32;
    for i in 0..64 {
        let d = w[i] - (q[i] as f32) * scale;
        sse += d * d;
    }
    sse
}

fn pack_group64_refined(w: &[f32; 64]) -> (u16, [u32; 8]) {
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
        return (0, [0x8888_8888u32; 8]);
    }
    let rms = (sum_sq / 64.0).sqrt().max(1e-8);

    // Multi-initialization: (1) range-covering max_abs/7.5, (2-3) Gaussian clip ~2.75/2.35*rms/7.5
    let init_scales = [
        (max_abs / 7.5).max(1e-8),
        ((rms * 2.75) / 7.5).max(1e-8),
        ((rms * 2.35) / 7.5).max(1e-8),
    ];

    let mut best_sse = f32::INFINITY;
    let mut best_f16 = 0u16;
    let mut best_q = [0i8; 64];

    for &init_a in &init_scales {
        let (q1, a1) = quantize_group64_step(w, init_a);
        let f1 = f32_to_f16(a1);
        let s1 = f16_to_f32(f1);
        let sse1 = group64_q_sse(w, &q1, s1);
        if sse1 < best_sse {
            best_sse = sse1;
            best_f16 = f1;
            best_q = q1;
        }

        let (q2, a2) = quantize_group64_step(w, a1);
        let f2 = f32_to_f16(a2);
        let s2 = f16_to_f32(f2);
        let sse2 = group64_q_sse(w, &q2, s2);
        if sse2 < best_sse {
            best_sse = sse2;
            best_f16 = f2;
            best_q = q2;
        }

        if s2 > 0.0 {
            let (q3, _) = quantize_group64_step(w, s2);
            let sse3 = group64_q_sse(w, &q3, s2);
            if sse3 < best_sse {
                best_sse = sse3;
                best_f16 = f2;
                best_q = q3;
            }
        }
    }

    let mut nibbles = [0u32; 8];
    for (j, slot) in nibbles.iter_mut().enumerate() {
        let base = j * 8;
        let mut word = 0u32;
        for k in 0..4 {
            let u_lo = ((best_q[base + k] as i32 + 8) & 0xF) as u32;
            let u_hi = ((best_q[base + 4 + k] as i32 + 8) & 0xF) as u32;
            word |= (u_lo | (u_hi << 4)) << (k * 8);
        }
        *slot = word;
    }

    (best_f16, nibbles)
}

#[inline(always)]
fn dot_group64_f32(nibbles: &[u32; 8], scale: f32, x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (j, &v) in nibbles.iter().enumerate() {
        let base = j * 8;
        for k in 0..4 {
            let byte = (v >> (k * 8)) & 0xFF;
            let q_lo = ((byte & 0xF) as i32 - 8) as f32;
            let q_hi = (((byte >> 4) & 0xF) as i32 - 8) as f32;
            acc += q_lo * x[base + k] + q_hi * x[base + 4 + k];
        }
    }
    acc * scale
}

/// Bit-exact CPU mirror of the GPU `packSnorm4x8` + `dotPacked4x8EXT` path.
#[inline(always)]
fn dot_group64_q8(nibbles: &[u32; 8], w_scale: f32, x: &[f32]) -> f32 {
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

    for (j, &v) in nibbles.iter().enumerate() {
        let base = j * 8;
        for k in 0..4 {
            let byte = (v >> (k * 8)) & 0xFF;
            let q_lo = (byte & 0xF) as i32 - 8;
            let q_hi = ((byte >> 4) & 0xF) as i32 - 8;
            let x_lo = ((x[base + k] * inv_m).clamp(-1.0, 1.0) * 127.0).round() as i32;
            let x_hi = ((x[base + 4 + k] * inv_m).clamp(-1.0, 1.0) * 127.0).round() as i32;
            acc_i += q_lo * x_lo + q_hi * x_hi;
        }
    }
    (acc_i as f32) * (w_scale * x_scale)
}

impl Clifford4Dp4aPair128 {
    /// Packs 128 rotated weights into 68 bytes (`4.25 bpw`) via multi-init 2-step ALS.
    pub fn pack_128_refined(weights: &[f32; 128]) -> Self {
        let g0: &[f32; 64] = weights[0..64].try_into().unwrap();
        let g1: &[f32; 64] = weights[64..128].try_into().unwrap();
        let (f0, g0_nibbles) = pack_group64_refined(g0);
        let (f1, g1_nibbles) = pack_group64_refined(g1);
        Self {
            scales_f16: (f0 as u32) | ((f1 as u32) << 16),
            g0_nibbles,
            g1_nibbles,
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
        for j in 0..8 {
            let v0 = self.g0_nibbles[j];
            let v1 = self.g1_nibbles[j];
            let base = j * 8;
            for k in 0..4 {
                let b0 = (v0 >> (k * 8)) & 0xFF;
                out[base + k] = ((b0 & 0xF) as i32 - 8) as f32 * s0;
                out[base + 4 + k] = (((b0 >> 4) & 0xF) as i32 - 8) as f32 * s0;

                let b1 = (v1 >> (k * 8)) & 0xFF;
                out[64 + base + k] = ((b1 & 0xF) as i32 - 8) as f32 * s1;
                out[64 + base + 4 + k] = (((b1 >> 4) & 0xF) as i32 - 8) as f32 * s1;
            }
        }
    }

    /// Exact FP32 dot product against 128 pre-rotated activations.
    #[inline(always)]
    pub fn dot_128_f32(&self, x: &[f32; 128]) -> f32 {
        dot_group64_f32(&self.g0_nibbles, self.scale0(), &x[0..64])
            + dot_group64_f32(&self.g1_nibbles, self.scale1(), &x[64..128])
    }

    /// Quantized Q8_0 DP4A-mirror dot product against 128 pre-rotated activations.
    #[inline(always)]
    pub fn dot_128_q8(&self, x: &[f32; 128]) -> f32 {
        dot_group64_q8(&self.g0_nibbles, self.scale0(), &x[0..64])
            + dot_group64_q8(&self.g1_nibbles, self.scale1(), &x[64..128])
    }

    /// Serializes this 68-byte block to little-endian bytes.
    #[inline]
    pub fn to_le_bytes(&self) -> [u8; CLIFFORD4_DP4A_PAIR_BYTES] {
        let mut out = [0u8; CLIFFORD4_DP4A_PAIR_BYTES];
        out[0..4].copy_from_slice(&self.scales_f16.to_le_bytes());
        for (i, w) in self.g0_nibbles.iter().enumerate() {
            let off = 4 + i * 4;
            out[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
        for (i, w) in self.g1_nibbles.iter().enumerate() {
            let off = 36 + i * 4;
            out[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    /// Deserializes a 68-byte block from arbitrarily aligned little-endian bytes.
    #[inline]
    pub fn from_le_bytes(bytes: &[u8; CLIFFORD4_DP4A_PAIR_BYTES]) -> Self {
        let rd = |idx: usize| -> u32 {
            let chunk: [u8; 4] = bytes[idx * 4..(idx + 1) * 4].try_into().unwrap();
            u32::from_le_bytes(chunk)
        };
        Self {
            scales_f16: rd(0),
            g0_nibbles: [rd(1), rd(2), rd(3), rd(4), rd(5), rd(6), rd(7), rd(8)],
            g1_nibbles: [
                rd(9),
                rd(10),
                rd(11),
                rd(12),
                rd(13),
                rd(14),
                rd(15),
                rd(16),
            ],
        }
    }

    /// Serializes a slice of pairs into a contiguous byte buffer.
    pub fn slice_to_le_bytes(slice: &[Self]) -> Vec<u8> {
        let mut out = Vec::with_capacity(slice.len() * CLIFFORD4_DP4A_PAIR_BYTES);
        for p in slice {
            out.extend_from_slice(&p.to_le_bytes());
        }
        out
    }
}

/// Pre-quantized Q8_0 activation vector laid out 1:1 with `Clifford4Dp4aPair128` nibble lanes
/// for zero-shuffle x86-64 AVX2 `vpmaddubsw` (`_mm256_maddubs_epi16`) host matvec execution.
///
/// For each 64-element group `g`, `q8_lo[g]` holds the 32 signed INT8 activations aligned with
/// the low nibbles of `g_nibbles[0..8]` (`[0..4, 8..12, ..., 56..60]`), and `q8_hi[g]` holds
/// the 32 signed INT8 activations aligned with the high nibbles (`[4..8, 12..16, ..., 60..64]`).
#[derive(Debug, Clone)]
pub struct PreparedClifford4Input {
    pub padded_cols: usize,
    pub q8_lo: Vec<[i8; 32]>,
    pub q8_hi: Vec<[i8; 32]>,
    pub q8_sum_x8: Vec<i32>,
    pub scales: Vec<f32>,
}

impl PreparedClifford4Input {
    /// Quantizes a pre-rotated `x_rot` vector once so it can be reused across all rows and
    /// all cold DRAM experts in a layer (`O(cols)` instead of `O(rows * cols)`).
    pub fn from_prerotated(x_rot: &[f32]) -> Self {
        assert!(x_rot.len().is_multiple_of(CLIFFORD4_DP4A_PAIR_WEIGHTS));
        let n_groups = x_rot.len() / CLIFFORD4_DP4A_GROUP_SIZE;
        let mut q8_lo = vec![[0i8; 32]; n_groups];
        let mut q8_hi = vec![[0i8; 32]; n_groups];
        let mut q8_sum_x8 = vec![0i32; n_groups];
        let mut scales = vec![0.0f32; n_groups];

        for g in 0..n_groups {
            let xg = &x_rot[g * 64..(g + 1) * 64];
            let mut max_abs = 0.0f32;
            for &v in xg {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            if max_abs <= 1e-12 {
                continue;
            }
            let inv_m = 1.0 / max_abs;
            scales[g] = max_abs * (1.0 / 127.0);
            let mut sum_i = 0i32;
            for j in 0..8 {
                let base = j * 8;
                let dst = j * 4;
                for k in 0..4 {
                    let ql = ((xg[base + k] * inv_m).clamp(-1.0, 1.0) * 127.0).round() as i32;
                    let qh = ((xg[base + 4 + k] * inv_m).clamp(-1.0, 1.0) * 127.0).round() as i32;
                    q8_lo[g][dst + k] = ql as i8;
                    q8_hi[g][dst + k] = qh as i8;
                    sum_i += ql + qh;
                }
            }
            q8_sum_x8[g] = sum_i * 8;
        }

        Self {
            padded_cols: x_rot.len(),
            q8_lo,
            q8_hi,
            q8_sum_x8,
            scales,
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dot_row_clifford4_prepared_avx2(
    row_bytes: &[u8],
    pairs_per_row: usize,
    prep: &PreparedClifford4Input,
) -> f32 {
    use core::arch::x86_64::*;
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones_16 = _mm256_set1_epi16(1);
    let mut acc_f = 0.0f32;
    let base_ptr = row_bytes.as_ptr();

    for p in 0..pairs_per_row {
        let p_ptr = base_ptr.add(p * CLIFFORD4_DP4A_PAIR_BYTES);
        let scales_u32 = u32::from_le_bytes(*(p_ptr as *const [u8; 4]));
        let w_s0 = f16_to_f32((scales_u32 & 0xFFFF) as u16);
        let w_s1 = f16_to_f32((scales_u32 >> 16) as u16);

        let g0 = p * 2;
        let g1 = g0 + 1;

        // Group 0: 32 bytes = 64 offset-8 INT4 nibbles
        let x_s0 = *prep.scales.get_unchecked(g0);
        if x_s0 > 0.0 {
            let w0 = _mm256_loadu_si256(p_ptr.add(4) as *const __m256i);
            let u_lo = _mm256_and_si256(w0, mask_0f);
            let u_hi = _mm256_and_si256(_mm256_srli_epi16(w0, 4), mask_0f);
            let xl = _mm256_loadu_si256(prep.q8_lo.get_unchecked(g0).as_ptr() as *const __m256i);
            let xh = _mm256_loadu_si256(prep.q8_hi.get_unchecked(g0).as_ptr() as *const __m256i);
            let prod_lo = _mm256_maddubs_epi16(u_lo, xl);
            let prod_hi = _mm256_maddubs_epi16(u_hi, xh);
            let sum32 = _mm256_add_epi32(
                _mm256_madd_epi16(prod_lo, ones_16),
                _mm256_madd_epi16(prod_hi, ones_16),
            );
            let hi128 = _mm256_extracti128_si256(sum32, 1);
            let lo128 = _mm256_castsi256_si128(sum32);
            let s4 = _mm_add_epi32(lo128, hi128);
            let s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0b01_00_11_10));
            let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0b10_11_00_01));
            let dot_i = _mm_cvtsi128_si32(s1) - *prep.q8_sum_x8.get_unchecked(g0);
            acc_f += (dot_i as f32) * (w_s0 * x_s0);
        }

        // Group 1: 32 bytes = 64 offset-8 INT4 nibbles
        let x_s1 = *prep.scales.get_unchecked(g1);
        if x_s1 > 0.0 {
            let w1 = _mm256_loadu_si256(p_ptr.add(36) as *const __m256i);
            let u_lo = _mm256_and_si256(w1, mask_0f);
            let u_hi = _mm256_and_si256(_mm256_srli_epi16(w1, 4), mask_0f);
            let xl = _mm256_loadu_si256(prep.q8_lo.get_unchecked(g1).as_ptr() as *const __m256i);
            let xh = _mm256_loadu_si256(prep.q8_hi.get_unchecked(g1).as_ptr() as *const __m256i);
            let prod_lo = _mm256_maddubs_epi16(u_lo, xl);
            let prod_hi = _mm256_maddubs_epi16(u_hi, xh);
            let sum32 = _mm256_add_epi32(
                _mm256_madd_epi16(prod_lo, ones_16),
                _mm256_madd_epi16(prod_hi, ones_16),
            );
            let hi128 = _mm256_extracti128_si256(sum32, 1);
            let lo128 = _mm256_castsi256_si128(sum32);
            let s4 = _mm_add_epi32(lo128, hi128);
            let s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0b01_00_11_10));
            let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0b10_11_00_01));
            let dot_i = _mm_cvtsi128_si32(s1) - *prep.q8_sum_x8.get_unchecked(g1);
            acc_f += (dot_i as f32) * (w_s1 * x_s1);
        }
    }
    acc_f
}

#[inline]
fn dot_row_clifford4_prepared_scalar(
    row_bytes: &[u8],
    pairs_per_row: usize,
    prep: &PreparedClifford4Input,
) -> f32 {
    let mut acc_f = 0.0f32;
    for p in 0..pairs_per_row {
        let off = p * CLIFFORD4_DP4A_PAIR_BYTES;
        let scales_u32 = u32::from_le_bytes(row_bytes[off..off + 4].try_into().unwrap());
        let w_scales = [
            f16_to_f32((scales_u32 & 0xFFFF) as u16),
            f16_to_f32((scales_u32 >> 16) as u16),
        ];
        for half in 0..2 {
            let g = p * 2 + half;
            let xs = prep.scales[g];
            if xs <= 0.0 {
                continue;
            }
            let g_bytes = &row_bytes[off + 4 + half * 32..off + 4 + (half + 1) * 32];
            let xl = &prep.q8_lo[g];
            let xh = &prep.q8_hi[g];
            let mut sum_i = 0i32;
            for i in 0..32 {
                let b = g_bytes[i];
                let u_lo = (b & 0x0F) as i32;
                let u_hi = ((b >> 4) & 0x0F) as i32;
                sum_i += u_lo * (xl[i] as i32) + u_hi * (xh[i] as i32);
            }
            acc_f += ((sum_i - prep.q8_sum_x8[g]) as f32) * (w_scales[half] * xs);
        }
    }
    acc_f
}

/// Evaluates a single packed `Clifford4-Sym-DP4A` row against a pre-quantized input vector,
/// automatically dispatching to AVX2 `vpmaddubsw` when supported by the host CPU.
#[inline]
pub fn dot_row_clifford4_dp4a_prepared(
    row_bytes: &[u8],
    pairs_per_row: usize,
    prep: &PreparedClifford4Input,
) -> f32 {
    assert_eq!(
        row_bytes.len(),
        pairs_per_row * CLIFFORD4_DP4A_PAIR_BYTES,
        "row_bytes length mismatch for Clifford4-DP4A"
    );
    let groups = pairs_per_row * 2;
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
            return unsafe { dot_row_clifford4_prepared_avx2(row_bytes, pairs_per_row, prep) };
        }
    }
    dot_row_clifford4_prepared_scalar(row_bytes, pairs_per_row, prep)
}

/// 4-row register-blocked AVX2 + FMA + F16C matvec kernel.
///
/// Reuses `prep.q8_lo` / `prep.q8_hi` once per 4 rows, decodes all 8 FP16 scales in a single
/// hardware `vcvtph2ps` instruction, reduces 4 rows in parallel with `_mm256_hadd_epi32`,
/// and keeps the entire row loop inside one `#[target_feature]` boundary (zero per-row `vzeroupper`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn matvec_clifford4_prepared_avx2_fma_f16c(
    bytes: &[u8],
    rows: usize,
    pairs_per_row: usize,
    prep: &PreparedClifford4Input,
    out: &mut [f32],
) {
    use core::arch::x86_64::*;
    let row_bytes = pairs_per_row * CLIFFORD4_DP4A_PAIR_BYTES;
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones_16 = _mm256_set1_epi16(1);
    let base_ptr = bytes.as_ptr();
    let out_ptr = out.as_mut_ptr();

    let mut r = 0usize;
    while r + 4 <= rows {
        let mut p0 = base_ptr.add(r * row_bytes);
        let mut p1 = p0.add(row_bytes);
        let mut p2 = p1.add(row_bytes);
        let mut p3 = p2.add(row_bytes);
        let mut acc4 = _mm_setzero_ps();

        for p in 0..pairs_per_row {
            // Prefetch 2 pairs (136 B) ahead for each of the 4 concurrent DDR5 streams
            if p + 2 < pairs_per_row {
                let pf = 2 * CLIFFORD4_DP4A_PAIR_BYTES;
                _mm_prefetch(p0.add(pf) as *const i8, _MM_HINT_T0);
                _mm_prefetch(p1.add(pf) as *const i8, _MM_HINT_T0);
                _mm_prefetch(p2.add(pf) as *const i8, _MM_HINT_T0);
                _mm_prefetch(p3.add(pf) as *const i8, _MM_HINT_T0);
            }

            // Decode all 8 FP16 weight scales (4 rows x 2 groups) in one hardware F16C instruction
            let s0 = (p0 as *const i32).read_unaligned();
            let s1 = (p1 as *const i32).read_unaligned();
            let s2 = (p2 as *const i32).read_unaligned();
            let s3 = (p3 as *const i32).read_unaligned();
            let ws8 = _mm256_cvtph_ps(_mm_set_epi32(s3, s2, s1, s0));
            let ws_lo = _mm256_castps256_ps128(ws8);
            let ws_hi = _mm256_extractf128_ps(ws8, 1);

            let g0 = p * 2;
            let x_s0 = *prep.scales.get_unchecked(g0);
            if x_s0 > 0.0 {
                let xl =
                    _mm256_loadu_si256(prep.q8_lo.get_unchecked(g0).as_ptr() as *const __m256i);
                let xh =
                    _mm256_loadu_si256(prep.q8_hi.get_unchecked(g0).as_ptr() as *const __m256i);

                let w0 = _mm256_loadu_si256(p0.add(4) as *const __m256i);
                let w1 = _mm256_loadu_si256(p1.add(4) as *const __m256i);
                let w2 = _mm256_loadu_si256(p2.add(4) as *const __m256i);
                let w3 = _mm256_loadu_si256(p3.add(4) as *const __m256i);

                let sum0 = _mm256_add_epi32(
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_and_si256(w0, mask_0f), xl),
                        ones_16,
                    ),
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                            _mm256_and_si256(_mm256_srli_epi16(w0, 4), mask_0f),
                            xh,
                        ),
                        ones_16,
                    ),
                );
                let sum1 = _mm256_add_epi32(
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_and_si256(w1, mask_0f), xl),
                        ones_16,
                    ),
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                            _mm256_and_si256(_mm256_srli_epi16(w1, 4), mask_0f),
                            xh,
                        ),
                        ones_16,
                    ),
                );
                let sum2 = _mm256_add_epi32(
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_and_si256(w2, mask_0f), xl),
                        ones_16,
                    ),
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                            _mm256_and_si256(_mm256_srli_epi16(w2, 4), mask_0f),
                            xh,
                        ),
                        ones_16,
                    ),
                );
                let sum3 = _mm256_add_epi32(
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_and_si256(w3, mask_0f), xl),
                        ones_16,
                    ),
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                            _mm256_and_si256(_mm256_srli_epi16(w3, 4), mask_0f),
                            xh,
                        ),
                        ones_16,
                    ),
                );

                let h01 = _mm256_hadd_epi32(sum0, sum1);
                let h23 = _mm256_hadd_epi32(sum2, sum3);
                let h0123 = _mm256_hadd_epi32(h01, h23);
                let dots4 = _mm_add_epi32(
                    _mm256_castsi256_si128(h0123),
                    _mm256_extracti128_si256(h0123, 1),
                );
                let dots4_sub =
                    _mm_sub_epi32(dots4, _mm_set1_epi32(*prep.q8_sum_x8.get_unchecked(g0)));
                let ws0_vec = _mm_shuffle_ps(ws_lo, ws_hi, 0b10_00_10_00);
                let scale4 = _mm_mul_ps(ws0_vec, _mm_set1_ps(x_s0));
                acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(dots4_sub), scale4, acc4);
            }

            let g1 = g0 + 1;
            let x_s1 = *prep.scales.get_unchecked(g1);
            if x_s1 > 0.0 {
                let xl =
                    _mm256_loadu_si256(prep.q8_lo.get_unchecked(g1).as_ptr() as *const __m256i);
                let xh =
                    _mm256_loadu_si256(prep.q8_hi.get_unchecked(g1).as_ptr() as *const __m256i);

                let w0 = _mm256_loadu_si256(p0.add(36) as *const __m256i);
                let w1 = _mm256_loadu_si256(p1.add(36) as *const __m256i);
                let w2 = _mm256_loadu_si256(p2.add(36) as *const __m256i);
                let w3 = _mm256_loadu_si256(p3.add(36) as *const __m256i);

                let sum0 = _mm256_add_epi32(
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_and_si256(w0, mask_0f), xl),
                        ones_16,
                    ),
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                            _mm256_and_si256(_mm256_srli_epi16(w0, 4), mask_0f),
                            xh,
                        ),
                        ones_16,
                    ),
                );
                let sum1 = _mm256_add_epi32(
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_and_si256(w1, mask_0f), xl),
                        ones_16,
                    ),
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                            _mm256_and_si256(_mm256_srli_epi16(w1, 4), mask_0f),
                            xh,
                        ),
                        ones_16,
                    ),
                );
                let sum2 = _mm256_add_epi32(
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_and_si256(w2, mask_0f), xl),
                        ones_16,
                    ),
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                            _mm256_and_si256(_mm256_srli_epi16(w2, 4), mask_0f),
                            xh,
                        ),
                        ones_16,
                    ),
                );
                let sum3 = _mm256_add_epi32(
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_and_si256(w3, mask_0f), xl),
                        ones_16,
                    ),
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                            _mm256_and_si256(_mm256_srli_epi16(w3, 4), mask_0f),
                            xh,
                        ),
                        ones_16,
                    ),
                );

                let h01 = _mm256_hadd_epi32(sum0, sum1);
                let h23 = _mm256_hadd_epi32(sum2, sum3);
                let h0123 = _mm256_hadd_epi32(h01, h23);
                let dots4 = _mm_add_epi32(
                    _mm256_castsi256_si128(h0123),
                    _mm256_extracti128_si256(h0123, 1),
                );
                let dots4_sub =
                    _mm_sub_epi32(dots4, _mm_set1_epi32(*prep.q8_sum_x8.get_unchecked(g1)));
                let ws1_vec = _mm_shuffle_ps(ws_lo, ws_hi, 0b11_01_11_01);
                let scale4 = _mm_mul_ps(ws1_vec, _mm_set1_ps(x_s1));
                acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(dots4_sub), scale4, acc4);
            }

            p0 = p0.add(CLIFFORD4_DP4A_PAIR_BYTES);
            p1 = p1.add(CLIFFORD4_DP4A_PAIR_BYTES);
            p2 = p2.add(CLIFFORD4_DP4A_PAIR_BYTES);
            p3 = p3.add(CLIFFORD4_DP4A_PAIR_BYTES);
        }

        _mm_storeu_ps(out_ptr.add(r), acc4);
        r += 4;
    }

    while r < rows {
        let row_slice = core::slice::from_raw_parts(base_ptr.add(r * row_bytes), row_bytes);
        *out_ptr.add(r) = dot_row_clifford4_prepared_avx2(row_slice, pairs_per_row, prep);
        r += 1;
    }
}

/// Evaluates `y = W * x_rot` over packed `Clifford4-Sym-DP4A` bytes using a pre-quantized
/// `PreparedClifford4Input` (4-row register-blocked AVX2 + FMA + F16C accelerated on x86_64).
pub fn matvec_clifford4_dp4a_prepared(
    bytes: &[u8],
    rows: usize,
    prep: &PreparedClifford4Input,
    out: &mut [f32],
) {
    let pairs_per_row = prep.padded_cols / CLIFFORD4_DP4A_PAIR_WEIGHTS;
    let row_bytes = pairs_per_row * CLIFFORD4_DP4A_PAIR_BYTES;
    let groups = pairs_per_row * 2;
    assert_eq!(out.len(), rows);
    assert!(bytes.len() >= rows * row_bytes);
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
                matvec_clifford4_prepared_avx2_fma_f16c(bytes, rows, pairs_per_row, prep, out);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            for (r, out_val) in out.iter_mut().enumerate().take(rows) {
                let row_slice = &bytes[r * row_bytes..(r + 1) * row_bytes];
                *out_val =
                    unsafe { dot_row_clifford4_prepared_avx2(row_slice, pairs_per_row, prep) };
            }
            return;
        }
    }

    for (r, out_val) in out.iter_mut().enumerate().take(rows) {
        let row_slice = &bytes[r * row_bytes..(r + 1) * row_bytes];
        *out_val = dot_row_clifford4_prepared_scalar(row_slice, pairs_per_row, prep);
    }
}

/// Evaluates `y = W * x_rot` over packed `Clifford4-Sym-DP4A` bytes with pre-rotated `x_rot`.
pub fn matvec_clifford4_dp4a_bytes_prerotated(
    bytes: &[u8],
    rows: usize,
    padded_cols: usize,
    x_rot: &[f32],
    out: &mut [f32],
) {
    assert!(padded_cols.is_multiple_of(CLIFFORD4_DP4A_PAIR_WEIGHTS));
    assert_eq!(x_rot.len(), padded_cols);
    let prep = PreparedClifford4Input::from_prerotated(x_rot);
    matvec_clifford4_dp4a_prepared(bytes, rows, &prep, out);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantization::clifford_3bit::Clifford3BitCacheLine64;
    use crate::versor::DyadicWalshVersor;

    #[test]
    fn test_clifford4_dp4a_bit_trick_and_sqnr() {
        // Verify exact GPU signed-offset unpack identity for all 16 nibble values 0..15 -> -8..+7
        for u in 0u32..16 {
            let packed = u | (u << 8) | (u << 16) | (u << 24);
            let signed_word = packed.wrapping_add(0x7878_7878u32) ^ 0x8080_8080u32;
            let expected = (u as i32 - 8) as i8;
            for k in 0..4 {
                let got = ((signed_word >> (k * 8)) & 0xFF) as u8 as i8;
                assert_eq!(got, expected, "Failed GPU signed nibble trick for u={}", u);
            }
        }

        let mut state: u64 = 0xDEAD_BEEF_9876_5432;
        let mut w = [0.0f32; 128];
        let mut x = [0.0f32; 128];
        for i in 0..128 {
            let mut s = 0.0f32;
            for _ in 0..6 {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                s += ((state >> 33) as f32) / ((1u64 << 31) as f32) - 0.5;
            }
            w[i] = s * 0.25;
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            x[i] = ((state >> 33) as f32) / ((1u64 << 31) as f32) - 0.5;
        }

        let versor = DyadicWalshVersor::new(128, 0x5645_5253_4F52_4331);
        let mut w_rot = w;
        let mut x_rot = x;
        versor.apply_in_place(&mut w_rot);
        versor.apply_in_place(&mut x_rot);

        let pair4 = Clifford4Dp4aPair128::pack_128_refined(&w_rot);
        let raw = pair4.to_le_bytes();
        let dec4 = Clifford4Dp4aPair128::from_le_bytes(&raw);
        assert_eq!(pair4, dec4);

        let mut u4 = [0.0f32; 128];
        dec4.unpack_128(&mut u4);
        let mse4: f32 = w_rot
            .iter()
            .zip(u4.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum();

        let pair3 = Clifford3BitCacheLine64::pack_128_refined(&w_rot);
        let mut u3 = [0.0f32; 128];
        pair3.unpack_128(&mut u3);
        let mse3: f32 = w_rot
            .iter()
            .zip(u3.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum();

        assert!(
            mse4 < mse3 * 0.45,
            "Clifford4-DP4A MSE ({:.6}) should be < 0.45x Clifford3 MSE ({:.6})",
            mse4,
            mse3
        );

        let dot_f32 = dec4.dot_128_f32(&x_rot);
        let dot_q8 = dec4.dot_128_q8(&x_rot);
        let dot_true: f32 = w.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let w_norm = w.iter().map(|v| v * v).sum::<f32>().sqrt();
        let x_norm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
        let rel_err = (dot_f32 - dot_true).abs() / (w_norm * x_norm).max(1e-6);
        eprintln!(
            "Clifford4-DP4A vs Clifford3: mse4={:.6} vs mse3={:.6} (ratio={:.3}x) | dot_true={:.5}, dot_f32={:.5}, dot_q8={:.5}, rel_err={:.4}",
            mse4, mse3, mse4 / mse3.max(1e-12), dot_true, dot_f32, dot_q8, rel_err
        );
        assert!(
            (dot_f32 - dot_q8).abs() < 0.015,
            "DP4A Q8 dot ({:.6}) diverged from FP32 dot ({:.6})",
            dot_q8,
            dot_f32
        );
        assert!(
            rel_err < 0.025,
            "Quantized dot ({:.6}) relative error {:.4} vs exact FP32 dot ({:.6})",
            dot_f32,
            rel_err,
            dot_true
        );

        // Verify AVX2 / PreparedClifford4Input matches scalar Q8 dot bit-for-bit within FP32 ulp
        let prep = PreparedClifford4Input::from_prerotated(&x_rot);
        let mut out_prep = [0.0f32; 1];
        matvec_clifford4_dp4a_prepared(&raw, 1, &prep, &mut out_prep);
        let scalar_row = dot_row_clifford4_prepared_scalar(&raw, 1, &prep);
        assert!(
            (out_prep[0] - dot_q8).abs() < 1e-5,
            "Prepared AVX2/scalar matvec ({:.6}) diverged from dot_128_q8 ({:.6})",
            out_prep[0],
            dot_q8
        );
        assert!(
            (out_prep[0] - scalar_row).abs() < 1e-5,
            "AVX2 ({:.6}) diverged from prepared scalar ({:.6})",
            out_prep[0],
            scalar_row
        );

        // Verify 4-row register-blocked AVX2+FMA+F16C kernel across 9 rows (2x4 + 1 tail) x 256 cols
        let rows_m = 9usize;
        let cols_m = 256usize;
        let mut mat_bytes = Vec::with_capacity(rows_m * 2 * CLIFFORD4_DP4A_PAIR_BYTES);
        for r in 0..rows_m {
            for p in 0..2 {
                let mut w_blk = [0.0f32; 128];
                for (j, slot) in w_blk.iter_mut().enumerate() {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1 + r as u64 + p as u64 + j as u64);
                    *slot = (((state >> 33) as f32) / ((1u64 << 31) as f32) - 0.5) * 0.4;
                }
                let pair = Clifford4Dp4aPair128::pack_128_refined(&w_blk);
                mat_bytes.extend_from_slice(&pair.to_le_bytes());
            }
        }
        let mut x256 = [0.0f32; 256];
        for v in x256.iter_mut() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = (((state >> 33) as f32) / ((1u64 << 31) as f32) - 0.5) * 1.2;
        }
        let prep256 = PreparedClifford4Input::from_prerotated(&x256);
        let mut out_simd = vec![0.0f32; rows_m];
        matvec_clifford4_dp4a_prepared(&mat_bytes, rows_m, &prep256, &mut out_simd);
        let stride = (cols_m / 128) * CLIFFORD4_DP4A_PAIR_BYTES;
        for (r, &got) in out_simd.iter().enumerate() {
            let expected = dot_row_clifford4_prepared_scalar(
                &mat_bytes[r * stride..(r + 1) * stride],
                cols_m / 128,
                &prep256,
            );
            assert!(
                (got - expected).abs() < 1e-4,
                "4-row AVX2+FMA+F16C row {} mismatch: got {:.6}, expected {:.6}",
                r,
                got,
                expected
            );
        }
    }

    #[test]
    fn test_f32_to_f16_exhaustive_roundtrip_subnormals_and_rne() {
        // 1. Exhaustive roundtrip across ALL 65,536 binary16 bit patterns
        for raw in 0u16..=u16::MAX {
            let f = f16_to_f32(raw);
            let back = f32_to_f16(f);
            if f.is_nan() {
                assert!(
                    f16_to_f32(back).is_nan(),
                    "NaN bit pattern 0x{raw:04X} did not stay NaN (got 0x{back:04X})"
                );
            } else {
                assert_eq!(
                    back, raw,
                    "Exact f16->f32->f16 roundtrip failed for 0x{raw:04X} (val={f:e}, got 0x{back:04X})"
                );
            }
        }

        // 2. Exact IEEE-754 RNE checks on subnormals and midpoints
        assert_eq!(f32_to_f16(2.0f32.powi(-15)), 0x0200); // exact subnormal 2^-15
        assert_eq!(f32_to_f16(2.0f32.powi(-24)), 0x0001); // min positive subnormal
        assert_eq!(f32_to_f16(2.0f32.powi(-25)), 0x0000); // exact tie -> even 0
        assert_eq!(f32_to_f16(2.0f32.powi(-25) * 1.0001), 0x0001); // above tie -> 0x0001
        assert_eq!(f32_to_f16(100_000.0), 0x7BFF); // finite overflow clamps to max finite f16
        assert_eq!(f32_to_f16(-100_000.0), 0xFBFF);

        // Normal RNE midpoint tests: 1.0 + 2^-11 (exact tie, even LSB=0 -> rounds down to 1.0 = 0x3C00)
        assert_eq!(f32_to_f16(1.0 + 2.0f32.powi(-11)), 0x3C00);
        // 1.0 + 2^-10 + 2^-11 (exact tie, odd LSB=1 -> rounds up to even 0x3C02)
        assert_eq!(
            f32_to_f16(1.0 + 2.0f32.powi(-10) + 2.0f32.powi(-11)),
            0x3C02
        );
        // Strictly below midpoint with odd LSB: 0x3F80_2FFF -> must stay 0x3C01
        assert_eq!(f32_to_f16(f32::from_bits(0x3F80_2FFF)), 0x3C01);
    }
}
