// ============================================================================
// VERSORC-MATH: CLIFFORD3-G64 ULTRA-COMPACT 3.25 BPW BIT-PLANAR QUANTIZER
// License: Apache-2.0
//
// Group-64 symmetric 3-bit Lloyd-Max codec paired with Dyadic Walsh-Hadamard
// Versor rotation:
//   - 128 weights per pair block = 52 bytes (13 x u32) = 3.2500 bpw exactly
//   - -27.8% VRAM vs VrcAsym64 (4.50 bpw), -18.75% vs Clifford3 (4.00 bpw)
//   - Bit-planar per-64 layout eliminates cross-word 3-bit stitching:
//       * scales_bf16: u32 (lo16 = group 0 BF16 scale, hi16 = group 1 BF16 scale)
//       * g{0,1}_mag:  [u32; 4] (16 x 2-bit magnitudes per u32 -> zero straddling)
//       * g{0,1}_sign: [u32; 2] (32 x 1-bit signs per u32)
//   - 2-step alternating least-squares scale + code refinement per 64-group.
// ============================================================================

use crate::quantization::clifford_3bit::{
    bf16_to_f32, f32_to_bf16, LLOYD_MAX_3BIT_BOUNDS, LLOYD_MAX_3BIT_CENTROIDS,
};

pub const CLIFFORD3_G64_PAIR_WEIGHTS: usize = 128;
pub const CLIFFORD3_G64_PAIR_BYTES: usize = 52;
pub const CLIFFORD3_G64_PAIR_U32S: usize = 13;

/// Packed 128-weight (2 x 64-weight group) Clifford3-G64 block (52 bytes = 3.25 bpw).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Clifford3G64Pair128 {
    /// Low 16 bits: BF16 scale for group 0 (weights 0..63).
    /// High 16 bits: BF16 scale for group 1 (weights 64..127).
    pub scales_bf16: u32,
    /// Group 0: 64 x 2-bit Lloyd-Max magnitude codes (4 words x 16 weights/word).
    pub g0_mag: [u32; 4],
    /// Group 0: 64 x 1-bit sign bits (2 words x 32 weights/word, bit=1 => negative).
    pub g0_sign: [u32; 2],
    /// Group 1: 64 x 2-bit Lloyd-Max magnitude codes.
    pub g1_mag: [u32; 4],
    /// Group 1: 64 x 1-bit sign bits.
    pub g1_sign: [u32; 2],
}

const _: () = assert!(std::mem::size_of::<Clifford3G64Pair128>() == CLIFFORD3_G64_PAIR_BYTES);

#[inline]
fn encode_group64(w: &[f32; 64], inv_scale: f32) -> ([u32; 4], [u32; 2], f32, f32) {
    let mut mag = [0u32; 4];
    let mut sign = [0u32; 2];
    let mut dot_wc = 0.0f32;
    let mut norm_c_sq = 0.0f32;

    for (i, &val) in w.iter().enumerate() {
        let norm = val * inv_scale;
        let s_bit = if norm < 0.0 { 1u32 } else { 0u32 };
        let abs_v = norm.abs();
        let m_code: usize = if abs_v < LLOYD_MAX_3BIT_BOUNDS[0] {
            0
        } else if abs_v < LLOYD_MAX_3BIT_BOUNDS[1] {
            1
        } else if abs_v < LLOYD_MAX_3BIT_BOUNDS[2] {
            2
        } else {
            3
        };

        mag[i >> 4] |= (m_code as u32) << ((i & 15) * 2);
        sign[i >> 5] |= s_bit << (i & 31);

        let c_norm = if s_bit != 0 {
            -LLOYD_MAX_3BIT_CENTROIDS[m_code]
        } else {
            LLOYD_MAX_3BIT_CENTROIDS[m_code]
        };
        dot_wc += val * c_norm;
        norm_c_sq += c_norm * c_norm;
    }

    (mag, sign, dot_wc, norm_c_sq)
}

#[inline]
fn group64_sse(w: &[f32; 64], mag: &[u32; 4], sign: &[u32; 2], scale: f32) -> f32 {
    let mut sse = 0.0f32;
    for (i, &val) in w.iter().enumerate() {
        let m_code = ((mag[i >> 4] >> ((i & 15) * 2)) & 3) as usize;
        let neg = ((sign[i >> 5] >> (i & 31)) & 1) != 0;
        let rec = if neg {
            -LLOYD_MAX_3BIT_CENTROIDS[m_code] * scale
        } else {
            LLOYD_MAX_3BIT_CENTROIDS[m_code] * scale
        };
        let d = val - rec;
        sse += d * d;
    }
    sse
}

fn pack_group64_refined(w: &[f32; 64]) -> (u16, [u32; 4], [u32; 2]) {
    let sum_sq: f32 = w.iter().map(|&v| v * v).sum();
    if sum_sq <= 1e-24 {
        return (0, [0; 4], [0; 2]);
    }
    let std_dev = (sum_sq / 64.0).sqrt().max(1e-8);

    // Step 1
    let (m1, s1, dot1, norm1) = encode_group64(w, 1.0 / std_dev);
    let a1 = if norm1 > 1e-12 {
        (dot1 / norm1).max(1e-8)
    } else {
        std_dev
    };
    let bf1 = f32_to_bf16(a1);
    let sse1 = group64_sse(w, &m1, &s1, bf16_to_f32(bf1));

    // Step 2
    let (m2, s2, dot2, norm2) = encode_group64(w, 1.0 / a1);
    let a2 = if norm2 > 1e-12 {
        (dot2 / norm2).max(1e-8)
    } else {
        a1
    };
    let bf2 = f32_to_bf16(a2);
    let a2_snapped = bf16_to_f32(bf2);
    let sse2 = group64_sse(w, &m2, &s2, a2_snapped);

    // Step 3: re-assign against BF16-snapped scale
    if a2_snapped > 0.0 {
        let (m3, s3, _, _) = encode_group64(w, 1.0 / a2_snapped);
        let sse3 = group64_sse(w, &m3, &s3, a2_snapped);
        if sse3 <= sse2 && sse3 <= sse1 {
            return (bf2, m3, s3);
        }
    }
    if sse2 <= sse1 {
        (bf2, m2, s2)
    } else {
        (bf1, m1, s1)
    }
}

#[inline(always)]
fn dot_group64(mag: &[u32; 4], sign: &[u32; 2], scale: f32, x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for j in 0..4 {
        let mut mw = mag[j];
        let mut sw = sign[j >> 1] >> ((j & 1) * 16);
        let base = j * 16;
        for t in 0..16 {
            let m = LLOYD_MAX_3BIT_CENTROIDS[(mw & 3) as usize];
            let w = if (sw & 1) != 0 { -m } else { m };
            acc += w * x[base + t];
            mw >>= 2;
            sw >>= 1;
        }
    }
    acc * scale
}

impl Clifford3G64Pair128 {
    /// Packs 128 rotated weights using 2-step alternating least-squares refinement.
    pub fn pack_128_refined(weights: &[f32; 128]) -> Self {
        let g0: &[f32; 64] = weights[0..64].try_into().unwrap();
        let g1: &[f32; 64] = weights[64..128].try_into().unwrap();
        let (bf0, g0_mag, g0_sign) = pack_group64_refined(g0);
        let (bf1, g1_mag, g1_sign) = pack_group64_refined(g1);
        Self {
            scales_bf16: (bf0 as u32) | ((bf1 as u32) << 16),
            g0_mag,
            g0_sign,
            g1_mag,
            g1_sign,
        }
    }

    #[inline(always)]
    pub fn scale0(&self) -> f32 {
        bf16_to_f32((self.scales_bf16 & 0xFFFF) as u16)
    }

    #[inline(always)]
    pub fn scale1(&self) -> f32 {
        bf16_to_f32((self.scales_bf16 >> 16) as u16)
    }

    /// Unpacks all 128 reconstructed FP32 weights.
    pub fn unpack_128(&self, out: &mut [f32; 128]) {
        let s0 = self.scale0();
        let s1 = self.scale1();
        for i in 0..64 {
            let m0 = ((self.g0_mag[i >> 4] >> ((i & 15) * 2)) & 3) as usize;
            let neg0 = ((self.g0_sign[i >> 5] >> (i & 31)) & 1) != 0;
            out[i] = if neg0 {
                -LLOYD_MAX_3BIT_CENTROIDS[m0] * s0
            } else {
                LLOYD_MAX_3BIT_CENTROIDS[m0] * s0
            };

            let m1 = ((self.g1_mag[i >> 4] >> ((i & 15) * 2)) & 3) as usize;
            let neg1 = ((self.g1_sign[i >> 5] >> (i & 31)) & 1) != 0;
            out[64 + i] = if neg1 {
                -LLOYD_MAX_3BIT_CENTROIDS[m1] * s1
            } else {
                LLOYD_MAX_3BIT_CENTROIDS[m1] * s1
            };
        }
    }

    /// Computes exact dot product against 128 pre-rotated activations.
    #[inline(always)]
    pub fn dot_128(&self, x: &[f32; 128]) -> f32 {
        dot_group64(&self.g0_mag, &self.g0_sign, self.scale0(), &x[0..64])
            + dot_group64(&self.g1_mag, &self.g1_sign, self.scale1(), &x[64..128])
    }

    /// Serializes this 52-byte block to little-endian bytes.
    #[inline]
    pub fn to_le_bytes(&self) -> [u8; CLIFFORD3_G64_PAIR_BYTES] {
        let mut out = [0u8; CLIFFORD3_G64_PAIR_BYTES];
        let words: [u32; CLIFFORD3_G64_PAIR_U32S] = [
            self.scales_bf16,
            self.g0_mag[0],
            self.g0_mag[1],
            self.g0_mag[2],
            self.g0_mag[3],
            self.g0_sign[0],
            self.g0_sign[1],
            self.g1_mag[0],
            self.g1_mag[1],
            self.g1_mag[2],
            self.g1_mag[3],
            self.g1_sign[0],
            self.g1_sign[1],
        ];
        for (i, w) in words.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    /// Deserializes a 52-byte block from arbitrarily aligned little-endian bytes.
    #[inline]
    pub fn from_le_bytes(bytes: &[u8; CLIFFORD3_G64_PAIR_BYTES]) -> Self {
        let rd = |idx: usize| -> u32 {
            let chunk: [u8; 4] = bytes[idx * 4..(idx + 1) * 4].try_into().unwrap();
            u32::from_le_bytes(chunk)
        };
        Self {
            scales_bf16: rd(0),
            g0_mag: [rd(1), rd(2), rd(3), rd(4)],
            g0_sign: [rd(5), rd(6)],
            g1_mag: [rd(7), rd(8), rd(9), rd(10)],
            g1_sign: [rd(11), rd(12)],
        }
    }

    /// Serializes a slice of pairs into a contiguous byte buffer.
    pub fn slice_to_le_bytes(slice: &[Self]) -> Vec<u8> {
        let mut out = Vec::with_capacity(slice.len() * CLIFFORD3_G64_PAIR_BYTES);
        for p in slice {
            out.extend_from_slice(&p.to_le_bytes());
        }
        out
    }
}

/// Evaluates `y = W * x_rot` over packed `Clifford3-G64` bytes with pre-rotated input `x_rot`.
pub fn matvec_clifford3_g64_bytes_prerotated(
    bytes: &[u8],
    rows: usize,
    padded_cols: usize,
    x_rot: &[f32],
    out: &mut [f32],
) {
    assert!(padded_cols.is_multiple_of(CLIFFORD3_G64_PAIR_WEIGHTS));
    assert_eq!(x_rot.len(), padded_cols);
    assert_eq!(out.len(), rows);
    let pairs_per_row = padded_cols / CLIFFORD3_G64_PAIR_WEIGHTS;
    let row_bytes = pairs_per_row * CLIFFORD3_G64_PAIR_BYTES;
    assert!(bytes.len() >= rows * row_bytes);

    for (r, out_val) in out.iter_mut().enumerate().take(rows) {
        let row_slice = &bytes[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = 0.0f32;
        for p in 0..pairs_per_row {
            let pb: &[u8; CLIFFORD3_G64_PAIR_BYTES] = row_slice
                [p * CLIFFORD3_G64_PAIR_BYTES..(p + 1) * CLIFFORD3_G64_PAIR_BYTES]
                .try_into()
                .unwrap();
            let pair = Clifford3G64Pair128::from_le_bytes(pb);
            let x_chunk: &[f32; 128] = x_rot[p * 128..(p + 1) * 128].try_into().unwrap();
            acc += pair.dot_128(x_chunk);
        }
        *out_val = acc;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantization::clifford_3bit::Clifford3BitCacheLine64;
    use crate::versor::DyadicWalshVersor;

    #[test]
    fn test_clifford3_g64_roundtrip_and_accuracy() {
        let mut state: u64 = 0xCAFE_BABE_1234_5678;
        let mut w = [0.0f32; 128];
        let mut x = [0.0f32; 128];
        for i in 0..128 {
            // Box-Muller-like pseudo-normal via sum of 6 uniforms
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

        let pair = Clifford3G64Pair128::pack_128_refined(&w_rot);
        let raw = pair.to_le_bytes();
        let decoded = Clifford3G64Pair128::from_le_bytes(&raw);
        assert_eq!(pair, decoded);

        let mut unpacked = [0.0f32; 128];
        decoded.unpack_128(&mut unpacked);
        let dot_ref: f32 = unpacked.iter().zip(x_rot.iter()).map(|(a, b)| a * b).sum();
        let dot_fast = decoded.dot_128(&x_rot);
        assert!((dot_ref - dot_fast).abs() < 1e-5);

        let mut out = [0.0f32; 1];
        matvec_clifford3_g64_bytes_prerotated(&raw, 1, 128, &x_rot, &mut out);
        assert!((out[0] - dot_fast).abs() < 1e-6);

        // Verify 2-step refined Clifford3BitWord64 strictly beats or equals 1-step LS
        let c3_ls = Clifford3BitCacheLine64::pack_128(&w_rot);
        let c3_ref = Clifford3BitCacheLine64::pack_128_refined(&w_rot);
        let mut u_ls = [0.0f32; 128];
        let mut u_ref = [0.0f32; 128];
        c3_ls.unpack_128(&mut u_ls);
        c3_ref.unpack_128(&mut u_ref);
        let mse_ls: f32 = w_rot
            .iter()
            .zip(u_ls.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum();
        let mse_ref: f32 = w_rot
            .iter()
            .zip(u_ref.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum();
        assert!(
            mse_ref <= mse_ls + 1e-9,
            "2-step refined MSE {} should not exceed 1-step MSE {}",
            mse_ref,
            mse_ls
        );
    }
}
