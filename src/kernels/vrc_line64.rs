// ============================================================================
// VERSORC-MATH: VrcLine64 — 64-BYTE CACHE-LINE ALIGNED DOP CLIFFORD KERNEL
// License: Apache-2.0
//
// Experimental Structure-of-Arrays (SoA) algebraic block aligned to a single
// 64-byte L1 cache line. Packs 8 geometric blade elements (8 bytes/element):
//   - scales:  [i16; 8] (16 B) — Power-of-two scale anchor (O(1) order + overflow guard)
//   - blades:  [u8; 8]  ( 8 B) — Bits [0..3] Clifford basis mask (e1..e4), Bit 7 sign
//   - payload: [u32; 8] (32 B) — Unsigned Q2.30 fixed-point magnitude (1.0 == 1 << 30)
//   - meta:    [u8; 8]  ( 8 B) — Flags (bit 0: zero/degenerate, bit 1: unit rotor)
// ============================================================================

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Flag bit in `meta` indicating a zero or degenerate (null-squared) element.
pub const VRC_META_ZERO: u8 = 0x01;
/// Flag bit in `meta` indicating a unit-norm rotor/versor lane.
pub const VRC_META_UNIT: u8 = 0x02;
/// Sticky audit flag in `meta`: set when `scales: i16` saturates at `i16::MIN` or `i16::MAX`.
pub const VRC_META_SATURATED: u8 = 0x04;
/// Sticky audit flag in `meta`: set when an arbitrary-scale sum drops an operand (`|delta_scale| > 30`).
pub const VRC_META_PRECISION_DROP: u8 = 0x08;
/// Sticky audit flag in `meta`: set when a unit rotor lane exceeds the norm-drift threshold.
pub const VRC_META_NORM_DRIFT_WARN: u8 = 0x10;
/// Mask of all sticky numerical anomaly flags (`SATURATED | PRECISION_DROP | NORM_DRIFT_WARN`).
pub const VRC_META_ANOMALY_MASK: u8 =
    VRC_META_SATURATED | VRC_META_PRECISION_DROP | VRC_META_NORM_DRIFT_WARN;

/// Fixed-point unity in Q2.30 format (`1.0 == 2^30`).
pub const Q2_30_ONE: u32 = 1u32 << 30;
/// Rounding bias for Q2.30 right-shift (`0.5 ULP == 2^29`).
pub const Q2_30_HALF: u64 = 1u64 << 29;

/// Single 64-byte L1 cache-line Structure-of-Arrays block holding 8 Clifford blades.
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VrcLine64 {
    /// Power-of-two logarithmic scale anchor per lane (16 B).
    pub scales: [i16; 8],
    /// Clifford basis bitmask in bits `[0..3]` (`e1..e4`) and sign in bit `7` (8 B).
    pub blades: [u8; 8],
    /// Unsigned Q2.30 fixed-point magnitude (`1.0 == 1 << 30`, precision ~9.3e-10) (32 B).
    pub payload: [u32; 8],
    /// Per-lane metadata flags (bit 0: zero/null, bit 1: unit rotor) (8 B).
    pub meta: [u8; 8],
}

impl VrcLine64 {
    /// Creates an all-zero block with `VRC_META_ZERO` set on all lanes.
    #[inline(always)]
    pub const fn zero() -> Self {
        Self {
            scales: [0; 8],
            blades: [0; 8],
            payload: [0; 8],
            meta: [VRC_META_ZERO; 8],
        }
    }

    /// Creates a block with identical unit scalar (`+1.0`) in all 8 lanes.
    #[inline(always)]
    pub const fn identity() -> Self {
        Self {
            scales: [0; 8],
            blades: [0; 8],
            payload: [Q2_30_ONE; 8],
            meta: [VRC_META_UNIT; 8],
        }
    }

    /// Encodes a single `f64` value and basis mask into `(scale, signed_blade, q2_30_payload, meta)`.
    ///
    /// Magnitudes are normalized into `[1.0, 2.0)` in Q2.30 (`[2^30, 2^31)`) with
    /// the binary exponent stored in `scale: i16`.
    #[inline]
    pub fn encode_lane_f64(value: f64, basis_mask: u8) -> (i16, u8, u32, u8) {
        let mask = basis_mask & 0x0F;
        if value == 0.0 || !value.is_finite() {
            return (0, mask, 0, VRC_META_ZERO);
        }
        let sign_bit = if value.is_sign_negative() { 0x80 } else { 0x00 };
        let abs_v = value.abs();
        let bits = abs_v.to_bits();
        let biased_exp = ((bits >> 52) & 0x7FF) as i32;
        let frac = bits & ((1u64 << 52) - 1);
        let (exp_unbiased, mantissa_bits) = if biased_exp == 0 {
            // IEEE-754 subnormal f64: normalize without injecting an implicit leading 1 bit.
            let lz = frac.leading_zeros() as i32; // >= 12 since frac < 2^52
            let shift = lz - 11; // brings MSB to bit 52
            (-1022 - shift, frac << shift)
        } else {
            (biased_exp - 1023, frac | (1u64 << 52))
        };
        // mantissa_bits represents m in [1.0, 2.0) scaled by 2^52.
        // Convert to Q2.30 (scaled by 2^30) with round-to-nearest.
        let q30 = ((mantissa_bits + (1u64 << 21)) >> 22) as u32;
        let (scale, payload) = if q30 >= (1u32 << 31) {
            (exp_unbiased + 1, q30 >> 1)
        } else {
            (exp_unbiased, q30)
        };
        let scale_i16 = scale.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        let meta = if scale_i16 == 0 && payload == Q2_30_ONE {
            VRC_META_UNIT
        } else {
            0
        };
        (scale_i16, mask | sign_bit, payload, meta)
    }

    /// Decodes lane `idx` back to `(signed_f64, basis_mask)` using pure `core` bit math.
    #[inline]
    pub fn decode_lane_f64(&self, idx: usize) -> (f64, u8) {
        let mask = self.blades[idx] & 0x0F;
        if (self.meta[idx] & VRC_META_ZERO) != 0 || self.payload[idx] == 0 {
            return (0.0, mask);
        }
        let sign = if (self.blades[idx] & 0x80) != 0 {
            -1.0
        } else {
            1.0
        };
        let exp = (self.scales[idx] as i32) - 30;
        let mag = (self.payload[idx] as f64) * pow2_f64_core(exp);
        (sign * mag, mask)
    }

    /// Hybrid bridge: packs 8 IEEE 754 `f32` values and their Clifford basis masks into a `VrcLine64`.
    #[inline]
    pub fn from_f32_slice(values: &[f32; 8], basis_masks: &[u8; 8]) -> Self {
        let mut out = Self::zero();
        for i in 0..8 {
            let (sc, bl, pl, mt) = Self::encode_lane_f64(values[i] as f64, basis_masks[i]);
            out.scales[i] = sc;
            out.blades[i] = bl;
            out.payload[i] = pl;
            out.meta[i] = mt;
        }
        out
    }

    /// Hybrid bridge: unpacks all 8 signed lane magnitudes back into `[f32; 8]`.
    #[inline]
    pub fn to_f32_array(&self) -> [f32; 8] {
        let mut out = [0.0f32; 8];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = self.decode_lane_f64(i).0 as f32;
        }
        out
    }

    /// Hybrid bridge: packs 8 IEEE 754 `f64` values and their Clifford basis masks into a `VrcLine64`.
    #[inline]
    pub fn from_f64_slice(values: &[f64; 8], basis_masks: &[u8; 8]) -> Self {
        let mut out = Self::zero();
        for i in 0..8 {
            let (sc, bl, pl, mt) = Self::encode_lane_f64(values[i], basis_masks[i]);
            out.scales[i] = sc;
            out.blades[i] = bl;
            out.payload[i] = pl;
            out.meta[i] = mt;
        }
        out
    }

    /// Hybrid bridge: unpacks all 8 signed lane magnitudes back into `[f64; 8]`.
    #[inline]
    pub fn to_f64_array(&self) -> [f64; 8] {
        let mut out = [0.0f64; 8];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = self.decode_lane_f64(i).0;
        }
        out
    }

    /// Branchless Euclidean Clifford basis product (`Cl(n, 0)`, `n <= 4`) using XOR + POPCNT.
    ///
    /// Bits `[0..3]` encode the basis blade (`e1..e4`), and bit `7` encodes the sign (`0x80` = negative).
    #[inline(always)]
    pub const fn blade_mul_euclid(a: u8, b: u8) -> u8 {
        let mask_a = a & 0x0F;
        let mask_b = b & 0x0F;

        let res_blade = mask_a ^ mask_b;

        let swaps = ((mask_a >> 1) & mask_b).count_ones()
            + ((mask_a >> 2) & mask_b).count_ones()
            + ((mask_a >> 3) & mask_b).count_ones();

        let sign_a = a & 0x80;
        let sign_b = b & 0x80;
        let swap_sign = ((swaps & 1) as u8) << 7;

        res_blade | (sign_a ^ sign_b ^ swap_sign)
    }

    /// Branchless mixed-signature Clifford basis product (`Cl(p, q, r)`, `p + q + r <= 4`).
    ///
    /// - `neg_mask`: bits in `[0..3]` where `e_i^2 = -1` (e.g. `0b1110` for STA `Cl(1,3)`).
    /// - `zero_mask`: bits in `[0..3]` where `e_i^2 = 0` (e.g. `0b0001` for PGA `Cl*(3,0,1)`).
    ///
    /// Returns `(result_blade_with_sign, is_degenerate_zero)`.
    #[inline(always)]
    pub const fn blade_mul_metric(a: u8, b: u8, neg_mask: u8, zero_mask: u8) -> (u8, bool) {
        let mask_a = a & 0x0F;
        let mask_b = b & 0x0F;
        let overlap = mask_a & mask_b;

        let is_zero = (overlap & zero_mask) != 0;
        let res_blade = mask_a ^ mask_b;

        let swaps = ((mask_a >> 1) & mask_b).count_ones()
            + ((mask_a >> 2) & mask_b).count_ones()
            + ((mask_a >> 3) & mask_b).count_ones();
        let metric_flips = (overlap & neg_mask).count_ones();

        let sign_a = a & 0x80;
        let sign_b = b & 0x80;
        let total_flip = (((swaps + metric_flips) & 1) as u8) << 7;

        (res_blade | (sign_a ^ sign_b ^ total_flip), is_zero)
    }

    /// SWAR (SIMD-Within-A-Register) Euclidean blade multiplication for all 8 lanes
    /// simultaneously inside a single `u64` register (~11 integer ALU instructions, zero loops).
    #[inline(always)]
    pub const fn blade_mul_euclid_swar(a: [u8; 8], b: [u8; 8]) -> [u8; 8] {
        let au = u64::from_ne_bytes(a);
        let bu = u64::from_ne_bytes(b);

        let ma = au & 0x0F0F_0F0F_0F0F_0F0F;
        let mb = bu & 0x0F0F_0F0F_0F0F_0F0F;
        let res_blade = ma ^ mb;

        // Parity of canonical swaps equals XOR of bit-overlap terms across shifts 1, 2, 3.
        let s1 = ((ma >> 1) & 0x0707_0707_0707_0707) & mb;
        let s2 = ((ma >> 2) & 0x0303_0303_0303_0303) & mb;
        let s3 = ((ma >> 3) & 0x0101_0101_0101_0101) & mb;
        let mut p = s1 ^ s2 ^ s3;
        // Reduce 3-bit nibble parity to bit 0 of each byte.
        p ^= p >> 2;
        p ^= p >> 1;
        let swap_sign = (p & 0x0101_0101_0101_0101) << 7;

        let signs = (au ^ bu) & 0x8080_8080_8080_8080;
        (res_blade | (signs ^ swap_sign)).to_ne_bytes()
    }

    /// SWAR 8-lane nibble popcount helper: returns per-byte grade `k in 0..=4` inside `u64`.
    #[inline(always)]
    const fn swar_grade_u64(u: u64) -> u64 {
        let m = u & 0x0F0F_0F0F_0F0F_0F0F;
        let pair = (m & 0x0505_0505_0505_0505) + ((m >> 1) & 0x0505_0505_0505_0505);
        (pair & 0x0303_0303_0303_0303) + ((pair >> 2) & 0x0303_0303_0303_0303)
    }

    /// SWAR 8-lane Clifford reversion `A~`: sign flip `(-1)^(k(k-1)/2)` (flips for grades 2 and 3).
    #[inline(always)]
    pub const fn blade_reverse_swar(a: [u8; 8]) -> [u8; 8] {
        let au = u64::from_ne_bytes(a);
        let k = Self::swar_grade_u64(au);
        // For k in 0..=4: k(k-1)/2 is odd iff bit 1 of k is set (k == 2 or k == 3)
        let flip = ((k >> 1) & 0x0101_0101_0101_0101) << 7;
        (au ^ flip).to_ne_bytes()
    }

    /// SWAR 8-lane grade involution `hat(A)`: sign flip `(-1)^k` (flips for grades 1 and 3).
    #[inline(always)]
    pub const fn blade_involution_swar(a: [u8; 8]) -> [u8; 8] {
        let au = u64::from_ne_bytes(a);
        let k = Self::swar_grade_u64(au);
        let flip = (k & 0x0101_0101_0101_0101) << 7;
        (au ^ flip).to_ne_bytes()
    }

    /// SWAR 8-lane Clifford conjugation `bar(A)`: sign flip `(-1)^(k(k+1)/2)` (flips for grades 1 and 2).
    #[inline(always)]
    pub const fn blade_conjugation_swar(a: [u8; 8]) -> [u8; 8] {
        let au = u64::from_ne_bytes(a);
        let k = Self::swar_grade_u64(au);
        // k(k+1)/2 is odd iff ((k + 1) >> 1) & 1 == 1 (k == 1 or k == 2)
        let flip = (((k + 0x0101_0101_0101_0101) >> 1) & 0x0101_0101_0101_0101) << 7;
        (au ^ flip).to_ne_bytes()
    }

    /// SWAR 8-lane outer (wedge) product `A ^ B` blade & zero-mask computation.
    ///
    /// Returns `(result_blades, zero_flags)` where a lane is zeroed iff `(ma & mb) != 0`.
    #[inline(always)]
    pub const fn blade_wedge_swar(a: [u8; 8], b: [u8; 8]) -> ([u8; 8], [u8; 8]) {
        let blades = Self::blade_mul_euclid_swar(a, b);
        let au = u64::from_ne_bytes(a) & 0x0F0F_0F0F_0F0F_0F0F;
        let bu = u64::from_ne_bytes(b) & 0x0F0F_0F0F_0F0F_0F0F;
        let mut overlap = au & bu;
        overlap |= overlap >> 2;
        overlap |= overlap >> 1;
        let z_flags = overlap & 0x0101_0101_0101_0101;
        (blades, z_flags.to_ne_bytes())
    }

    /// SWAR 8-lane left contraction `A _| B` blade & zero-mask computation.
    ///
    /// Returns `(result_blades, zero_flags)` where a lane survives iff `ma` is a subset of `mb`
    /// (`(ma & !mb) == 0`).
    #[inline(always)]
    pub const fn blade_left_contraction_swar(a: [u8; 8], b: [u8; 8]) -> ([u8; 8], [u8; 8]) {
        let blades = Self::blade_mul_euclid_swar(a, b);
        let au = u64::from_ne_bytes(a) & 0x0F0F_0F0F_0F0F_0F0F;
        let bu = u64::from_ne_bytes(b) & 0x0F0F_0F0F_0F0F_0F0F;
        let mut not_subset = au & !bu;
        not_subset |= not_subset >> 2;
        not_subset |= not_subset >> 1;
        let z_flags = not_subset & 0x0101_0101_0101_0101;
        (blades, z_flags.to_ne_bytes())
    }

    /// SWAR 8-lane Cl(3,0) Hodge dual `*A = A * I^-1` where `I^-1 = -e123` (`0x87`).
    #[inline(always)]
    pub const fn blade_dual_cl3_swar(a: [u8; 8]) -> [u8; 8] {
        Self::blade_mul_euclid_swar(a, [0x87; 8])
    }

    /// SWAR mixed-signature blade multiplication for all 8 lanes simultaneously.
    /// Returns `(result_blades, zero_flags_per_lane)` where each zero flag is `0x01` or `0x00`.
    #[inline(always)]
    pub const fn blade_mul_metric_swar(
        a: [u8; 8],
        b: [u8; 8],
        neg_mask: u8,
        zero_mask: u8,
    ) -> ([u8; 8], [u8; 8]) {
        let au = u64::from_ne_bytes(a);
        let bu = u64::from_ne_bytes(b);

        let ma = au & 0x0F0F_0F0F_0F0F_0F0F;
        let mb = bu & 0x0F0F_0F0F_0F0F_0F0F;
        let overlap = ma & mb;
        let res_blade = ma ^ mb;

        let neg_rep = (neg_mask as u64 & 0x0F) * 0x0101_0101_0101_0101;
        let zero_rep = (zero_mask as u64 & 0x0F) * 0x0101_0101_0101_0101;

        let s1 = ((ma >> 1) & 0x0707_0707_0707_0707) & mb;
        let s2 = ((ma >> 2) & 0x0303_0303_0303_0303) & mb;
        let s3 = ((ma >> 3) & 0x0101_0101_0101_0101) & mb;
        let metric = overlap & neg_rep;
        let mut p = s1 ^ s2 ^ s3 ^ metric;
        p ^= p >> 2;
        p ^= p >> 1;
        let total_flip = (p & 0x0101_0101_0101_0101) << 7;
        let signs = (au ^ bu) & 0x8080_8080_8080_8080;

        // Detect any non-zero bit in the low nibble of (overlap & zero_rep) per byte.
        let mut z = overlap & zero_rep;
        z |= z >> 2;
        z |= z >> 1;
        let z_flags = z & 0x0101_0101_0101_0101;

        (
            (res_blade | (signs ^ total_flip)).to_ne_bytes(),
            z_flags.to_ne_bytes(),
        )
    }

    /// Reduces all 8 `meta` status bytes with a single bitwise OR for O(1) post-loop auditing.
    ///
    /// Check `(line.audit_meta_or() & VRC_META_ANOMALY_MASK) == 0` after millions of branchless
    /// steps to certify that zero lanes saturated, dropped precision, or drifted beyond tolerance.
    #[inline(always)]
    pub const fn audit_meta_or(&self) -> u8 {
        let m = u64::from_ne_bytes(self.meta);
        let m = m | (m >> 32);
        let m = m | (m >> 16);
        let m = m | (m >> 8);
        m as u8
    }

    /// Batched Euclidean geometric product across all 8 lanes (portable, branchless).
    ///
    /// Uses SWAR for the 8 basis lanes, saturating `i16` addition for scale anchors
    /// (recording sticky `VRC_META_SATURATED` on overflow), and Q2.30 fixed-point
    /// multiplication with round-to-nearest.
    #[inline(always)]
    pub fn geo_mul(&self, rhs: &Self) -> Self {
        let blades = Self::blade_mul_euclid_swar(self.blades, rhs.blades);
        let mut scales = [0i16; 8];
        let mut payload = [0u32; 8];
        let mut meta = [0u8; 8];

        for i in 0..8 {
            let sum_i32 = (self.scales[i] as i32) + (rhs.scales[i] as i32);
            let sat = sum_i32 > (i16::MAX as i32) || sum_i32 < (i16::MIN as i32);
            scales[i] = self.scales[i].saturating_add(rhs.scales[i]);
            let prod = (self.payload[i] as u64) * (rhs.payload[i] as u64);
            payload[i] = ((prod + Q2_30_HALF) >> 30) as u32;
            let sticky = (self.meta[i] | rhs.meta[i]) & (VRC_META_ZERO | VRC_META_ANOMALY_MASK);
            meta[i] = sticky | if sat { VRC_META_SATURATED } else { 0 };
        }

        Self {
            scales,
            blades,
            payload,
            meta,
        }
    }

    /// Batched Euclidean geometric product with mantissa renormalization into `[1.0, 2.0)` Q2.30.
    ///
    /// Prevents Q2.30 overflow/underflow during arbitrary chained multiplications by
    /// shifting excess/deficit powers of two into `scales: [i16; 8]` and setting sticky
    /// `VRC_META_SATURATED` if an exponent reaches `i16::MIN` or `i16::MAX`.
    #[inline(always)]
    pub fn geo_mul_normalized(&self, rhs: &Self) -> Self {
        let blades = Self::blade_mul_euclid_swar(self.blades, rhs.blades);
        let mut scales = [0i16; 8];
        let mut payload = [0u32; 8];
        let mut meta = [0u8; 8];

        for i in 0..8 {
            let sticky_in = (self.meta[i] | rhs.meta[i]) & VRC_META_ANOMALY_MASK;
            let is_zero = ((self.meta[i] | rhs.meta[i]) & VRC_META_ZERO) != 0
                || self.payload[i] == 0
                || rhs.payload[i] == 0;
            if is_zero {
                meta[i] = VRC_META_ZERO | sticky_in;
                continue;
            }
            let prod = (self.payload[i] as u64) * (rhs.payload[i] as u64);
            // Both operands in [2^30, 2^31) => prod in [2^60, 2^62).
            let overflow_bit = (prod >> 61) as u32;
            let shift = 30 + overflow_bit;
            let round = 1u64 << (shift - 1);
            let mut q = ((prod + round) >> shift) as u32;
            let mut sc_i32 =
                (self.scales[i] as i32) + (rhs.scales[i] as i32) + (overflow_bit as i32);
            if q >= (1u32 << 31) {
                q >>= 1;
                sc_i32 += 1;
            }
            let sat = sc_i32 > (i16::MAX as i32) || sc_i32 < (i16::MIN as i32);
            let sc = sc_i32.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            scales[i] = sc;
            payload[i] = q;
            let unit_flag = if sc == 0 && q == Q2_30_ONE {
                VRC_META_UNIT
            } else {
                0
            };
            meta[i] = unit_flag | sticky_in | if sat { VRC_META_SATURATED } else { 0 };
        }

        Self {
            scales,
            blades,
            payload,
            meta,
        }
    }

    /// Batched mixed-signature geometric product (`Cl(p, q, r)`, `p + q + r <= 4`).
    #[inline(always)]
    pub fn geo_mul_metric(&self, rhs: &Self, neg_mask: u8, zero_mask: u8) -> Self {
        let (blades, z_metric) =
            Self::blade_mul_metric_swar(self.blades, rhs.blades, neg_mask, zero_mask);
        let mut scales = [0i16; 8];
        let mut payload = [0u32; 8];
        let mut meta = [0u8; 8];

        for i in 0..8 {
            let sticky = (self.meta[i] | rhs.meta[i]) & VRC_META_ANOMALY_MASK;
            let z = ((self.meta[i] | rhs.meta[i]) & VRC_META_ZERO) | z_metric[i];
            let sum_scale = (self.scales[i] as i32) + (rhs.scales[i] as i32);
            let sat = if z == 0 && !(i16::MIN as i32..=i16::MAX as i32).contains(&sum_scale) {
                VRC_META_SATURATED
            } else {
                0
            };
            scales[i] = sum_scale.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            let prod = (self.payload[i] as u64) * (rhs.payload[i] as u64);
            let mask_nonzero = if z == 0 { u32::MAX } else { 0 };
            payload[i] = (((prod + Q2_30_HALF) >> 30) as u32) & mask_nonzero;
            meta[i] = z | sticky | sat;
        }

        Self {
            scales,
            blades,
            payload,
            meta,
        }
    }

    /// Explicit AVX2 vectorized Euclidean geometric product for all 8 lanes.
    ///
    /// - `blades`: 8-lane SWAR in a single 64-bit GP register.
    /// - `scales`: 1x SSE2 `_mm_adds_epi16` (128-bit saturating add).
    /// - `payload`: 2x AVX2 `_mm256_mul_epu32` + `_mm256_srli_epi64` + `_mm256_blend_epi32`.
    /// - `meta`: 1x 64-bit bitwise OR + mask.
    ///
    /// # Safety
    ///
    /// Caller must ensure the host CPU supports the `avx2` target feature.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn geo_mul_avx2(&self, rhs: &Self) -> Self {
        // 1. Blades: 8 lanes in parallel via 64-bit SWAR
        let blades = Self::blade_mul_euclid_swar(self.blades, rhs.blades);

        // 2. Scales: 8x i16 saturating add in a single 128-bit vector op
        let s_a = _mm_loadu_si128(self.scales.as_ptr() as *const __m128i);
        let s_b = _mm_loadu_si128(rhs.scales.as_ptr() as *const __m128i);
        let s_out = _mm_adds_epi16(s_a, s_b);
        let mut scales = [0i16; 8];
        _mm_storeu_si128(scales.as_mut_ptr() as *mut __m128i, s_out);

        // 3. Payload: 8x u32 Q2.30 multiply in 1 AVX2 register
        let p_a = _mm256_loadu_si256(self.payload.as_ptr() as *const __m256i);
        let p_b = _mm256_loadu_si256(rhs.payload.as_ptr() as *const __m256i);
        let half = _mm256_set1_epi64x(Q2_30_HALF as i64);

        // Even lanes (0, 2, 4, 6): low 32 bits of each 64-bit lane
        let prod_even = _mm256_mul_epu32(p_a, p_b);
        let res_even = _mm256_srli_epi64(_mm256_add_epi64(prod_even, half), 30);

        // Odd lanes (1, 3, 5, 7): shift down by 32, multiply, shift right by 30, shift back up by 32
        let p_a_odd = _mm256_srli_epi64(p_a, 32);
        let p_b_odd = _mm256_srli_epi64(p_b, 32);
        let prod_odd = _mm256_mul_epu32(p_a_odd, p_b_odd);
        let res_odd =
            _mm256_slli_epi64(_mm256_srli_epi64(_mm256_add_epi64(prod_odd, half), 30), 32);

        // Interleave even (mask 0) and odd (mask 1) 32-bit lanes: 0b1010_1010 = 0xAA
        let p_out = _mm256_blend_epi32(res_even, res_odd, 0xAA);
        let mut payload = [0u32; 8];
        _mm256_storeu_si256(payload.as_mut_ptr() as *mut __m256i, p_out);

        // 4. Meta: 8 bytes in a single 64-bit OR (propagating ZERO and sticky anomaly flags)
        let m_a = u64::from_ne_bytes(self.meta);
        let m_b = u64::from_ne_bytes(rhs.meta);
        let propagate_mask =
            ((VRC_META_ZERO | VRC_META_ANOMALY_MASK) as u64) * 0x0101_0101_0101_0101;
        // Detect i16 saturation by comparing wrapped add vs saturating add
        let s_wrap = _mm_add_epi16(s_a, s_b);
        let s_diff = _mm_cmpeq_epi16(s_wrap, s_out);
        let mut diff_arr = [0i16; 8];
        _mm_storeu_si128(diff_arr.as_mut_ptr() as *mut __m128i, s_diff);
        let mut meta = ((m_a | m_b) & propagate_mask).to_ne_bytes();
        for i in 0..8 {
            if diff_arr[i] == 0 {
                meta[i] |= VRC_META_SATURATED;
            }
        }

        Self {
            scales,
            blades,
            payload,
            meta,
        }
    }

    /// Automatic CPU runtime-dispatched Euclidean geometric product.
    ///
    /// Uses AVX2 when available on x86-64 (compile-time or runtime detection) and
    /// falls back transparently to the portable SWAR + Q2.30 implementation on
    /// ARM, WASM, or legacy x86 targets.
    #[inline(always)]
    pub fn geo_mul_auto(&self, rhs: &Self) -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            // SAFETY: AVX2 enabled at compile time.
            return unsafe { self.geo_mul_avx2(rhs) };
        }
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        {
            if is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 availability verified at runtime.
                return unsafe { self.geo_mul_avx2(rhs) };
            }
        }
        #[allow(unreachable_code)]
        self.geo_mul(rhs)
    }

    /// Alias for [`VrcLine64::geo_mul_auto`].
    #[inline(always)]
    pub fn geo_mul_fast(&self, rhs: &Self) -> Self {
        self.geo_mul_auto(rhs)
    }

    /// Direct 8-lane Clifford reversion `A~` (sign flip for grades 2 and 3, zero payload work).
    #[inline(always)]
    pub const fn reverse(&self) -> Self {
        Self {
            scales: self.scales,
            blades: Self::blade_reverse_swar(self.blades),
            payload: self.payload,
            meta: self.meta,
        }
    }

    /// Direct 8-lane grade involution `hat(A)` (sign flip for grades 1 and 3).
    #[inline(always)]
    pub const fn grade_involution(&self) -> Self {
        Self {
            scales: self.scales,
            blades: Self::blade_involution_swar(self.blades),
            payload: self.payload,
            meta: self.meta,
        }
    }

    /// Direct 8-lane Clifford conjugation `bar(A)` (sign flip for grades 1 and 2).
    #[inline(always)]
    pub const fn conjugation(&self) -> Self {
        Self {
            scales: self.scales,
            blades: Self::blade_conjugation_swar(self.blades),
            payload: self.payload,
            meta: self.meta,
        }
    }

    /// Direct 8-lane Cl(3,0) Hodge dual `*A = A * I^-1` (`I^-1 = -e123`).
    #[inline(always)]
    pub const fn dual_cl3(&self) -> Self {
        Self {
            scales: self.scales,
            blades: Self::blade_dual_cl3_swar(self.blades),
            payload: self.payload,
            meta: self.meta,
        }
    }

    /// Direct 8-lane outer (wedge) product `A ^ B` using SWAR bit-overlap masking.
    ///
    /// Lanes where `(mask_a & mask_b) != 0` are zeroed branchlessly.
    #[inline(always)]
    pub fn wedge(&self, rhs: &Self) -> Self {
        let (blades, z_wedge) = Self::blade_wedge_swar(self.blades, rhs.blades);
        let mut out = self.geo_mul_fast(rhs);
        out.blades = blades;
        for i in 0..8 {
            let sticky = out.meta[i] & VRC_META_ANOMALY_MASK;
            let z = (out.meta[i] | z_wedge[i]) & VRC_META_ZERO;
            out.meta[i] = z | sticky;
            if z != 0 {
                out.payload[i] = 0;
            }
        }
        out
    }

    /// Direct 8-lane left contraction `A _| B` using SWAR subset masking (`(ma & !mb) == 0`).
    #[inline(always)]
    pub fn left_contraction(&self, rhs: &Self) -> Self {
        let (blades, z_lc) = Self::blade_left_contraction_swar(self.blades, rhs.blades);
        let mut out = self.geo_mul_fast(rhs);
        out.blades = blades;
        for i in 0..8 {
            let sticky = out.meta[i] & VRC_META_ANOMALY_MASK;
            let z = (out.meta[i] | z_lc[i]) & VRC_META_ZERO;
            out.meta[i] = z | sticky;
            if z != 0 {
                out.payload[i] = 0;
            }
        }
        out
    }

    /// Direct 8-lane unit-versor blade sandwich `V x V~` in pure SWAR.
    ///
    /// Assumes `self` holds unit-magnitude Euclidean basis blades (`||V|| == 1`, `V^-1 = V~`),
    /// evaluating the blade/sign outermorphism `(V * x) * V~` in 2 SWAR ops while preserving
    /// `x`'s scales, payloads, and sticky anomaly flags (zeroing payload on zero-flagged lanes).
    #[inline(always)]
    pub fn versor_sandwich_unit(&self, x: &Self) -> Self {
        let v_rev = Self::blade_reverse_swar(self.blades);
        let vx = Self::blade_mul_euclid_swar(self.blades, x.blades);
        let blades = Self::blade_mul_euclid_swar(vx, v_rev);
        let mask_keep = u64::from_ne_bytes([VRC_META_ZERO | VRC_META_ANOMALY_MASK; 8]);
        let meta = ((u64::from_ne_bytes(self.meta) | u64::from_ne_bytes(x.meta)) & mask_keep)
            .to_ne_bytes();
        let mut payload = x.payload;
        for i in 0..8 {
            if (meta[i] & VRC_META_ZERO) != 0 {
                payload[i] = 0;
            }
        }
        Self {
            scales: x.scales,
            blades,
            payload,
            meta,
        }
    }

    /// Adds two `VrcLine64` blocks lane-wise assuming matching basis blades,
    /// aligning arbitrary exponents via `scales: [i16; 8]` in 128-bit integer arithmetic
    /// and renormalizing into `[1.0, 2.0)` Q2.30.
    ///
    /// # Performance Boundary
    ///
    /// Explicitly named `*_slow` because software exponent alignment (~87 ns/block) is
    /// intended for cold-path diagnostics or hybrid boundaries — prefer `f64` for
    /// ill-conditioned global reductions. Sets sticky `VRC_META_PRECISION_DROP` whenever
    /// `|scale_a - scale_b| > 30` causes complete truncation of the smaller operand.
    #[inline]
    pub fn add_arbitrary_scale_slow(&self, rhs: &Self) -> Self {
        let mut out = Self::zero();
        for i in 0..8 {
            let sticky_in = (self.meta[i] | rhs.meta[i]) & VRC_META_ANOMALY_MASK;
            let za = (self.meta[i] & VRC_META_ZERO) != 0 || self.payload[i] == 0;
            let zb = (rhs.meta[i] & VRC_META_ZERO) != 0 || rhs.payload[i] == 0;
            if za && zb {
                out.meta[i] = VRC_META_ZERO | sticky_in;
                continue;
            }
            if za {
                out.scales[i] = rhs.scales[i];
                out.blades[i] = rhs.blades[i];
                out.payload[i] = rhs.payload[i];
                out.meta[i] = rhs.meta[i] | sticky_in;
                continue;
            }
            if zb {
                out.scales[i] = self.scales[i];
                out.blades[i] = self.blades[i];
                out.payload[i] = self.payload[i];
                out.meta[i] = self.meta[i] | sticky_in;
                continue;
            }

            let basis = self.blades[i] & 0x0F;
            let ma = signed_q30_i64(self.blades[i], self.payload[i]);
            let mb = signed_q30_i64(rhs.blades[i], rhs.payload[i]);
            let sa = self.scales[i] as i32;
            let sb = rhs.scales[i] as i32;
            let scale_diff = (sa - sb).unsigned_abs();
            let prec_drop = if scale_diff > 30 {
                VRC_META_PRECISION_DROP
            } else {
                0
            };

            let (hi_scale, sum_i128) = if sa >= sb {
                if scale_diff >= 62 {
                    (sa, ma as i128)
                } else {
                    let aligned_a = (ma as i128) << scale_diff;
                    (sb, aligned_a + (mb as i128))
                }
            } else if scale_diff >= 62 {
                (sb, mb as i128)
            } else {
                let aligned_b = (mb as i128) << scale_diff;
                (sa, (ma as i128) + aligned_b)
            };

            if sum_i128 == 0 {
                out.blades[i] = basis;
                out.meta[i] = VRC_META_ZERO | sticky_in | prec_drop;
                continue;
            }

            let sign_bit = if sum_i128 < 0 { 0x80 } else { 0x00 };
            let mag = sum_i128.unsigned_abs();
            let lz = mag.leading_zeros();
            let msb_pos = 127 - lz as i32;
            let shift = msb_pos - 30;
            let (q30, final_scale) = if shift > 0 {
                let round = 1u128 << (shift - 1);
                let shifted = (mag + round) >> shift;
                if shifted >= (1u128 << 31) {
                    ((shifted >> 1) as u32, hi_scale + shift + 1)
                } else {
                    (shifted as u32, hi_scale + shift)
                }
            } else if shift < 0 {
                ((mag << (-shift)) as u32, hi_scale + shift)
            } else {
                (mag as u32, hi_scale)
            };

            let sat = final_scale > (i16::MAX as i32) || final_scale < (i16::MIN as i32);
            out.scales[i] = final_scale.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            out.blades[i] = basis | sign_bit;
            out.payload[i] = q30;
            let unit_flag = if out.scales[i] == 0 && q30 == Q2_30_ONE {
                VRC_META_UNIT
            } else {
                0
            };
            out.meta[i] =
                unit_flag | sticky_in | prec_drop | if sat { VRC_META_SATURATED } else { 0 };
        }
        out
    }

    /// Alias for [`VrcLine64::add_arbitrary_scale_slow`].
    #[inline]
    pub fn add_same_blade(&self, rhs: &Self) -> Self {
        self.add_arbitrary_scale_slow(rhs)
    }
}

/// Type-safe wrapper representing 8 unit-norm Clifford blades (`||b_i|| == 1`, `scales == 0`).
///
/// Guarantees at the type level that all operations remain strictly in the fast
/// multiplicative / SWAR domain without ever triggering arbitrary-scale alignment.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VrcUnitBlade64(pub VrcLine64);

impl VrcUnitBlade64 {
    /// Constructs 8 unit blades from signed basis masks (`bits [0..3]` basis, `bit 7` sign).
    #[inline(always)]
    pub const fn from_blades(blades: [u8; 8]) -> Self {
        Self(VrcLine64 {
            scales: [0; 8],
            blades,
            payload: [Q2_30_ONE; 8],
            meta: [VRC_META_UNIT; 8],
        })
    }

    /// Fast unit-blade geometric product in pure `u64` SWAR (zero payload multiply needed).
    #[inline(always)]
    pub const fn mul_unit(&self, rhs: &Self) -> Self {
        Self(VrcLine64 {
            scales: [0; 8],
            blades: VrcLine64::blade_mul_euclid_swar(self.0.blades, rhs.0.blades),
            payload: [Q2_30_ONE; 8],
            meta: [VRC_META_UNIT; 8],
        })
    }

    /// Fast unit-versor sandwich `V x V~` across 8 blades.
    #[inline(always)]
    pub fn sandwich(&self, x: &VrcLine64) -> VrcLine64 {
        self.0.versor_sandwich_unit(x)
    }
}

/// Four `VrcLine64` blocks representing 8 3D rotors/quaternions `R_k = w + x e23 + y e31 + z e12`
/// in pure SoA layout (256 bytes total = 32 bytes/rotor = 4 L1 cache lines).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VrcRotor3DBatch8 {
    pub w: VrcLine64,
    pub x: VrcLine64,
    pub y: VrcLine64,
    pub z: VrcLine64,
}

impl VrcRotor3DBatch8 {
    /// Hybrid bridge: packs 8 unit quaternions/rotors in `[w, x, y, z]` (`f32`) format into Q2.30 SoA.
    #[inline]
    pub fn from_quats_f32(quats: &[[f32; 4]; 8]) -> Self {
        let mut w = VrcLine64::zero();
        let mut x = VrcLine64::zero();
        let mut y = VrcLine64::zero();
        let mut z = VrcLine64::zero();
        for i in 0..8 {
            let (ws, wb, wp, wm) = encode_signed_q2_30_unit(quats[i][0] as f64, 0b0000);
            let (xs, xb, xp, xm) = encode_signed_q2_30_unit(quats[i][1] as f64, 0b0110);
            let (ys, yb, yp, ym) = encode_signed_q2_30_unit(quats[i][2] as f64, 0b0101);
            let (zs, zb, zp, zm) = encode_signed_q2_30_unit(quats[i][3] as f64, 0b0011);
            w.scales[i] = ws;
            w.blades[i] = wb;
            w.payload[i] = wp;
            w.meta[i] = wm;
            x.scales[i] = xs;
            x.blades[i] = xb;
            x.payload[i] = xp;
            x.meta[i] = xm;
            y.scales[i] = ys;
            y.blades[i] = yb;
            y.payload[i] = yp;
            y.meta[i] = ym;
            z.scales[i] = zs;
            z.blades[i] = zb;
            z.payload[i] = zp;
            z.meta[i] = zm;
        }
        Self { w, x, y, z }
    }

    /// Hybrid bridge: unpacks all 8 Q2.30 rotors back into `[w, x, y, z]` (`f32`) arrays.
    #[inline]
    pub fn to_quats_f32(&self) -> [[f32; 4]; 8] {
        let inv = 1.0 / (Q2_30_ONE as f64);
        let mut out = [[0.0f32; 4]; 8];
        for i in 0..8 {
            out[i] = [
                (signed_q30_i64(self.w.blades[i], self.w.payload[i]) as f64 * inv) as f32,
                (signed_q30_i64(self.x.blades[i], self.x.payload[i]) as f64 * inv) as f32,
                (signed_q30_i64(self.y.blades[i], self.y.payload[i]) as f64 * inv) as f32,
                (signed_q30_i64(self.z.blades[i], self.z.payload[i]) as f64 * inv) as f32,
            ];
        }
        out
    }

    /// Builds 8 identical 3D unit rotors from axis `(ax, ay, az)` and angle `theta_rad`.
    pub fn splat_axis_angle(ax: f64, ay: f64, az: f64, theta_rad: f64) -> Self {
        let len = (ax * ax + ay * ay + az * az).sqrt();
        let (nx, ny, nz) = (ax / len, ay / len, az / len);
        let half = 0.5 * theta_rad;
        let (s, c) = half.sin_cos();

        let (ws, wb, wp, wm) = encode_signed_q2_30_unit(c, 0b0000);
        let (xs, xb, xp, xm) = encode_signed_q2_30_unit(nx * s, 0b0110);
        let (ys, yb, yp, ym) = encode_signed_q2_30_unit(ny * s, 0b0101);
        let (zs, zb, zp, zm) = encode_signed_q2_30_unit(nz * s, 0b0011);

        Self {
            w: VrcLine64 {
                scales: [ws; 8],
                blades: [wb; 8],
                payload: [wp; 8],
                meta: [wm; 8],
            },
            x: VrcLine64 {
                scales: [xs; 8],
                blades: [xb; 8],
                payload: [xp; 8],
                meta: [xm; 8],
            },
            y: VrcLine64 {
                scales: [ys; 8],
                blades: [yb; 8],
                payload: [yp; 8],
                meta: [ym; 8],
            },
            z: VrcLine64 {
                scales: [zs; 8],
                blades: [zb; 8],
                payload: [zp; 8],
                meta: [zm; 8],
            },
        }
    }

    /// Composes 8 3D unit rotors in Q2.30 fixed-point arithmetic (Hamilton/Cl3+ even subalgebra).
    #[inline]
    pub fn compose(&self, rhs: &Self) -> Self {
        let mut out_w = VrcLine64::zero();
        let mut out_x = VrcLine64::zero();
        let mut out_y = VrcLine64::zero();
        let mut out_z = VrcLine64::zero();

        for i in 0..8 {
            let w1 = signed_q30_i64(self.w.blades[i], self.w.payload[i]);
            let x1 = signed_q30_i64(self.x.blades[i], self.x.payload[i]);
            let y1 = signed_q30_i64(self.y.blades[i], self.y.payload[i]);
            let z1 = signed_q30_i64(self.z.blades[i], self.z.payload[i]);

            let w2 = signed_q30_i64(rhs.w.blades[i], rhs.w.payload[i]);
            let x2 = signed_q30_i64(rhs.x.blades[i], rhs.x.payload[i]);
            let y2 = signed_q30_i64(rhs.y.blades[i], rhs.y.payload[i]);
            let z2 = signed_q30_i64(rhs.z.blades[i], rhs.z.payload[i]);

            let rw = round_shift_right_30(w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2);
            let rx = round_shift_right_30(w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2);
            let ry = round_shift_right_30(w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2);
            let rz = round_shift_right_30(w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2);

            store_signed_lane(&mut out_w, i, 0b0000, rw);
            store_signed_lane(&mut out_x, i, 0b0110, rx);
            store_signed_lane(&mut out_y, i, 0b0101, ry);
            store_signed_lane(&mut out_z, i, 0b0011, rz);
        }

        Self {
            w: out_w,
            x: out_x,
            y: out_y,
            z: out_z,
        }
    }

    /// Explicit AVX2 vectorized composition of 8 3D unit rotors in Q2.30 fixed-point arithmetic.
    ///
    /// Uses `_mm256_mul_epi32` (4x signed 32x32->64-bit multiplies per instruction) across
    /// split even/odd lanes, avoiding scalar loops while preserving exact Q2.30 rounding.
    ///
    /// # Safety
    ///
    /// Caller must ensure the host CPU supports the `avx2` target feature.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn compose_avx2(&self, rhs: &Self) -> Self {
        let w1 = avx2_load_signed_q30(&self.w);
        let x1 = avx2_load_signed_q30(&self.x);
        let y1 = avx2_load_signed_q30(&self.y);
        let z1 = avx2_load_signed_q30(&self.z);

        let w2 = avx2_load_signed_q30(&rhs.w);
        let x2 = avx2_load_signed_q30(&rhs.x);
        let y2 = avx2_load_signed_q30(&rhs.y);
        let z2 = avx2_load_signed_q30(&rhs.z);

        // Compute one component at a time (even + odd) to keep live YMM registers <= 12 (zero spilling)
        let rw_e = _mm256_sub_epi64(
            _mm256_sub_epi64(_mm256_mul_epi32(w1, w2), _mm256_mul_epi32(x1, x2)),
            _mm256_add_epi64(_mm256_mul_epi32(y1, y2), _mm256_mul_epi32(z1, z2)),
        );
        let w1o = _mm256_srli_epi64(w1, 32);
        let x1o = _mm256_srli_epi64(x1, 32);
        let y1o = _mm256_srli_epi64(y1, 32);
        let z1o = _mm256_srli_epi64(z1, 32);

        let w2o = _mm256_srli_epi64(w2, 32);
        let x2o = _mm256_srli_epi64(x2, 32);
        let y2o = _mm256_srli_epi64(y2, 32);
        let z2o = _mm256_srli_epi64(z2, 32);

        let rw_o = _mm256_sub_epi64(
            _mm256_sub_epi64(_mm256_mul_epi32(w1o, w2o), _mm256_mul_epi32(x1o, x2o)),
            _mm256_add_epi64(_mm256_mul_epi32(y1o, y2o), _mm256_mul_epi32(z1o, z2o)),
        );
        let out_w = avx2_pack_even_odd_to_line(rw_e, rw_o, 0b0000);

        let rx_e = _mm256_add_epi64(
            _mm256_add_epi64(_mm256_mul_epi32(w1, x2), _mm256_mul_epi32(x1, w2)),
            _mm256_sub_epi64(_mm256_mul_epi32(y1, z2), _mm256_mul_epi32(z1, y2)),
        );
        let rx_o = _mm256_add_epi64(
            _mm256_add_epi64(_mm256_mul_epi32(w1o, x2o), _mm256_mul_epi32(x1o, w2o)),
            _mm256_sub_epi64(_mm256_mul_epi32(y1o, z2o), _mm256_mul_epi32(z1o, y2o)),
        );
        let out_x = avx2_pack_even_odd_to_line(rx_e, rx_o, 0b0110);

        let ry_e = _mm256_add_epi64(
            _mm256_sub_epi64(_mm256_mul_epi32(w1, y2), _mm256_mul_epi32(x1, z2)),
            _mm256_add_epi64(_mm256_mul_epi32(y1, w2), _mm256_mul_epi32(z1, x2)),
        );
        let ry_o = _mm256_add_epi64(
            _mm256_sub_epi64(_mm256_mul_epi32(w1o, y2o), _mm256_mul_epi32(x1o, z2o)),
            _mm256_add_epi64(_mm256_mul_epi32(y1o, w2o), _mm256_mul_epi32(z1o, x2o)),
        );
        let out_y = avx2_pack_even_odd_to_line(ry_e, ry_o, 0b0101);

        let rz_e = _mm256_add_epi64(
            _mm256_add_epi64(_mm256_mul_epi32(w1, z2), _mm256_mul_epi32(x1, y2)),
            _mm256_sub_epi64(_mm256_mul_epi32(z1, w2), _mm256_mul_epi32(y1, x2)),
        );
        let rz_o = _mm256_add_epi64(
            _mm256_add_epi64(_mm256_mul_epi32(w1o, z2o), _mm256_mul_epi32(x1o, y2o)),
            _mm256_sub_epi64(_mm256_mul_epi32(z1o, w2o), _mm256_mul_epi32(y1o, x2o)),
        );
        let out_z = avx2_pack_even_odd_to_line(rz_e, rz_o, 0b0011);

        Self {
            w: out_w,
            x: out_x,
            y: out_y,
            z: out_z,
        }
    }

    /// Automatic CPU runtime-dispatched 3D rotor composition (AVX2 when available, portable fallback).
    #[inline(always)]
    pub fn compose_auto(&self, rhs: &Self) -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            // SAFETY: AVX2 enabled at compile time.
            return unsafe { self.compose_avx2(rhs) };
        }
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        {
            if is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 availability verified at runtime.
                return unsafe { self.compose_avx2(rhs) };
            }
        }
        #[allow(unreachable_code)]
        self.compose(rhs)
    }

    /// Alias for [`VrcRotor3DBatch8::compose_auto`].
    #[inline(always)]
    pub fn compose_fast(&self, rhs: &Self) -> Self {
        self.compose_auto(rhs)
    }

    /// Computes squared Euclidean norm `w^2 + x^2 + y^2 + z^2` of lane `idx` in `f64`.
    #[inline]
    pub fn norm_sq_f64(&self, idx: usize) -> f64 {
        let inv = 1.0 / (Q2_30_ONE as f64);
        let w = signed_q30_i64(self.w.blades[idx], self.w.payload[idx]) as f64 * inv;
        let x = signed_q30_i64(self.x.blades[idx], self.x.payload[idx]) as f64 * inv;
        let y = signed_q30_i64(self.y.blades[idx], self.y.payload[idx]) as f64 * inv;
        let z = signed_q30_i64(self.z.blades[idx], self.z.payload[idx]) as f64 * inv;
        w * w + x * x + y * y + z * z
    }

    /// Integer-only Newton-Raphson renormalization step in Q2.30 (`R' = R * (3 - ||R||^2) / 2`).
    ///
    /// Restores unit norm to ~0-1 ULP without calling `sqrt` or touching the FPU.
    /// Sets sticky `VRC_META_NORM_DRIFT_WARN` on any lane whose pre-renorm `| ||R||^2 - 1 | > 2^-16`.
    #[inline]
    pub fn renormalize_newton_q30(&self) -> Self {
        let mut out_w = self.w;
        let mut out_x = self.x;
        let mut out_y = self.y;
        let mut out_z = self.z;

        let three_q30: i64 = 3i64 << 30;
        let one_q30: i64 = 1i64 << 30;
        let warn_thresh: i64 = 1i64 << 14; // 2^-16 in Q2.30

        for i in 0..8 {
            let w = signed_q30_i64(self.w.blades[i], self.w.payload[i]);
            let x = signed_q30_i64(self.x.blades[i], self.x.payload[i]);
            let y = signed_q30_i64(self.y.blades[i], self.y.payload[i]);
            let z = signed_q30_i64(self.z.blades[i], self.z.payload[i]);

            let n2 = round_shift_right_30(w * w + x * x + y * y + z * z);
            let warn = if (n2 - one_q30).abs() > warn_thresh {
                VRC_META_NORM_DRIFT_WARN
            } else {
                0
            };
            // factor = (3 - ||R||^2) / 2 in Q2.30
            let factor = (three_q30 - n2) >> 1;

            let nw = round_shift_right_30(w * factor);
            let nx = round_shift_right_30(x * factor);
            let ny = round_shift_right_30(y * factor);
            let nz = round_shift_right_30(z * factor);

            store_signed_lane(&mut out_w, i, 0b0000, nw);
            store_signed_lane(&mut out_x, i, 0b0110, nx);
            store_signed_lane(&mut out_y, i, 0b0101, ny);
            store_signed_lane(&mut out_z, i, 0b0011, nz);
            out_w.meta[i] |= (self.w.meta[i] & VRC_META_ANOMALY_MASK) | warn;
        }

        Self {
            w: out_w,
            x: out_x,
            y: out_y,
            z: out_z,
        }
    }

    /// O(1) sticky audit across all 4 component lines (`w | x | y | z`).
    #[inline(always)]
    pub const fn audit_meta_or(&self) -> u8 {
        self.w.audit_meta_or()
            | self.x.audit_meta_or()
            | self.y.audit_meta_or()
            | self.z.audit_meta_or()
    }

    /// Direct GA 3D rotor sandwich product `v' = R v R~` across 8 3D vectors simultaneously
    /// using the exact geometric identity `t = 2 (q x v), v' = v + w t + (q x t)`.
    #[inline]
    pub fn sandwich_vec3(&self, v: &VrcVec3Batch8) -> VrcVec3Batch8 {
        let mut ox = VrcLine64::zero();
        let mut oy = VrcLine64::zero();
        let mut oz = VrcLine64::zero();

        for i in 0..8 {
            let rw = signed_q30_i64(self.w.blades[i], self.w.payload[i]);
            let rx = signed_q30_i64(self.x.blades[i], self.x.payload[i]);
            let ry = signed_q30_i64(self.y.blades[i], self.y.payload[i]);
            let rz = signed_q30_i64(self.z.blades[i], self.z.payload[i]);

            let vx = signed_q30_i64(v.x.blades[i], v.x.payload[i]);
            let vy = signed_q30_i64(v.y.blades[i], v.y.payload[i]);
            let vz = signed_q30_i64(v.z.blades[i], v.z.payload[i]);

            // t = 2 * (q x v) in Q2.30
            let tx = round_shift_right_30(ry * vz - rz * vy) << 1;
            let ty = round_shift_right_30(rz * vx - rx * vz) << 1;
            let tz = round_shift_right_30(rx * vy - ry * vx) << 1;

            // v' = v + w*t + (q x t)
            let nx = vx + round_shift_right_30(rw * tx + ry * tz - rz * ty);
            let ny = vy + round_shift_right_30(rw * ty + rz * tx - rx * tz);
            let nz = vz + round_shift_right_30(rw * tz + rx * ty - ry * tx);

            store_signed_lane(&mut ox, i, 0b0001, nx);
            store_signed_lane(&mut oy, i, 0b0010, ny);
            store_signed_lane(&mut oz, i, 0b0100, nz);
        }

        VrcVec3Batch8 {
            x: ox,
            y: oy,
            z: oz,
        }
    }

    /// Explicit AVX2 vectorized GA 3D rotor sandwich `v' = R v R~` across 8 3D vectors.
    ///
    /// # Safety
    ///
    /// Caller must ensure the host CPU supports the `avx2` target feature.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn sandwich_vec3_avx2(&self, v: &VrcVec3Batch8) -> VrcVec3Batch8 {
        let rw = avx2_load_signed_q30(&self.w);
        let rx = avx2_load_signed_q30(&self.x);
        let ry = avx2_load_signed_q30(&self.y);
        let rz = avx2_load_signed_q30(&self.z);

        let vx = avx2_load_signed_q30(&v.x);
        let vy = avx2_load_signed_q30(&v.y);
        let vz = avx2_load_signed_q30(&v.z);

        let rwo = _mm256_srli_epi64(rw, 32);
        let rxo = _mm256_srli_epi64(rx, 32);
        let ryo = _mm256_srli_epi64(ry, 32);
        let rzo = _mm256_srli_epi64(rz, 32);

        let vxo = _mm256_srli_epi64(vx, 32);
        let vyo = _mm256_srli_epi64(vy, 32);
        let vzo = _mm256_srli_epi64(vz, 32);

        // t = 2 * (q x v)
        let txe = _mm256_slli_epi64(
            avx2_round_shr30_i64x4(_mm256_sub_epi64(
                _mm256_mul_epi32(ry, vz),
                _mm256_mul_epi32(rz, vy),
            )),
            1,
        );
        let txo = _mm256_slli_epi64(
            avx2_round_shr30_i64x4(_mm256_sub_epi64(
                _mm256_mul_epi32(ryo, vzo),
                _mm256_mul_epi32(rzo, vyo),
            )),
            1,
        );
        let tye = _mm256_slli_epi64(
            avx2_round_shr30_i64x4(_mm256_sub_epi64(
                _mm256_mul_epi32(rz, vx),
                _mm256_mul_epi32(rx, vz),
            )),
            1,
        );
        let tyo = _mm256_slli_epi64(
            avx2_round_shr30_i64x4(_mm256_sub_epi64(
                _mm256_mul_epi32(rzo, vxo),
                _mm256_mul_epi32(rxo, vzo),
            )),
            1,
        );
        let tze = _mm256_slli_epi64(
            avx2_round_shr30_i64x4(_mm256_sub_epi64(
                _mm256_mul_epi32(rx, vy),
                _mm256_mul_epi32(ry, vx),
            )),
            1,
        );
        let tzo = _mm256_slli_epi64(
            avx2_round_shr30_i64x4(_mm256_sub_epi64(
                _mm256_mul_epi32(rxo, vyo),
                _mm256_mul_epi32(ryo, vxo),
            )),
            1,
        );

        // v' = v + w*t + (q x t)
        let nxe = avx2_round_shr30_i64x4(_mm256_add_epi64(
            _mm256_mul_epi32(rw, txe),
            _mm256_sub_epi64(_mm256_mul_epi32(ry, tze), _mm256_mul_epi32(rz, tye)),
        ));
        let nxo = _mm256_slli_epi64(
            avx2_round_shr30_i64x4(_mm256_add_epi64(
                _mm256_mul_epi32(rwo, txo),
                _mm256_sub_epi64(_mm256_mul_epi32(ryo, tzo), _mm256_mul_epi32(rzo, tyo)),
            )),
            32,
        );
        let nx = _mm256_add_epi32(vx, _mm256_blend_epi32(nxe, nxo, 0xAA));

        let nye = avx2_round_shr30_i64x4(_mm256_add_epi64(
            _mm256_mul_epi32(rw, tye),
            _mm256_sub_epi64(_mm256_mul_epi32(rz, txe), _mm256_mul_epi32(rx, tze)),
        ));
        let nyo = _mm256_slli_epi64(
            avx2_round_shr30_i64x4(_mm256_add_epi64(
                _mm256_mul_epi32(rwo, tyo),
                _mm256_sub_epi64(_mm256_mul_epi32(rzo, txo), _mm256_mul_epi32(rxo, tzo)),
            )),
            32,
        );
        let ny = _mm256_add_epi32(vy, _mm256_blend_epi32(nye, nyo, 0xAA));

        let nze = avx2_round_shr30_i64x4(_mm256_add_epi64(
            _mm256_mul_epi32(rw, tze),
            _mm256_sub_epi64(_mm256_mul_epi32(rx, tye), _mm256_mul_epi32(ry, txe)),
        ));
        let nzo = _mm256_slli_epi64(
            avx2_round_shr30_i64x4(_mm256_add_epi64(
                _mm256_mul_epi32(rwo, tzo),
                _mm256_sub_epi64(_mm256_mul_epi32(rxo, tyo), _mm256_mul_epi32(ryo, txo)),
            )),
            32,
        );
        let nz = _mm256_add_epi32(vz, _mm256_blend_epi32(nze, nzo, 0xAA));

        VrcVec3Batch8 {
            x: avx2_pack_i32x8_to_line(nx, 0b0001),
            y: avx2_pack_i32x8_to_line(ny, 0b0010),
            z: avx2_pack_i32x8_to_line(nz, 0b0100),
        }
    }

    /// Automatic CPU runtime-dispatched GA 3D rotor sandwich `R v R~`.
    #[inline(always)]
    pub fn sandwich_vec3_auto(&self, v: &VrcVec3Batch8) -> VrcVec3Batch8 {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            // SAFETY: AVX2 enabled at compile time.
            return unsafe { self.sandwich_vec3_avx2(v) };
        }
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        {
            if is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 availability verified at runtime.
                return unsafe { self.sandwich_vec3_avx2(v) };
            }
        }
        #[allow(unreachable_code)]
        self.sandwich_vec3(v)
    }

    /// Alias for [`VrcRotor3DBatch8::sandwich_vec3_auto`].
    #[inline(always)]
    pub fn sandwich_vec3_fast(&self, v: &VrcVec3Batch8) -> VrcVec3Batch8 {
        self.sandwich_vec3_auto(v)
    }
}

/// Three `VrcLine64` blocks representing 8 3D vectors `v_k = x_k e1 + y_k e2 + z_k e3` in SoA layout (192 B).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VrcVec3Batch8 {
    pub x: VrcLine64,
    pub y: VrcLine64,
    pub z: VrcLine64,
}

impl VrcVec3Batch8 {
    /// Hybrid bridge: packs 8 3D vectors (`[x, y, z]` in `f32`, `||v|| <= 1.0`) into Q2.30 SoA.
    #[inline]
    pub fn from_vecs_f32(vecs: &[[f32; 3]; 8]) -> Self {
        let mut x = VrcLine64::zero();
        let mut y = VrcLine64::zero();
        let mut z = VrcLine64::zero();
        for i in 0..8 {
            let (xs, xb, xp, xm) = encode_signed_q2_30_unit(vecs[i][0] as f64, 0b0001);
            let (ys, yb, yp, ym) = encode_signed_q2_30_unit(vecs[i][1] as f64, 0b0010);
            let (zs, zb, zp, zm) = encode_signed_q2_30_unit(vecs[i][2] as f64, 0b0100);
            x.scales[i] = xs;
            x.blades[i] = xb;
            x.payload[i] = xp;
            x.meta[i] = xm;
            y.scales[i] = ys;
            y.blades[i] = yb;
            y.payload[i] = yp;
            y.meta[i] = ym;
            z.scales[i] = zs;
            z.blades[i] = zb;
            z.payload[i] = zp;
            z.meta[i] = zm;
        }
        Self { x, y, z }
    }

    /// Hybrid bridge: unpacks all 8 Q2.30 3D vectors back into `[[f32; 3]; 8]`.
    #[inline]
    pub fn to_vecs_f32(&self) -> [[f32; 3]; 8] {
        let mut out = [[0.0f32; 3]; 8];
        for (i, slot) in out.iter_mut().enumerate() {
            let (vx, vy, vz) = self.to_f64(i);
            *slot = [vx as f32, vy as f32, vz as f32];
        }
        out
    }

    /// Builds 8 identical 3D unit-scaled vectors in Q2.30 (`||v|| <= 1.0`).
    pub fn splat(x: f64, y: f64, z: f64) -> Self {
        let (xs, xb, xp, xm) = encode_signed_q2_30_unit(x, 0b0001);
        let (ys, yb, yp, ym) = encode_signed_q2_30_unit(y, 0b0010);
        let (zs, zb, zp, zm) = encode_signed_q2_30_unit(z, 0b0100);
        Self {
            x: VrcLine64 {
                scales: [xs; 8],
                blades: [xb; 8],
                payload: [xp; 8],
                meta: [xm; 8],
            },
            y: VrcLine64 {
                scales: [ys; 8],
                blades: [yb; 8],
                payload: [yp; 8],
                meta: [ym; 8],
            },
            z: VrcLine64 {
                scales: [zs; 8],
                blades: [zb; 8],
                payload: [zp; 8],
                meta: [zm; 8],
            },
        }
    }

    /// Decodes lane `idx` as `(x, y, z)` in `f64`.
    #[inline]
    pub fn to_f64(&self, idx: usize) -> (f64, f64, f64) {
        let inv = 1.0 / (Q2_30_ONE as f64);
        (
            signed_q30_i64(self.x.blades[idx], self.x.payload[idx]) as f64 * inv,
            signed_q30_i64(self.y.blades[idx], self.y.payload[idx]) as f64 * inv,
            signed_q30_i64(self.z.blades[idx], self.z.payload[idx]) as f64 * inv,
        )
    }
}

#[inline(always)]
fn store_signed_lane(line: &mut VrcLine64, idx: usize, basis: u8, val: i64) {
    line.scales[idx] = 0;
    line.blades[idx] = basis | if val < 0 { 0x80 } else { 0x00 };
    line.payload[idx] = val.unsigned_abs() as u32;
    line.meta[idx] = if val == 0 { VRC_META_ZERO } else { 0 };
}

/// Pair of `VrcLine64` blocks representing 8 planar rotors `R_k = c_k + s_k e12` in SoA form.
///
/// Used to evaluate non-trivial iterative rotation composition (arbitrary angle `theta`)
/// against IEEE 754 `f32`/`f64` rotors without cherry-picking power-of-two unit blades.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VrcRotor2DBatch8 {
    /// Scalar (`cos(theta/2)`) lanes stored in Q2.30 with sign in `blades[i] & 0x80`.
    pub cos_line: VrcLine64,
    /// Bivector (`sin(theta/2) e12`) lanes stored in Q2.30 with sign in `blades[i] & 0x80`.
    pub sin_line: VrcLine64,
}

impl VrcRotor2DBatch8 {
    /// Builds 8 identical 2D rotors for rotation angle `theta_rad`.
    pub fn splat_angle(theta_rad: f64) -> Self {
        let half = 0.5 * theta_rad;
        let c = half.cos();
        let s = half.sin();

        let (cs, cb, cp, cm) = encode_signed_q2_30_unit(c, 0b0000);
        let (ss, sb, sp, sm) = encode_signed_q2_30_unit(s, 0b0011);

        Self {
            cos_line: VrcLine64 {
                scales: [cs; 8],
                blades: [cb; 8],
                payload: [cp; 8],
                meta: [cm; 8],
            },
            sin_line: VrcLine64 {
                scales: [ss; 8],
                blades: [sb; 8],
                payload: [sp; 8],
                meta: [sm; 8],
            },
        }
    }

    /// Composes 8 planar rotors in Q2.30: `(c1 + s1 e12)(c2 + s2 e12) = (c1*c2 - s1*s2) + (c1*s2 + s1*c2) e12`.
    #[inline]
    pub fn compose(&self, rhs: &Self) -> Self {
        let mut out_c = VrcLine64::zero();
        let mut out_s = VrcLine64::zero();

        for i in 0..8 {
            let c1 = signed_q30_i64(self.cos_line.blades[i], self.cos_line.payload[i]);
            let s1 = signed_q30_i64(self.sin_line.blades[i], self.sin_line.payload[i]);
            let c2 = signed_q30_i64(rhs.cos_line.blades[i], rhs.cos_line.payload[i]);
            let s2 = signed_q30_i64(rhs.sin_line.blades[i], rhs.sin_line.payload[i]);

            // Round-to-nearest in Q2.30
            let c_num = c1 * c2 - s1 * s2;
            let s_num = c1 * s2 + s1 * c2;

            let c_q = round_shift_right_30(c_num);
            let s_q = round_shift_right_30(s_num);

            out_c.blades[i] = if c_q < 0 { 0x80 } else { 0x00 };
            out_c.payload[i] = c_q.unsigned_abs() as u32;
            out_c.meta[i] = if c_q == 0 { VRC_META_ZERO } else { 0 };

            out_s.blades[i] = 0b0011 | if s_q < 0 { 0x80 } else { 0x00 };
            out_s.payload[i] = s_q.unsigned_abs() as u32;
            out_s.meta[i] = if s_q == 0 { VRC_META_ZERO } else { 0 };
        }

        Self {
            cos_line: out_c,
            sin_line: out_s,
        }
    }

    /// Computes the squared Euclidean norm `c^2 + s^2` of lane `idx` in `f64`.
    #[inline]
    pub fn norm_sq_f64(&self, idx: usize) -> f64 {
        let c = signed_q30_i64(self.cos_line.blades[idx], self.cos_line.payload[idx]) as f64
            / (Q2_30_ONE as f64);
        let s = signed_q30_i64(self.sin_line.blades[idx], self.sin_line.payload[idx]) as f64
            / (Q2_30_ONE as f64);
        c * c + s * s
    }
}

/// Pure `core`-compatible power-of-two helper (`2.0^exp`) via IEEE 754 exponent bit construction.
#[inline(always)]
pub(crate) fn pow2_f64_core(exp: i32) -> f64 {
    if exp < -1022 {
        // Subnormal or underflow path
        if exp < -1074 {
            return 0.0;
        }
        let shift = (exp + 1074) as u32;
        return f64::from_bits(1u64 << shift);
    }
    if exp > 1023 {
        return f64::INFINITY;
    }
    let biased = (exp + 1023) as u64;
    f64::from_bits(biased << 52)
}

/// Shared deduplicated AVX2 helper: loads 8 Q2.30 signed lanes from `VrcLine64` into `__m256i`.
///
/// # Safety
///
/// Caller must ensure `avx2` is enabled on the host CPU.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_load_signed_q30(line: &VrcLine64) -> __m256i {
    // SAFETY: `line.payload` is `[u32; 8]` (32 B) and `line.blades` is `[u8; 8]` (8 B).
    let mag = _mm256_loadu_si256(line.payload.as_ptr() as *const __m256i);
    let blades64 = _mm_loadl_epi64(line.blades.as_ptr() as *const __m128i);
    let sign_mask = _mm256_srai_epi32(_mm256_cvtepi8_epi32(blades64), 31);
    _mm256_sub_epi32(_mm256_xor_si256(mag, sign_mask), sign_mask)
}

/// Shared deduplicated AVX2 helper: symmetric round-half-away-from-zero `>> 30` on 4x `i64`.
///
/// # Safety
///
/// Caller must ensure `avx2` is enabled on the host CPU.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_round_shr30_i64x4(v: __m256i) -> __m256i {
    let half = _mm256_set1_epi64x(Q2_30_HALF as i64);
    let zero = _mm256_setzero_si256();
    let neg_mask = _mm256_cmpgt_epi64(zero, v);
    let abs_v = _mm256_sub_epi64(_mm256_xor_si256(v, neg_mask), neg_mask);
    let q = _mm256_srli_epi64(_mm256_add_epi64(abs_v, half), 30);
    _mm256_sub_epi64(_mm256_xor_si256(q, neg_mask), neg_mask)
}

/// Shared deduplicated AVX2 helper: packs 8 signed `i32` lanes into a `VrcLine64` without scalar loops.
///
/// # Safety
///
/// Caller must ensure `avx2` is enabled on the host CPU.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_pack_i32x8_to_line(signed_res: __m256i, basis: u8) -> VrcLine64 {
    let mag = _mm256_abs_epi32(signed_res);
    let mut payload = [0u32; 8];
    // SAFETY: `payload` is `[u32; 8]` (32 B).
    _mm256_storeu_si256(payload.as_mut_ptr() as *mut __m256i, mag);

    let sign_32 = _mm256_and_si256(_mm256_srli_epi32(signed_res, 24), _mm256_set1_epi32(0x80));
    let zero_32 = _mm256_and_si256(
        _mm256_cmpeq_epi32(signed_res, _mm256_setzero_si256()),
        _mm256_set1_epi32(1),
    );
    let basis_32 = _mm256_or_si256(sign_32, _mm256_set1_epi32(basis as i32));

    let b_16 = _mm_packus_epi32(
        _mm256_castsi256_si128(basis_32),
        _mm256_extracti128_si256(basis_32, 1),
    );
    let b_8 = _mm_packus_epi16(b_16, b_16);
    let blades = (_mm_cvtsi128_si64(b_8) as u64).to_ne_bytes();

    let z_16 = _mm_packus_epi32(
        _mm256_castsi256_si128(zero_32),
        _mm256_extracti128_si256(zero_32, 1),
    );
    let z_8 = _mm_packus_epi16(z_16, z_16);
    let meta = (_mm_cvtsi128_si64(z_8) as u64).to_ne_bytes();

    VrcLine64 {
        scales: [0; 8],
        blades,
        payload,
        meta,
    }
}

/// Shared deduplicated AVX2 helper: rounds split even/odd `i64x4` lanes and packs into `VrcLine64`.
///
/// # Safety
///
/// Caller must ensure `avx2` is enabled on the host CPU.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_pack_even_odd_to_line(even: __m256i, odd: __m256i, basis: u8) -> VrcLine64 {
    let q_even = avx2_round_shr30_i64x4(even);
    let q_odd = _mm256_slli_epi64(avx2_round_shr30_i64x4(odd), 32);
    let signed_res = _mm256_blend_epi32(q_even, q_odd, 0xAA);
    avx2_pack_i32x8_to_line(signed_res, basis)
}

#[inline(always)]
fn encode_signed_q2_30_unit(v: f64, basis: u8) -> (i16, u8, u32, u8) {
    let sign_bit = if v.is_sign_negative() { 0x80 } else { 0x00 };
    let q = (v.abs() * (Q2_30_ONE as f64) + 0.5) as u32;
    let meta = if q == 0 { VRC_META_ZERO } else { VRC_META_UNIT };
    (0, (basis & 0x0F) | sign_bit, q, meta)
}

#[inline(always)]
fn signed_q30_i64(blade: u8, payload: u32) -> i64 {
    let v = payload as i64;
    if (blade & 0x80) != 0 {
        -v
    } else {
        v
    }
}

#[inline(always)]
fn round_shift_right_30(x: i64) -> i64 {
    if x >= 0 {
        (x + (Q2_30_HALF as i64)) >> 30
    } else {
        -(((-x) + (Q2_30_HALF as i64)) >> 30)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, offset_of, size_of};

    #[test]
    fn test_dop_cache_line_contract() {
        assert_eq!(size_of::<VrcLine64>(), 64);
        assert_eq!(align_of::<VrcLine64>(), 64);
        assert_eq!(offset_of!(VrcLine64, scales), 0);
        assert_eq!(offset_of!(VrcLine64, blades), 16);
        assert_eq!(offset_of!(VrcLine64, payload), 24);
        assert_eq!(offset_of!(VrcLine64, meta), 56);
    }

    #[test]
    fn test_clifford_anticommutativity_via_intrinsics() {
        let e1: u8 = 0b0001;
        let e2: u8 = 0b0010;
        let e12: u8 = 0b0011;

        assert_eq!(VrcLine64::blade_mul_euclid(e1, e2), e12);
        assert_eq!(VrcLine64::blade_mul_euclid(e2, e1), e12 | 0x80);
        assert_eq!(VrcLine64::blade_mul_euclid(e1, e1), 0b0000);
        assert_eq!(VrcLine64::blade_mul_euclid(e12, e12), 0x80);
    }

    #[test]
    fn test_swar_matches_scalar_exhaustively() {
        // Exhaustively verify all 32x32 combinations of (sign, 4-bit basis)
        for sign_a in [0u8, 0x80] {
            for mask_a in 0u8..16 {
                let a_val = sign_a | mask_a;
                for sign_b in [0u8, 0x80] {
                    for mask_b in 0u8..16 {
                        let b_val = sign_b | mask_b;
                        let expected = VrcLine64::blade_mul_euclid(a_val, b_val);
                        let swar = VrcLine64::blade_mul_euclid_swar([a_val; 8], [b_val; 8]);
                        assert_eq!(swar, [expected; 8]);

                        // Also check mixed STA Cl(1,3) (neg_mask=0b1110) and PGA Cl*(3,0,1) (zero_mask=0b0001)
                        let (exp_sta, z_sta) =
                            VrcLine64::blade_mul_metric(a_val, b_val, 0b1110, 0b0000);
                        let (sw_sta, sw_z_sta) = VrcLine64::blade_mul_metric_swar(
                            [a_val; 8], [b_val; 8], 0b1110, 0b0000,
                        );
                        assert_eq!(sw_sta, [exp_sta; 8]);
                        assert_eq!(sw_z_sta, [if z_sta { 1 } else { 0 }; 8]);

                        let (exp_pga, z_pga) =
                            VrcLine64::blade_mul_metric(a_val, b_val, 0b0000, 0b0001);
                        let (sw_pga, sw_z_pga) = VrcLine64::blade_mul_metric_swar(
                            [a_val; 8], [b_val; 8], 0b0000, 0b0001,
                        );
                        assert_eq!(sw_pga, [exp_pga; 8]);
                        assert_eq!(sw_z_pga, [if z_pga { 1 } else { 0 }; 8]);
                    }
                }
            }
        }
    }

    #[test]
    fn test_avx2_parity_with_portable() {
        let a = VrcLine64 {
            scales: [-5, 0, 12, 300, -100, 7, 1, 32760],
            blades: [0x01, 0x82, 0x03, 0x87, 0x0F, 0x80, 0x05, 0x8A],
            payload: [
                Q2_30_ONE,
                Q2_30_ONE + 123_456,
                Q2_30_ONE / 2,
                0x5555_5555,
                0x4000_0001,
                0x3FFF_FFFF,
                0x7000_0000,
                0x2AAA_AAAA,
            ],
            meta: [0, 0, 1, 0, 0, 0, 1, 0],
        };
        let b = VrcLine64 {
            scales: [3, -2, 10, -50, 100, 9, -1, 100],
            blades: [0x02, 0x01, 0x03, 0x0F, 0x83, 0x80, 0x0A, 0x05],
            payload: [
                Q2_30_ONE,
                0x6000_0000,
                Q2_30_ONE,
                0x4000_1234,
                0x3000_0000,
                0x4000_0000,
                0x4123_4567,
                0x5000_0000,
            ],
            meta: [0, 1, 0, 0, 0, 0, 0, 0],
        };

        let portable = a.geo_mul(&b);
        let fast = a.geo_mul_fast(&b);
        assert_eq!(portable, fast);

        // Verify exact parity of AVX2 3D rotor composition against scalar reference
        let r1 = VrcRotor3DBatch8::splat_axis_angle(1.0, -2.0, 3.0, 0.731);
        let r2 = VrcRotor3DBatch8::splat_axis_angle(-0.5, 1.5, -0.25, 1.19);
        assert_eq!(r1.compose(&r2), r1.compose_fast(&r2));

        // Verify exact parity and geometric correctness of AVX2 3D rotor sandwich R v R~
        let v = VrcVec3Batch8::splat(0.6, -0.3, 0.5);
        assert_eq!(r1.sandwich_vec3(&v), r1.sandwich_vec3_fast(&v));

        // 90-degree rotation around +Z maps +e1 (1, 0, 0) -> +e2 (0, 1, 0)
        let rot_z90 =
            VrcRotor3DBatch8::splat_axis_angle(0.0, 0.0, 1.0, core::f64::consts::FRAC_PI_2);
        let vx = VrcVec3Batch8::splat(1.0, 0.0, 0.0);
        let rotated = rot_z90.sandwich_vec3_fast(&vx).to_f64(0);
        assert!(rotated.0.abs() < 1e-8 && (rotated.1 - 1.0).abs() < 1e-8 && rotated.2.abs() < 1e-8);
    }

    #[test]
    fn test_direct_ga_operators_swar_axioms() {
        // 1. Reversion, involution, conjugation signs across grades 0..4
        // blades: [1 (g0), e1 (g1), e12 (g2), e123 (g3), e1234 (g4), ...]
        let b = [0x00, 0x01, 0x03, 0x07, 0x0F, 0x81, 0x83, 0x87];
        // Reverse flips grades 2, 3
        assert_eq!(
            VrcLine64::blade_reverse_swar(b),
            [0x00, 0x01, 0x83, 0x87, 0x0F, 0x81, 0x03, 0x07]
        );
        // Grade involution flips grades 1, 3
        assert_eq!(
            VrcLine64::blade_involution_swar(b),
            [0x00, 0x81, 0x03, 0x87, 0x0F, 0x01, 0x83, 0x07]
        );
        // Clifford conjugation flips grades 1, 2
        assert_eq!(
            VrcLine64::blade_conjugation_swar(b),
            [0x00, 0x81, 0x83, 0x07, 0x0F, 0x01, 0x03, 0x87]
        );

        // 2. Wedge product: e1 ^ e2 = +e12, e1 ^ e1 = 0
        let a = VrcLine64 {
            scales: [0; 8],
            blades: [0x01, 0x01, 0x02, 0x03, 0x01, 0x02, 0x04, 0x00],
            payload: [Q2_30_ONE; 8],
            meta: [0; 8],
        };
        let rhs = VrcLine64 {
            scales: [0; 8],
            blades: [0x02, 0x01, 0x01, 0x04, 0x03, 0x04, 0x01, 0x07],
            payload: [Q2_30_ONE; 8],
            meta: [0; 8],
        };
        let w = a.wedge(&rhs);
        assert_eq!(w.blades[0], 0x03); // e1 ^ e2 = +e12
        assert_eq!(w.meta[0], 0);
        assert_eq!(w.meta[1], VRC_META_ZERO); // e1 ^ e1 = 0
        assert_eq!(w.payload[1], 0);
        assert_eq!(w.blades[2], 0x83); // e2 ^ e1 = -e12
        assert_eq!(w.blades[3], 0x07); // e12 ^ e3 = +e123
        assert_eq!(w.meta[4], VRC_META_ZERO); // e1 ^ e12 = 0

        // 3. Left contraction: e1 _| e12 = +e2, e2 _| e12 = -e1, e12 _| e1 = 0
        let lc_a = VrcLine64 {
            scales: [0; 8],
            blades: [0x01, 0x02, 0x03, 0x04, 0x01, 0x02, 0x03, 0x07],
            payload: [Q2_30_ONE; 8],
            meta: [0; 8],
        };
        let lc_b = VrcLine64 {
            scales: [0; 8],
            blades: [0x03, 0x03, 0x01, 0x03, 0x07, 0x07, 0x07, 0x07],
            payload: [Q2_30_ONE; 8],
            meta: [0; 8],
        };
        let lc = lc_a.left_contraction(&lc_b);
        assert_eq!(lc.blades[0], 0x02); // e1 _| e12 = +e2
        assert_eq!(lc.blades[1], 0x81); // e2 _| e12 = -e1
        assert_eq!(lc.meta[2], VRC_META_ZERO); // e12 _| e1 = 0
        assert_eq!(lc.meta[3], VRC_META_ZERO); // e3 _| e12 = 0

        // 4. Hodge dual in Cl(3,0): *(e1 ^ e2) = e12 * (-e123) = +e3
        let e12 = VrcLine64 {
            scales: [0; 8],
            blades: [0x03; 8],
            payload: [Q2_30_ONE; 8],
            meta: [0; 8],
        };
        assert_eq!(e12.dual_cl3().blades, [0x04; 8]);

        // 5. Unit versor reflection sandwich: e1 * e2 * e1~ = -e2, e1 * e1 * e1~ = +e1
        let refl_e1 = VrcLine64 {
            scales: [0; 8],
            blades: [0x01; 8],
            payload: [Q2_30_ONE; 8],
            meta: [VRC_META_UNIT; 8],
        };
        let probe = VrcLine64 {
            scales: [0; 8],
            blades: [0x01, 0x02, 0x04, 0x03, 0x01, 0x02, 0x04, 0x07],
            payload: [Q2_30_ONE; 8],
            meta: [0; 8],
        };
        let sand = refl_e1.versor_sandwich_unit(&probe);
        assert_eq!(sand.blades[0], 0x01); // e1 e1 e1 = +e1
        assert_eq!(sand.blades[1], 0x82); // e1 e2 e1 = -e2
        assert_eq!(sand.blades[2], 0x84); // e1 e3 e1 = -e3
    }

    #[test]
    fn test_hybrid_ieee_bridges_and_auto_dispatch() {
        let vals_f32: [f32; 8] = [-3.5, 0.0, 0.25, 1.0, 12.75, -0.001, 1024.0, 7.125];
        let masks: [u8; 8] = [0x01, 0x00, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07];
        let line = VrcLine64::from_f32_slice(&vals_f32, &masks);
        let back = line.to_f32_array();
        for i in 0..8 {
            assert!((back[i] - vals_f32[i]).abs() <= 1e-6 * vals_f32[i].abs().max(1.0));
        }

        let unit_rhs = VrcLine64::identity();
        assert_eq!(line.geo_mul_auto(&unit_rhs), line.geo_mul(&unit_rhs));

        let quats = [[0.70710677_f32, 0.0, 0.0, 0.70710677]; 8];
        let rot = VrcRotor3DBatch8::from_quats_f32(&quats);
        let back_q = rot.to_quats_f32();
        for k in 0..4 {
            assert!((back_q[0][k] - quats[0][k]).abs() < 1e-6);
        }

        let vecs = [[1.0_f32, 0.0, 0.0]; 8];
        let v_batch = VrcVec3Batch8::from_vecs_f32(&vecs);
        let rotated = rot.sandwich_vec3_auto(&v_batch).to_vecs_f32();
        assert!(rotated[0][0].abs() < 1e-6 && (rotated[0][1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_precision_norm_stability_unit_blade() {
        let line = VrcLine64 {
            scales: [0; 8],
            blades: [0b0011; 8], // bivector e12
            payload: [Q2_30_ONE; 8],
            meta: [0; 8],
        };

        let mut acc = line;
        for _ in 0..100_000 {
            acc = acc.geo_mul_fast(&line);
        }

        assert_eq!(acc.payload, [Q2_30_ONE; 8]);
        // 1 + 100_000 = 100_001 = 4*25000 + 1 => e12^(4k+1) = +e12
        assert_eq!(acc.blades, [0b0011; 8]);
    }
}
