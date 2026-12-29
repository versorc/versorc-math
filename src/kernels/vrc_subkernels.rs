// ============================================================================
// VERSORC-MATH: VrcBlock64 & VrcQuire64 — 64-BYTE ADDITIVE & REDUCTION SUB-KERNELS
// License: Apache-2.0
//
// Completes the 64-byte L1 DOP family by attacking the additive / global-reduction
// half of numerical computing where per-lane `VrcLine64::add_arbitrary_scale_slow`
// pays software exponent-alignment overhead:
//   1. `VrcBlock64` (64 B): Block-Floating-Point with 1 shared `block_scale: i16`
//      and 14 signed Q3.29 `i32` lanes (4.57 B/elem, single-cycle vector add).
//   2. `VrcQuire64` (64 B): 448-bit exact two's-complement integer super-accumulator
//      (`[u64; 7]` spanning 2^-128 .. 2^+319) for bit-exact, order-independent,
//      catastrophic-cancellation-proof global sums and dot products.
// ============================================================================

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::vrc_line64::{
    pow2_f64_core as pow2_f64_sub, VrcLine64, VRC_META_PRECISION_DROP, VRC_META_SATURATED,
    VRC_META_ZERO,
};

/// 64-byte L1 cache-line Block-Floating-Point block: 14 signed Q3.29 lanes sharing one `block_scale`.
///
/// Layout (64 bytes exact, 0 padding):
/// - `lanes: [i32; 14]` (56 B, offset 0..55): signed fixed-point mantissas (first 8 aligned to 32 B for AVX2)
/// - `block_scale: i16` ( 2 B, offset 56..57): shared power-of-two exponent for all 14 lanes
/// - `blade: u8`        ( 1 B, offset 58): shared Clifford basis mask (`e1..e4`)
/// - `meta: u8`         ( 1 B, offset 59): sticky status flags (`ZERO`, `SATURATED`, `PRECISION_DROP`)
/// - `active_lanes: u32`( 4 B, offset 60..63): number of populated lanes (`0..=14`)
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VrcBlock64 {
    pub lanes: [i32; 14],
    pub block_scale: i16,
    pub blade: u8,
    pub meta: u8,
    pub active_lanes: u32,
}

impl VrcBlock64 {
    /// Creates a zeroed block with `VRC_META_ZERO`.
    #[inline(always)]
    pub const fn zero() -> Self {
        Self {
            lanes: [0; 14],
            block_scale: 0,
            blade: 0,
            meta: VRC_META_ZERO,
            active_lanes: 0,
        }
    }

    /// Encodes up to 14 `f64` values sharing a common block exponent (`max |v_i|` sets `block_scale`).
    ///
    /// Uses Q3.29 inside the block (`1.0 == 1 << 29`) so adding two same-scale blocks never
    /// overflows `i32` before optional renormalization.
    #[inline]
    pub fn from_f64_slice(values: &[f64; 14], blade: u8) -> Self {
        let mut max_abs = 0.0_f64;
        let mut had_non_finite = false;
        for &v in values {
            if v.is_finite() {
                max_abs = max_abs.max(v.abs());
            } else {
                had_non_finite = true;
            }
        }
        if max_abs == 0.0 {
            let mut z = Self::zero();
            if had_non_finite {
                z.meta |= VRC_META_SATURATED;
            }
            return z;
        }

        // Determine shared exponent so max_abs / 2^block_scale lies in [0.5, 1.0)
        let bits = max_abs.to_bits();
        let exp = (((bits >> 52) & 0x7FF) as i32 - 1023) + 1;
        let block_scale = exp.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        // Scale factor to map into signed Q3.29 (range [-2^29, +2^29])
        let scale_inv = pow2_f64_sub(29 - (block_scale as i32));

        let mut lanes = [0i32; 14];
        for i in 0..14 {
            if !values[i].is_finite() {
                lanes[i] = 0;
                continue;
            }
            let scaled = values[i] * scale_inv;
            lanes[i] = if scaled >= 0.0 {
                (scaled + 0.5) as i32
            } else {
                -(((-scaled) + 0.5) as i32)
            };
        }

        Self {
            lanes,
            block_scale,
            blade: blade & 0x0F,
            meta: if had_non_finite {
                VRC_META_SATURATED
            } else {
                0
            },
            active_lanes: 14,
        }
    }

    /// Decodes all 14 lanes back to `[f64; 14]`.
    #[inline]
    pub fn to_f64_array(&self) -> [f64; 14] {
        let factor = pow2_f64_sub((self.block_scale as i32) - 29);
        let mut out = [0.0_f64; 14];
        for i in 0..14 {
            out[i] = (self.lanes[i] as f64) * factor;
        }
        out
    }

    /// Fast block addition when both blocks share an exponent (or shifts the smaller block's
    /// mantissas right by a single uniform `delta` across all 14 lanes).
    #[inline(always)]
    pub fn add_block(&self, rhs: &Self) -> Self {
        let sticky = (self.meta | rhs.meta) & (VRC_META_SATURATED | VRC_META_PRECISION_DROP);
        let diff = (self.block_scale as i32) - (rhs.block_scale as i32);
        let mut lanes = [0i32; 14];

        let (out_scale, drop_flag) = if diff == 0 {
            for i in 0..14 {
                lanes[i] = self.lanes[i].saturating_add(rhs.lanes[i]);
            }
            (self.block_scale, 0u8)
        } else if diff > 0 {
            let sh = diff as u32;
            if sh >= 31 {
                lanes = self.lanes;
                (self.block_scale, VRC_META_PRECISION_DROP)
            } else {
                for i in 0..14 {
                    lanes[i] = self.lanes[i].saturating_add(rhs.lanes[i] >> sh);
                }
                (self.block_scale, 0u8)
            }
        } else {
            let sh = (-diff) as u32;
            if sh >= 31 {
                lanes = rhs.lanes;
                (rhs.block_scale, VRC_META_PRECISION_DROP)
            } else {
                for i in 0..14 {
                    lanes[i] = (self.lanes[i] >> sh).saturating_add(rhs.lanes[i]);
                }
                (rhs.block_scale, 0u8)
            }
        };

        Self {
            lanes,
            block_scale: out_scale,
            blade: self.blade,
            meta: sticky | drop_flag,
            active_lanes: self.active_lanes.max(rhs.active_lanes),
        }
    }

    /// Explicit AVX2 + SSE2 vectorized block addition (fast path for equal or shifted shared scale).
    ///
    /// # Safety
    ///
    /// Caller must ensure the host CPU supports the `avx2` target feature.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn add_block_avx2(&self, rhs: &Self) -> Self {
        let sticky = (self.meta | rhs.meta) & (VRC_META_SATURATED | VRC_META_PRECISION_DROP);
        let diff = (self.block_scale as i32) - (rhs.block_scale as i32);
        let mut lanes = [0i32; 14];

        if diff == 0 {
            // SAFETY: `self.lanes` and `rhs.lanes` have 14 `i32` elements; offsets 0..8 and 8..12 are in-bounds.
            let a0 = _mm256_loadu_si256(self.lanes.as_ptr() as *const __m256i);
            let b0 = _mm256_loadu_si256(rhs.lanes.as_ptr() as *const __m256i);
            _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, _mm256_add_epi32(a0, b0));

            let a1 = _mm_loadu_si128(self.lanes.as_ptr().add(8) as *const __m128i);
            let b1 = _mm_loadu_si128(rhs.lanes.as_ptr().add(8) as *const __m128i);
            _mm_storeu_si128(
                lanes.as_mut_ptr().add(8) as *mut __m128i,
                _mm_add_epi32(a1, b1),
            );

            lanes[12] = self.lanes[12].wrapping_add(rhs.lanes[12]);
            lanes[13] = self.lanes[13].wrapping_add(rhs.lanes[13]);

            return Self {
                lanes,
                block_scale: self.block_scale,
                blade: self.blade,
                meta: sticky,
                active_lanes: self.active_lanes.max(rhs.active_lanes),
            };
        }

        // General shifted path falls back to portable uniform-shift implementation
        self.add_block(rhs)
    }

    /// Runtime-dispatched fast block addition.
    #[inline(always)]
    pub fn add_block_auto(&self, rhs: &Self) -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            // SAFETY: AVX2 enabled at compile time.
            return unsafe { self.add_block_avx2(rhs) };
        }
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        {
            if is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 availability verified at runtime.
                return unsafe { self.add_block_avx2(rhs) };
            }
        }
        #[allow(unreachable_code)]
        self.add_block(rhs)
    }
}

/// 64-byte L1 cache-line exact integer super-accumulator (448-bit Mini-Quire / Kulisch).
///
/// Stores an exact two's-complement 448-bit integer (`words: [u64; 7]`) anchored at
/// `2^base_exp` (default `base_exp = -128`, covering `2^-128 .. 2^+319` with zero rounding
/// loss). Guarantees **strict associativity** (`(a + b) + c == a + (b + c)` bit-for-bit)
/// and immunity to catastrophic cancellation (e.g. `(1e20 + 1.0) - 1e20 == 1.0` exact).
///
/// Layout (64 bytes exact, 0 padding):
/// - `words: [u64; 7]` (56 B, offset 0..55): little-endian 448-bit two's-complement integer
/// - `count: u32`      ( 4 B, offset 56..59): accumulated term counter
/// - `base_exp: i16`   ( 2 B, offset 60..61): bit-0 exponent anchor (default `-128`)
/// - `meta: u8`        ( 1 B, offset 62): sticky status flags (`SATURATED`, `PRECISION_DROP`)
/// - `blade: u8`       ( 1 B, offset 63): accumulated blade tag
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VrcQuire64 {
    pub words: [u64; 7],
    pub count: u32,
    pub base_exp: i16,
    pub meta: u8,
    pub blade: u8,
}

impl VrcQuire64 {
    /// Creates an empty 448-bit exact super-accumulator anchored at `2^-128` (range `2^-128 .. 2^+319`).
    #[inline(always)]
    pub const fn new() -> Self {
        Self::with_base_exp(-128)
    }

    /// Creates an empty 448-bit exact super-accumulator anchored at `2^base_exp`.
    #[inline(always)]
    pub const fn with_base_exp(base_exp: i16) -> Self {
        Self {
            words: [0; 7],
            count: 0,
            base_exp,
            meta: 0,
            blade: 0,
        }
    }

    /// Adds a single `(scale, signed_blade, payload, meta)` lane into the 448-bit accumulator.
    #[inline]
    pub fn accumulate_lane(&mut self, scale: i16, blade: u8, payload: u32, meta: u8) {
        self.meta |= meta & (VRC_META_SATURATED | VRC_META_PRECISION_DROP);
        if (meta & VRC_META_ZERO) != 0 || payload == 0 {
            return;
        }
        let neg = (blade & 0x80) != 0;
        // Value = (-1)^neg * payload * 2^(scale - 30).
        // Bit offset relative to `base_exp`:
        let bit_pos = (scale as i32 - 30) - (self.base_exp as i32);
        if bit_pos < -31 {
            self.meta |= VRC_META_PRECISION_DROP;
            return;
        }
        if bit_pos > 447 - 32 {
            self.meta |= VRC_META_SATURATED;
            return;
        }

        // Split shifted 32-bit payload across at most two adjacent 64-bit words
        let (word_idx, lo_part, hi_part) = if bit_pos >= 0 {
            let w_idx = (bit_pos as usize) / 64;
            let b_off = (bit_pos as u32) % 64;
            let p = payload as u64;
            let lo = p << b_off;
            let hi = if b_off == 0 { 0 } else { p >> (64 - b_off) };
            (w_idx, lo, hi)
        } else {
            // Partially below bit 0: right-shift with precision-drop sticky notice
            self.meta |= VRC_META_PRECISION_DROP;
            let rsh = (-bit_pos) as u32;
            (0usize, (payload as u64) >> rsh, 0u64)
        };

        if !neg {
            self.add_u128_at(word_idx, lo_part, hi_part);
        } else {
            self.sub_u128_at(word_idx, lo_part, hi_part);
        }
        self.count = self.count.saturating_add(1);
    }

    /// Accumulates all 8 lanes of a `VrcLine64` block into this 448-bit exact super-accumulator.
    #[inline]
    pub fn accumulate_line(&mut self, line: &VrcLine64) {
        for i in 0..8 {
            self.accumulate_lane(
                line.scales[i],
                line.blades[i],
                line.payload[i],
                line.meta[i],
            );
        }
    }

    /// Accumulates an IEEE 754 `f64` value directly (via exact mantissa/exponent split).
    /// Non-finite inputs (`NaN`/`Inf`) are ignored and flag `VRC_META_SATURATED`.
    #[inline]
    pub fn accumulate_f64(&mut self, value: f64) {
        if value == 0.0 {
            return;
        }
        if !value.is_finite() {
            self.meta |= VRC_META_SATURATED;
            return;
        }
        let neg = value.is_sign_negative();
        let bits = value.abs().to_bits();
        let biased_exp = ((bits >> 52) & 0x7FF) as i32;
        let frac = bits & ((1u64 << 52) - 1);
        let (exp, mant53) = if biased_exp == 0 {
            (-1022, frac) // IEEE-754 subnormal f64: no implicit leading 1 bit
        } else {
            (biased_exp - 1023, frac | (1u64 << 52))
        };
        // Value = mant53 * 2^(exp - 52)
        let bit_pos = (exp - 52) - (self.base_exp as i32);
        if bit_pos < -52 {
            self.meta |= VRC_META_PRECISION_DROP;
            return;
        }
        if bit_pos > 447 - 54 {
            self.meta |= VRC_META_SATURATED;
            return;
        }
        let (word_idx, lo_part, hi_part) = if bit_pos >= 0 {
            let w_idx = (bit_pos as usize) / 64;
            let b_off = (bit_pos as u32) % 64;
            let lo = mant53 << b_off;
            let hi = if b_off == 0 {
                0
            } else {
                mant53 >> (64 - b_off)
            };
            (w_idx, lo, hi)
        } else {
            self.meta |= VRC_META_PRECISION_DROP;
            (0usize, mant53 >> ((-bit_pos) as u32), 0u64)
        };
        if !neg {
            self.add_u128_at(word_idx, lo_part, hi_part);
        } else {
            self.sub_u128_at(word_idx, lo_part, hi_part);
        }
        self.count = self.count.saturating_add(1);
    }

    /// Associative tree-reduction merge of two `VrcQuire64` accumulators with matching `base_exp`.
    #[inline]
    pub fn merge(&mut self, other: &Self) {
        assert_eq!(
            self.base_exp, other.base_exp,
            "VrcQuire64::merge requires matching base_exp ({} vs {})",
            self.base_exp, other.base_exp
        );
        let mut carry = 0u64;
        for w in 0..7 {
            let (s1, c1) = self.words[w].overflowing_add(other.words[w]);
            let (s2, c2) = s1.overflowing_add(carry);
            self.words[w] = s2;
            carry = u64::from(c1) + u64::from(c2);
        }
        self.count = self.count.saturating_add(other.count);
        self.meta |= other.meta;
    }

    /// Exact 448-bit cancellation-free dot product oracle over two `f32` slices.
    /// Useful for auditing long-context FlashAttention / KV-Cache quantization drift without
    /// IEEE-754 summation order artifacts.
    #[inline]
    pub fn dot_f32_exact(a: &[f32], b: &[f32]) -> f64 {
        Self::dot_f32_exact_checked(a, b).0
    }

    /// Checked variant of `dot_f32_exact` returning `(value, meta_flags)` so callers can
    /// detect `VRC_META_PRECISION_DROP` or `VRC_META_SATURATED` explicitly.
    #[inline]
    pub fn dot_f32_exact_checked(a: &[f32], b: &[f32]) -> (f64, u8) {
        assert_eq!(a.len(), b.len(), "dot_f32_exact slice length mismatch");
        let mut q = Self::new();
        for (&av, &bv) in a.iter().zip(b.iter()) {
            q.accumulate_f64((av as f64) * (bv as f64));
        }
        (q.to_f64(), q.meta)
    }

    /// Exact 448-bit cancellation-free sum oracle over an `f64` slice.
    #[inline]
    pub fn sum_f64_exact(vals: &[f64]) -> f64 {
        Self::sum_f64_exact_checked(vals).0
    }

    /// Checked variant of `sum_f64_exact` returning `(value, meta_flags)` so callers can
    /// detect `VRC_META_PRECISION_DROP` or `VRC_META_SATURATED` explicitly.
    #[inline]
    pub fn sum_f64_exact_checked(vals: &[f64]) -> (f64, u8) {
        let mut q = Self::new();
        for &v in vals {
            q.accumulate_f64(v);
        }
        (q.to_f64(), q.meta)
    }

    /// Converts the exact 448-bit super-accumulator once at the end of a reduction to `f64`.
    #[inline]
    pub fn to_f64(&self) -> f64 {
        let neg = (self.words[6] & (1u64 << 63)) != 0;
        let mut mag = self.words;
        if neg {
            // Two's complement negate 448-bit integer
            let mut carry = 1u64;
            for w in &mut mag {
                let (s, c) = (!*w).overflowing_add(carry);
                *w = s;
                carry = u64::from(c);
            }
        }

        // Find highest non-zero word
        let mut top = 6isize;
        while top >= 0 && mag[top as usize] == 0 {
            top -= 1;
        }
        if top < 0 {
            return 0.0;
        }
        let ti = top as usize;
        let hi_word = mag[ti];
        let lz = hi_word.leading_zeros() as i32;

        // Extract top 54 bits into f64 cleanly
        let shift_in_top = 63 - lz; // 0..63
        let val_f64 = if shift_in_top >= 53 || ti == 0 {
            (hi_word as f64) * pow2_f64_sub((ti as i32) * 64 + (self.base_exp as i32))
        } else {
            // Combine hi_word and mag[ti - 1]
            let combined = (hi_word as f64) * pow2_f64_sub(64) + (mag[ti - 1] as f64);
            combined * pow2_f64_sub(((ti as i32) - 1) * 64 + (self.base_exp as i32))
        };
        if neg {
            -val_f64
        } else {
            val_f64
        }
    }

    #[inline(always)]
    fn add_u128_at(&mut self, start: usize, lo: u64, hi: u64) {
        if start >= 7 {
            self.meta |= VRC_META_SATURATED;
            return;
        }
        let (s0, c0) = self.words[start].overflowing_add(lo);
        self.words[start] = s0;
        let mut carry = u64::from(c0);
        if start + 1 < 7 {
            let (s1, c1) = self.words[start + 1].overflowing_add(hi);
            let (s2, c2) = s1.overflowing_add(carry);
            self.words[start + 1] = s2;
            carry = u64::from(c1) + u64::from(c2);
            let mut idx = start + 2;
            while carry != 0 && idx < 7 {
                let (sn, cn) = self.words[idx].overflowing_add(carry);
                self.words[idx] = sn;
                carry = u64::from(cn);
                idx += 1;
            }
        }
    }

    #[inline(always)]
    fn sub_u128_at(&mut self, start: usize, lo: u64, hi: u64) {
        if start >= 7 {
            self.meta |= VRC_META_SATURATED;
            return;
        }
        let (d0, b0) = self.words[start].overflowing_sub(lo);
        self.words[start] = d0;
        let mut borrow = u64::from(b0);
        if start + 1 < 7 {
            let (d1, b1) = self.words[start + 1].overflowing_sub(hi);
            let (d2, b2) = d1.overflowing_sub(borrow);
            self.words[start + 1] = d2;
            borrow = u64::from(b1) + u64::from(b2);
            let mut idx = start + 2;
            while borrow != 0 && idx < 7 {
                let (dn, bn) = self.words[idx].overflowing_sub(borrow);
                self.words[idx] = dn;
                borrow = u64::from(bn);
                idx += 1;
            }
        }
    }
}

impl Default for VrcQuire64 {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, size_of};

    #[test]
    fn test_subkernel_64b_cache_line_contracts() {
        assert_eq!(size_of::<VrcBlock64>(), 64);
        assert_eq!(align_of::<VrcBlock64>(), 64);
        assert_eq!(size_of::<VrcQuire64>(), 64);
        assert_eq!(align_of::<VrcQuire64>(), 64);
    }

    #[test]
    fn test_vrc_block64_avx2_parity_and_accuracy() {
        let a = [
            1.0, -2.5, 3.25, 0.5, -0.125, 7.0, 4.5, -6.0, 2.0, 1.5, -3.0, 0.25, 5.5, -1.0,
        ];
        let b = [
            0.5, 1.5, -1.25, 2.5, 3.125, -2.0, 1.5, 4.0, -1.0, 0.5, 2.0, 1.75, -0.5, 3.0,
        ];
        let ba = VrcBlock64::from_f64_slice(&a, 0x01);
        let bb = VrcBlock64::from_f64_slice(&b, 0x01);
        assert_eq!(ba.add_block(&bb), ba.add_block_auto(&bb));
        let got = ba.add_block_auto(&bb).to_f64_array();
        for i in 0..14 {
            let exact = a[i] + b[i];
            assert!(
                (got[i] - exact).abs() < 1e-7,
                "lane {i}: got {} vs {exact}",
                got[i]
            );
        }
    }

    #[test]
    fn test_vrc_quire64_beats_f64_on_catastrophic_cancellation_and_associativity() {
        // 1. (1e20 + 1.0) - 1e20 == 1.0 (IEEE 754 f64 fails completely and returns 0.0!)
        let f64_bad = (1.0e20_f64 + 1.0_f64) - 1.0e20_f64;
        assert_eq!(f64_bad, 0.0, "f64 drops 1.0 at 1e20");

        let mut q = VrcQuire64::new();
        q.accumulate_f64(1.0e20);
        q.accumulate_f64(1.0);
        q.accumulate_f64(-1.0e20);
        assert_eq!(
            q.to_f64(),
            1.0,
            "VrcQuire64 must preserve 1.0 exactly across 1e20"
        );

        // 2. Strict bit-exact associativity across permutations
        let terms = [
            1.0e18_f64, 1.0, 1.0e-12, -1.0e18, 0.5, -0.25, 3.75e-9, -1.0e-12,
        ];
        let mut q_fwd = VrcQuire64::new();
        for &t in &terms {
            q_fwd.accumulate_f64(t);
        }
        let mut q_rev = VrcQuire64::new();
        for &t in terms.iter().rev() {
            q_rev.accumulate_f64(t);
        }
        assert_eq!(
            q_fwd.words, q_rev.words,
            "VrcQuire64 must be bit-exact associative!"
        );
    }

    #[test]
    fn test_vrc_quire64_dot_f32_exact_and_sum_f64_exact() {
        // Empty slices return exact 0.0
        assert_eq!(VrcQuire64::dot_f32_exact(&[], &[]), 0.0);
        assert_eq!(VrcQuire64::sum_f64_exact(&[]), 0.0);

        // Cancellation-proof f32 dot product: (1e10 * 1e10) + 1.0 + (-1e10 * 1e10) == 1.0
        let a = [1.0e10_f32, 1.0, -1.0e10, 0.25];
        let b = [1.0e10_f32, 1.0, 1.0e10, -2.0];
        let dot_fwd = VrcQuire64::dot_f32_exact(&a, &b);
        let a_rev = [0.25_f32, -1.0e10, 1.0, 1.0e10];
        let b_rev = [-2.0_f32, 1.0e10, 1.0, 1.0e10];
        let dot_rev = VrcQuire64::dot_f32_exact(&a_rev, &b_rev);
        assert_eq!(dot_fwd, 0.5);
        assert_eq!(dot_fwd, dot_rev);

        // Cancellation-proof f64 sum oracle (fails in naive f64: returns 0.0)
        let vals = [1.0e20_f64, 1.0, -1.0e20, 0.5, -0.125];
        let vals_rev = [-0.125_f64, 0.5, -1.0e20, 1.0, 1.0e20];
        assert_eq!(VrcQuire64::sum_f64_exact(&vals), 1.375);
        assert_eq!(VrcQuire64::sum_f64_exact(&vals_rev), 1.375);

        // Non-finite input sets sticky saturation flag without corrupting accumulated sum
        let mut q = VrcQuire64::new();
        q.accumulate_f64(2.5);
        q.accumulate_f64(f64::NAN);
        assert_eq!(q.to_f64(), 2.5);
        assert_ne!(q.meta & VRC_META_SATURATED, 0);
    }
}
