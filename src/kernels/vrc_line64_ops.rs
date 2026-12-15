// ============================================================================
// VERSORC-MATH: VrcLine64 EXTENDED OPERATOR CATALOG (NUMPY-STYLE + BIT SHORTCUTS)
// License: Apache-2.0
//
// Provides a comprehensive, core-compatible catalog of algebraic, transcendental,
// elementwise, and reduction operators on `VrcLine64` (8-lane 64-byte L1 SoA):
//   - O(1) SWAR bit shortcuts: neg, abs, sign, copysign, scale_pow2, ldexp_pow2
//   - Arithmetic & division: square, reciprocal, div, sub_arbitrary_scale_slow, fma_slow
//   - Roots & power-of-two transc.: sqrt, rsqrt, log2, ln, exp2, exp
//   - Trigonometry & ML activations: sin_cos, sin, cos, tan, tanh, sigmoid
//   - Order, clamping & selection: cmp_lanes, minimum, maximum, clip, select_where
//   - Reductions (hybrid & exact): reduce_prod, reduce_sum_f64, dot_f64, norm_l2_f64
// ============================================================================

use super::vrc_line64::{
    VrcLine64, Q2_30_HALF, Q2_30_ONE, VRC_META_ANOMALY_MASK, VRC_META_PRECISION_DROP,
    VRC_META_SATURATED, VRC_META_UNIT, VRC_META_ZERO,
};

/// Sticky audit flag bit 5: set on division by zero or invalid domain (e.g. sqrt/log of negative).
pub const VRC_META_DOMAIN_ERR: u8 = 0x20;

const Q30_F64: f64 = 1_073_741_824.0; // 2^30
const LN2_Q30: i64 = 744_261_118; // round(ln(2) * 2^30)
const INV_LN2_Q30: i64 = 1_549_082_005; // round((1 / ln(2)) * 2^30)

/// Exact integer square root of a `u64` (floor(sqrt(n))), pure `core`.
#[inline(always)]
const fn isqrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let shift = (63 - n.leading_zeros()) / 2;
    let mut x = 1u64 << (shift + 1);
    loop {
        let next = (x + n / x) >> 1;
        if next >= x {
            return x;
        }
        x = next;
    }
}

/// Signed Q2.30 multiply with round-to-nearest (`(a * b) / 2^30`).
#[inline(always)]
const fn mul_q30_i64(a: i64, b: i64) -> i64 {
    let prod = (a as i128) * (b as i128);
    if prod >= 0 {
        ((prod + (Q2_30_HALF as i128)) >> 30) as i64
    } else {
        -(((-prod) + (Q2_30_HALF as i128)) >> 30) as i64
    }
}

/// Normalizes a non-zero unsigned integer `mag` (scaled by `2^exp_base`) into `(scale_i16, q30, saturated)`.
#[inline(always)]
fn normalize_u64_to_q30(mag: u64, exp_base: i32) -> (i16, u32, bool) {
    let lz = mag.leading_zeros();
    let msb_pos = 63 - lz as i32;
    let shift = msb_pos - 30;
    let (q30, final_scale) = if shift > 0 {
        let round = 1u64 << (shift - 1);
        let shifted = (mag + round) >> shift;
        if shifted >= (1u64 << 31) {
            ((shifted >> 1) as u32, exp_base + shift + 1)
        } else {
            (shifted as u32, exp_base + shift)
        }
    } else if shift < 0 {
        ((mag << (-shift)) as u32, exp_base + shift)
    } else {
        (mag as u32, exp_base)
    };
    let sat = final_scale > (i16::MAX as i32) || final_scale < (i16::MIN as i32);
    (
        final_scale.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
        q30,
        sat,
    )
}

/// Evaluates `ln(m)` in Q2.30 for `m in [1.0, 2.0)` represented as `u32 in [2^30, 2^31)`.
///
/// Uses `t = (m - 1) / (m + 1) in [0, 1/3)` and `ln(m) = 2 * (t + t^3/3 + t^5/5 + t^7/7 + t^9/9 + t^11/11)`.
#[inline]
fn ln_mantissa_q30(m_q30: u32) -> i64 {
    let num = ((m_q30 as u64 - Q2_30_ONE as u64) << 30) as u128;
    let den = (m_q30 as u64 + Q2_30_ONE as u64) as u128;
    let t = ((num + (den >> 1)) / den) as i64; // t in [0, 1/3) in Q2.30
    let t2 = mul_q30_i64(t, t);

    // Horner on odd powers: t * (1 + t^2 * (1/3 + t^2 * (1/5 + t^2 * (1/7 + t^2 * (1/9 + t^2/11)))))
    const C11: i64 = 97_612_893; // round(2^30 / 11)
    const C9: i64 = 119_304_647; // round(2^30 / 9)
    const C7: i64 = 153_391_689; // round(2^30 / 7)
    const C5: i64 = 214_748_365; // round(2^30 / 5)
    const C3: i64 = 357_913_941; // round(2^30 / 3)
    const C1: i64 = Q2_30_ONE as i64;

    let mut acc = C11;
    acc = C9 + mul_q30_i64(t2, acc);
    acc = C7 + mul_q30_i64(t2, acc);
    acc = C5 + mul_q30_i64(t2, acc);
    acc = C3 + mul_q30_i64(t2, acc);
    acc = C1 + mul_q30_i64(t2, acc);
    mul_q30_i64(t, acc) << 1
}

/// Evaluates `exp(x)` in Q2.30 for `x in [0, ln(2)]` using degree-10 Horner Taylor polynomial.
/// Result lies in `[2^30, 2^31]` (i.e. `[1.0, 2.0]`).
#[inline]
fn exp_frac_q30(x_q30: i64) -> u32 {
    // 2^30 / k! for k = 1..10
    const INV_FACT: [i64; 10] = [
        1_073_741_824, // 1/1!
        536_870_912,   // 1/2!
        178_956_971,   // 1/3!
        44_739_243,    // 1/4!
        8_947_849,     // 1/5!
        1_491_308,     // 1/6!
        213_044,       // 1/7!
        26_631,        // 1/8!
        2_959,         // 1/9!
        296,           // 1/10!
    ];
    let mut acc = INV_FACT[9];
    let mut k = 8isize;
    while k >= 0 {
        acc = INV_FACT[k as usize] + mul_q30_i64(x_q30, acc);
        k -= 1;
    }
    let res = (Q2_30_ONE as i64) + mul_q30_i64(x_q30, acc);
    res.max(Q2_30_ONE as i64) as u32
}

/// Evaluates `(sin(x), cos(x))` in Q2.30 for reduced angle `x in [-pi/4, pi/4]`.
#[inline]
fn sin_cos_reduced_q30(x: i64) -> (i64, i64) {
    let x2 = mul_q30_i64(x, x);
    // sin(x) = x * (1 - x^2/3! + x^4/5! - x^6/7! + x^8/9! - x^10/11!)
    const S11: i64 = -27;
    const S9: i64 = 2_959;
    const S7: i64 = -213_044;
    const S5: i64 = 8_947_849;
    const S3: i64 = -178_956_971;
    const ONE: i64 = Q2_30_ONE as i64;

    let mut s = S11;
    s = S9 + mul_q30_i64(x2, s);
    s = S7 + mul_q30_i64(x2, s);
    s = S5 + mul_q30_i64(x2, s);
    s = S3 + mul_q30_i64(x2, s);
    s = ONE + mul_q30_i64(x2, s);
    let sin_v = mul_q30_i64(x, s);

    // cos(x) = 1 - x^2/2! + x^4/4! - x^6/6! + x^8/8! - x^10/10!
    const C10: i64 = -296;
    const C8: i64 = 26_631;
    const C6: i64 = -1_491_308;
    const C4: i64 = 44_739_243;
    const C2: i64 = -536_870_912;

    let mut c = C10;
    c = C8 + mul_q30_i64(x2, c);
    c = C6 + mul_q30_i64(x2, c);
    c = C4 + mul_q30_i64(x2, c);
    c = C2 + mul_q30_i64(x2, c);
    let cos_v = ONE + mul_q30_i64(x2, c);

    (sin_v, cos_v)
}

impl VrcLine64 {
    // ========================================================================
    // 1. O(1) SWAR BIT SHORTCUTS (ZERO MULTIPLICATIONS, ZERO FPU)
    // ========================================================================

    /// Negates all 8 lanes in 1 `u64` XOR instruction (`-x`, preserves zero lanes).
    #[inline(always)]
    pub const fn neg(&self) -> Self {
        let bu = u64::from_ne_bytes(self.blades);
        let mu = u64::from_ne_bytes(self.meta);
        // Flip sign bit only where ZERO flag (bit 0) is not set
        let nonzero_sign_mask = ((mu ^ 0x0101_0101_0101_0101) & 0x0101_0101_0101_0101) << 7;
        Self {
            scales: self.scales,
            blades: (bu ^ nonzero_sign_mask).to_ne_bytes(),
            payload: self.payload,
            meta: self.meta,
        }
    }

    /// Absolute value of all 8 lanes in 1 `u64` AND instruction (`|x|`).
    #[inline(always)]
    pub const fn abs(&self) -> Self {
        let bu = u64::from_ne_bytes(self.blades);
        Self {
            scales: self.scales,
            blades: (bu & 0x7F7F_7F7F_7F7F_7F7F).to_ne_bytes(),
            payload: self.payload,
            meta: self.meta,
        }
    }

    /// Copies the sign bit of `sign_src` onto `self` across all 8 lanes in 2 `u64` ops.
    #[inline(always)]
    pub const fn copysign(&self, sign_src: &Self) -> Self {
        let mag_b = u64::from_ne_bytes(self.blades) & 0x7F7F_7F7F_7F7F_7F7F;
        let sgn_b = u64::from_ne_bytes(sign_src.blades) & 0x8080_8080_8080_8080;
        Self {
            scales: self.scales,
            blades: (mag_b | sgn_b).to_ne_bytes(),
            payload: self.payload,
            meta: self.meta,
        }
    }

    /// NumPy `sign(x)`: returns `-1.0`, `0.0`, or `+1.0` per lane preserving basis masks.
    #[inline]
    pub fn sign(&self) -> Self {
        let mut out = Self::zero();
        for i in 0..8 {
            let sticky = self.meta[i] & VRC_META_ANOMALY_MASK;
            if (self.meta[i] & VRC_META_ZERO) != 0 || self.payload[i] == 0 {
                out.blades[i] = self.blades[i] & 0x0F;
                out.meta[i] = VRC_META_ZERO | sticky;
            } else {
                out.scales[i] = 0;
                out.blades[i] = self.blades[i];
                out.payload[i] = Q2_30_ONE;
                out.meta[i] = VRC_META_UNIT | sticky;
            }
        }
        out
    }

    /// Exact power-of-two scaling `x * 2^shift` across all 8 lanes (1 saturating add on `scales`).
    #[inline(always)]
    pub fn scale_pow2(&self, shift: i16) -> Self {
        self.ldexp_pow2([shift; 8])
    }

    /// Per-lane exact power-of-two scaling `x_i * 2^(k_i)` (like `np.ldexp`) with sticky saturation.
    #[inline(always)]
    pub fn ldexp_pow2(&self, shifts: [i16; 8]) -> Self {
        let mut scales = self.scales;
        let mut meta = self.meta;
        for i in 0..8 {
            if (meta[i] & VRC_META_ZERO) != 0 || self.payload[i] == 0 {
                continue;
            }
            let sum = (scales[i] as i32) + (shifts[i] as i32);
            let sat = sum > (i16::MAX as i32) || sum < (i16::MIN as i32);
            scales[i] = scales[i].saturating_add(shifts[i]);
            if sat {
                meta[i] |= VRC_META_SATURATED;
            }
        }
        Self {
            scales,
            blades: self.blades,
            payload: self.payload,
            meta,
        }
    }

    // ========================================================================
    // 2. ARITHMETIC, RECIPROCAL, DIVISION & FMA
    // ========================================================================

    /// Elementwise square `x * x` (normalized Q2.30, preserves Clifford basis square sign).
    #[inline(always)]
    pub fn square(&self) -> Self {
        self.geo_mul_normalized(self)
    }

    /// Elementwise subtraction `self - rhs` using arbitrary-scale alignment (`*_slow` boundary).
    #[inline]
    pub fn sub_arbitrary_scale_slow(&self, rhs: &Self) -> Self {
        self.add_arbitrary_scale_slow(&rhs.neg())
    }

    /// Fused multiply-add `self * b + c` (normalized product + arbitrary-scale sum).
    #[inline]
    pub fn fma_slow(&self, b: &Self, c: &Self) -> Self {
        self.geo_mul_normalized(b).add_arbitrary_scale_slow(c)
    }

    /// Elementwise reciprocal `1 / x` in pure integer Q2.30 arithmetic (~30-bit accuracy).
    ///
    /// Sets `VRC_META_ZERO | VRC_META_DOMAIN_ERR` on division-by-zero lanes.
    #[inline]
    pub fn reciprocal(&self) -> Self {
        let rev_blades = Self::blade_reverse_swar(self.blades);
        let mut out = Self::zero();
        for i in 0..8 {
            let sticky = self.meta[i] & (VRC_META_ANOMALY_MASK | VRC_META_DOMAIN_ERR);
            if (self.meta[i] & VRC_META_ZERO) != 0 || self.payload[i] == 0 {
                out.blades[i] = self.blades[i] & 0x0F;
                out.meta[i] = VRC_META_ZERO | VRC_META_DOMAIN_ERR | sticky;
                continue;
            }
            let m = self.payload[i] as u64; // m in [2^30, 2^31)
                                            // Compute round(2^60 / m) in (2^29, 2^30]
            let inv_raw = ((1u64 << 60) + (m >> 1)) / m;
            let (sc, q30, sat) = normalize_u64_to_q30(inv_raw, -(self.scales[i] as i32));
            out.scales[i] = sc;
            // In Euclidean Cl(n, 0), B^-1 = B~ / ||B||^2 (flips sign on 2-blades and 3-blades).
            out.blades[i] = rev_blades[i];
            out.payload[i] = q30;
            out.meta[i] = sticky
                | if sc == 0 && q30 == Q2_30_ONE {
                    VRC_META_UNIT
                } else {
                    0
                }
                | if sat { VRC_META_SATURATED } else { 0 };
        }
        out
    }

    /// Elementwise division `self / rhs = self * rhs^{-1}` in pure integer Q2.30 (exact 64-bit quotient).
    #[inline]
    pub fn div(&self, rhs: &Self) -> Self {
        let rhs_inv_blades = Self::blade_reverse_swar(rhs.blades);
        let blades = Self::blade_mul_euclid_swar(self.blades, rhs_inv_blades);
        let mut out = Self::zero();
        out.blades = blades;

        for i in 0..8 {
            let sticky =
                (self.meta[i] | rhs.meta[i]) & (VRC_META_ANOMALY_MASK | VRC_META_DOMAIN_ERR);
            let zb = (rhs.meta[i] & VRC_META_ZERO) != 0 || rhs.payload[i] == 0;
            if zb {
                out.meta[i] = VRC_META_ZERO | VRC_META_DOMAIN_ERR | sticky;
                continue;
            }
            let za = (self.meta[i] & VRC_META_ZERO) != 0 || self.payload[i] == 0;
            if za {
                out.meta[i] = VRC_META_ZERO | sticky;
                continue;
            }

            let num = (self.payload[i] as u64) << 30;
            let den = rhs.payload[i] as u64;
            let quot = (num + (den >> 1)) / den; // in (2^29, 2^31)
            let exp_diff = (self.scales[i] as i32) - (rhs.scales[i] as i32);
            let (sc, q30, sat) = normalize_u64_to_q30(quot, exp_diff);
            out.scales[i] = sc;
            out.payload[i] = q30;
            out.meta[i] = sticky
                | if sc == 0 && q30 == Q2_30_ONE {
                    VRC_META_UNIT
                } else {
                    0
                }
                | if sat { VRC_META_SATURATED } else { 0 };
        }
        out
    }

    // ========================================================================
    // 3. ROOTS, LOGARITHMS & EXPONENTIALS (EXPLOITING `scales: [i16; 8]`)
    // ========================================================================

    /// Elementwise square root `sqrt(x)` in pure integer arithmetic (zero FPU).
    ///
    /// Exploits `scales`: halves the exponent in 1 shift and computes exact `isqrt_u64`.
    /// Negative lanes set `VRC_META_ZERO | VRC_META_DOMAIN_ERR`.
    #[inline]
    pub fn sqrt(&self) -> Self {
        let mut out = Self::zero();
        for i in 0..8 {
            let sticky = self.meta[i] & (VRC_META_ANOMALY_MASK | VRC_META_DOMAIN_ERR);
            let basis = self.blades[i] & 0x0F;
            if (self.meta[i] & VRC_META_ZERO) != 0 || self.payload[i] == 0 {
                out.blades[i] = basis;
                out.meta[i] = VRC_META_ZERO | sticky;
                continue;
            }
            if (self.blades[i] & 0x80) != 0 {
                out.blades[i] = basis;
                out.meta[i] = VRC_META_ZERO | VRC_META_DOMAIN_ERR | sticky;
                continue;
            }

            let sc = self.scales[i] as i32;
            let odd = (sc & 1) != 0;
            let out_sc = if odd { (sc - 1) >> 1 } else { sc >> 1 };
            // Scale mantissa by 2^30 (even) or 2^31 (odd) so sqrt(radicand) is in [2^30, 2^31)
            let radicand = (self.payload[i] as u64) << (if odd { 31 } else { 30 });
            let r = isqrt_u64(radicand);
            // Round to nearest integer root
            let rem = radicand - r * r;
            let q30 = (r + u64::from(rem > r)) as u32;
            let (final_sc, final_q30, sat) = normalize_u64_to_q30(q30 as u64, out_sc);
            out.scales[i] = final_sc;
            out.blades[i] = basis;
            out.payload[i] = final_q30;
            out.meta[i] = sticky
                | if final_sc == 0 && final_q30 == Q2_30_ONE {
                    VRC_META_UNIT
                } else {
                    0
                }
                | if sat { VRC_META_SATURATED } else { 0 };
        }
        out
    }

    /// Elementwise reciprocal square root `1 / sqrt(x)` in pure integer arithmetic.
    #[inline]
    pub fn rsqrt(&self) -> Self {
        self.sqrt().reciprocal()
    }

    /// Elementwise base-2 logarithm `log2(x)` exploiting `scales: [i16; 8]` directly.
    ///
    /// Computes `scale + log2(mantissa)` where `scale` is read in O(1) — works even for
    /// extreme exponents like `2^20000` where `f64::log2` overflows to `inf`.
    #[inline]
    pub fn log2(&self) -> Self {
        let mut out = Self::zero();
        for i in 0..8 {
            let sticky = self.meta[i] & (VRC_META_ANOMALY_MASK | VRC_META_DOMAIN_ERR);
            let basis = self.blades[i] & 0x0F;
            if (self.meta[i] & VRC_META_ZERO) != 0
                || self.payload[i] == 0
                || (self.blades[i] & 0x80) != 0
            {
                out.blades[i] = basis;
                out.meta[i] = VRC_META_ZERO | VRC_META_DOMAIN_ERR | sticky;
                continue;
            }
            let ln_m = ln_mantissa_q30(self.payload[i]);
            let log2_m = mul_q30_i64(ln_m, INV_LN2_Q30); // in [0, 2^30)
            let total_q30 = ((self.scales[i] as i64) << 30) + log2_m;
            if total_q30 == 0 {
                out.blades[i] = basis;
                out.meta[i] = VRC_META_ZERO | sticky;
            } else {
                let sign_bit = if total_q30 < 0 { 0x80 } else { 0x00 };
                let (sc, q30, sat) = normalize_u64_to_q30(total_q30.unsigned_abs(), 0);
                out.scales[i] = sc;
                out.blades[i] = basis | sign_bit;
                out.payload[i] = q30;
                out.meta[i] = sticky | if sat { VRC_META_SATURATED } else { 0 };
            }
        }
        out
    }

    /// Elementwise natural logarithm `ln(x)` exploiting `scales: [i16; 8]`.
    #[inline]
    pub fn ln(&self) -> Self {
        let mut out = Self::zero();
        for i in 0..8 {
            let sticky = self.meta[i] & (VRC_META_ANOMALY_MASK | VRC_META_DOMAIN_ERR);
            let basis = self.blades[i] & 0x0F;
            if (self.meta[i] & VRC_META_ZERO) != 0
                || self.payload[i] == 0
                || (self.blades[i] & 0x80) != 0
            {
                out.blades[i] = basis;
                out.meta[i] = VRC_META_ZERO | VRC_META_DOMAIN_ERR | sticky;
                continue;
            }
            let ln_m = ln_mantissa_q30(self.payload[i]);
            let total_q30 = (self.scales[i] as i64) * LN2_Q30 + ln_m;
            if total_q30 == 0 {
                out.blades[i] = basis;
                out.meta[i] = VRC_META_ZERO | sticky;
            } else {
                let sign_bit = if total_q30 < 0 { 0x80 } else { 0x00 };
                let (sc, q30, sat) = normalize_u64_to_q30(total_q30.unsigned_abs(), 0);
                out.scales[i] = sc;
                out.blades[i] = basis | sign_bit;
                out.payload[i] = q30;
                out.meta[i] = sticky | if sat { VRC_META_SATURATED } else { 0 };
            }
        }
        out
    }

    /// Elementwise base-2 exponential `2^x` exploiting `scales: [i16; 8]` for the integer part.
    ///
    /// Computes `2^(floor(x)) * exp(frac(x) * ln(2))`, supporting outputs up to `2^32767`.
    #[inline]
    pub fn exp2(&self) -> Self {
        let mut out = Self::zero();
        for i in 0..8 {
            let sticky = self.meta[i] & (VRC_META_ANOMALY_MASK | VRC_META_DOMAIN_ERR);
            let basis = self.blades[i] & 0x0F;
            if (self.meta[i] & VRC_META_ZERO) != 0 || self.payload[i] == 0 {
                out.scales[i] = 0;
                out.blades[i] = basis;
                out.payload[i] = Q2_30_ONE;
                out.meta[i] = VRC_META_UNIT | sticky;
                continue;
            }

            let neg = (self.blades[i] & 0x80) != 0;
            let sc = self.scales[i] as i32;
            // Clamp huge exponents directly to i16 saturation
            if sc >= 16 {
                out.blades[i] = basis;
                if neg {
                    out.meta[i] = VRC_META_ZERO | VRC_META_SATURATED | sticky;
                } else {
                    out.scales[i] = i16::MAX;
                    out.payload[i] = (1u32 << 31) - 1;
                    out.meta[i] = VRC_META_SATURATED | sticky;
                }
                continue;
            }

            // Convert lane to signed Q34.30 fixed-point
            let raw_q30: i64 = if sc >= 0 {
                ((self.payload[i] as u64) << sc) as i64
            } else if sc > -31 {
                ((self.payload[i] as u64) >> (-sc)) as i64
            } else {
                0
            };
            let x_q30 = if neg { -raw_q30 } else { raw_q30 };

            let k_int = (x_q30 >> 30) as i32; // floor(x)
            let frac_q30 = x_q30 - ((k_int as i64) << 30); // in [0, 2^30)
            let frac_ln2 = mul_q30_i64(frac_q30, LN2_Q30);
            let mant = exp_frac_q30(frac_ln2);
            let (final_sc, final_q30, sat) = normalize_u64_to_q30(mant as u64, k_int);
            out.scales[i] = final_sc;
            out.blades[i] = basis;
            out.payload[i] = final_q30;
            out.meta[i] = sticky
                | if final_sc == 0 && final_q30 == Q2_30_ONE {
                    VRC_META_UNIT
                } else {
                    0
                }
                | if sat { VRC_META_SATURATED } else { 0 };
        }
        out
    }

    /// Elementwise natural exponential `exp(x) = 2^(x / ln(2))`.
    #[inline]
    pub fn exp(&self) -> Self {
        let inv_ln2 = Self::from_f64_slice(&[core::f64::consts::LOG2_E; 8], &[0; 8]);
        self.geo_mul_normalized(&inv_ln2).exp2()
    }

    // ========================================================================
    // 4. TRIGONOMETRY & ML ACTIVATIONS (sin_cos, sin, cos, tan, tanh, sigmoid)
    // ========================================================================

    /// Simultaneous `(sin(x), cos(x))` across all 8 lanes (`f64` quadrant range reduction + Q2.30 minimax core).
    /// Sets `VRC_META_PRECISION_DROP` if `scales[i] > 50` (angle too large for accurate `f64` range reduction).
    #[inline]
    pub fn sin_cos(&self) -> (Self, Self) {
        let mut out_s = Self::zero();
        let mut out_c = Self::zero();

        for i in 0..8 {
            let sticky = self.meta[i] & (VRC_META_ANOMALY_MASK | VRC_META_DOMAIN_ERR);
            let basis = self.blades[i] & 0x0F;
            if (self.meta[i] & VRC_META_ZERO) != 0 || self.payload[i] == 0 {
                out_s.blades[i] = basis;
                out_s.meta[i] = VRC_META_ZERO | sticky;
                out_c.scales[i] = 0;
                out_c.blades[i] = basis;
                out_c.payload[i] = Q2_30_ONE;
                out_c.meta[i] = VRC_META_UNIT | sticky;
                continue;
            }
            if self.scales[i] > 50 {
                out_s.blades[i] = basis;
                out_s.meta[i] = VRC_META_ZERO | VRC_META_PRECISION_DROP | sticky;
                out_c.scales[i] = 0;
                out_c.blades[i] = basis;
                out_c.payload[i] = Q2_30_ONE;
                out_c.meta[i] = VRC_META_UNIT | VRC_META_PRECISION_DROP | sticky;
                continue;
            }

            let (x_f64, _) = self.decode_lane_f64(i);
            // Range reduction to [-pi/4, pi/4] using quadrant index q = round(x * 2/pi)
            let q_f = x_f64 * core::f64::consts::FRAC_2_PI;
            let q = if q_f >= 0.0 {
                (q_f + 0.5) as i64
            } else {
                (q_f - 0.5) as i64
            };
            let r_f64 = x_f64 - (q as f64) * core::f64::consts::FRAC_PI_2;
            let r_q30 = if r_f64 >= 0.0 {
                (r_f64 * Q30_F64 + 0.5) as i64
            } else {
                -(((-r_f64) * Q30_F64 + 0.5) as i64)
            };

            let (sr, cr) = sin_cos_reduced_q30(r_q30);
            let (sv, cv) = match q.rem_euclid(4) {
                0 => (sr, cr),
                1 => (cr, -sr),
                2 => (-sr, -cr),
                _ => (-cr, sr),
            };

            if sv == 0 {
                out_s.blades[i] = basis;
                out_s.meta[i] = VRC_META_ZERO | sticky;
            } else {
                let sgn = if sv < 0 { 0x80 } else { 0x00 };
                let (sc, q30, _) = normalize_u64_to_q30(sv.unsigned_abs(), 0);
                out_s.scales[i] = sc;
                out_s.blades[i] = basis | sgn;
                out_s.payload[i] = q30;
                out_s.meta[i] = sticky;
            }

            if cv == 0 {
                out_c.blades[i] = basis;
                out_c.meta[i] = VRC_META_ZERO | sticky;
            } else {
                let sgn = if cv < 0 { 0x80 } else { 0x00 };
                let (sc, q30, _) = normalize_u64_to_q30(cv.unsigned_abs(), 0);
                out_c.scales[i] = sc;
                out_c.blades[i] = basis | sgn;
                out_c.payload[i] = q30;
                out_c.meta[i] = sticky;
            }
        }

        (out_s, out_c)
    }

    /// Elementwise `sin(x)` across all 8 lanes.
    #[inline]
    pub fn sin(&self) -> Self {
        self.sin_cos().0
    }

    /// Elementwise `cos(x)` across all 8 lanes.
    #[inline]
    pub fn cos(&self) -> Self {
        self.sin_cos().1
    }

    /// Elementwise `tan(x) = sin(x) / cos(x)` across all 8 lanes.
    #[inline]
    pub fn tan(&self) -> Self {
        let (s, c) = self.sin_cos();
        s.div(&c)
    }

    /// Elementwise logistic sigmoid `1 / (1 + exp(-x))` (ML activation).
    #[inline]
    pub fn sigmoid(&self) -> Self {
        let one = Self::identity();
        let neg_x = self.neg();
        let denom = one.add_arbitrary_scale_slow(&neg_x.exp());
        one.div(&denom)
    }

    /// Elementwise hyperbolic tangent `tanh(x) = 2 * sigmoid(2x) - 1` (clamped safely for `|x| > 20`).
    #[inline]
    pub fn tanh(&self) -> Self {
        let mut masks = [0u8; 8];
        for i in 0..8 {
            masks[i] = self.blades[i] & 0x0F;
        }
        let lo = Self::from_f64_slice(&[-20.0; 8], &masks);
        let hi = Self::from_f64_slice(&[20.0; 8], &masks);
        let clamped = self.clip(&lo, &hi);
        let two_x = clamped.scale_pow2(1);
        let sig2 = two_x.sigmoid();
        let two_sig2 = sig2.scale_pow2(1);
        two_sig2.sub_arbitrary_scale_slow(&Self::identity())
    }

    // ========================================================================
    // 5. ORDER, CLAMPING, SELECTION & REDUCTIONS
    // ========================================================================

    /// O(1) total ordering comparison between lane `i` of `self` and lane `i` of `rhs`
    /// using `(sign, scale, payload)` directly — zero float conversion.
    #[inline(always)]
    pub fn cmp_lane(&self, rhs: &Self, i: usize) -> core::cmp::Ordering {
        let za = (self.meta[i] & VRC_META_ZERO) != 0 || self.payload[i] == 0;
        let zb = (rhs.meta[i] & VRC_META_ZERO) != 0 || rhs.payload[i] == 0;
        if za && zb {
            return core::cmp::Ordering::Equal;
        }
        let na = !za && (self.blades[i] & 0x80) != 0;
        let nb = !zb && (rhs.blades[i] & 0x80) != 0;
        if za {
            return if nb {
                core::cmp::Ordering::Greater
            } else {
                core::cmp::Ordering::Less
            };
        }
        if zb {
            return if na {
                core::cmp::Ordering::Less
            } else {
                core::cmp::Ordering::Greater
            };
        }
        match (na, nb) {
            (true, false) => core::cmp::Ordering::Less,
            (false, true) => core::cmp::Ordering::Greater,
            (false, false) => self.scales[i]
                .cmp(&rhs.scales[i])
                .then_with(|| self.payload[i].cmp(&rhs.payload[i])),
            (true, true) => rhs.scales[i]
                .cmp(&self.scales[i])
                .then_with(|| rhs.payload[i].cmp(&self.payload[i])),
        }
    }

    /// Elementwise minimum (`np.minimum`) via O(1) integer scale+payload comparison.
    #[inline]
    pub fn minimum(&self, rhs: &Self) -> Self {
        let mut out = Self::zero();
        for i in 0..8 {
            let pick_a = self.cmp_lane(rhs, i) != core::cmp::Ordering::Greater;
            let src = if pick_a { self } else { rhs };
            out.scales[i] = src.scales[i];
            out.blades[i] = src.blades[i];
            out.payload[i] = src.payload[i];
            out.meta[i] = src.meta[i]
                | ((self.meta[i] | rhs.meta[i]) & (VRC_META_ANOMALY_MASK | VRC_META_DOMAIN_ERR));
        }
        out
    }

    /// Elementwise maximum (`np.maximum`) via O(1) integer scale+payload comparison.
    #[inline]
    pub fn maximum(&self, rhs: &Self) -> Self {
        let mut out = Self::zero();
        for i in 0..8 {
            let pick_a = self.cmp_lane(rhs, i) != core::cmp::Ordering::Less;
            let src = if pick_a { self } else { rhs };
            out.scales[i] = src.scales[i];
            out.blades[i] = src.blades[i];
            out.payload[i] = src.payload[i];
            out.meta[i] = src.meta[i]
                | ((self.meta[i] | rhs.meta[i]) & (VRC_META_ANOMALY_MASK | VRC_META_DOMAIN_ERR));
        }
        out
    }

    /// Elementwise clamping (`np.clip(x, lo, hi)`).
    #[inline]
    pub fn clip(&self, lo: &Self, hi: &Self) -> Self {
        self.maximum(lo).minimum(hi)
    }

    /// Elementwise conditional selection (`np.where(mask, a, b)`).
    #[inline]
    pub fn select_where(mask: [bool; 8], a: &Self, b: &Self) -> Self {
        let mut out = Self::zero();
        for i in 0..8 {
            let src = if mask[i] { a } else { b };
            out.scales[i] = src.scales[i];
            out.blades[i] = src.blades[i];
            out.payload[i] = src.payload[i];
            out.meta[i] = src.meta[i];
        }
        out
    }

    /// Horizontal product of all 8 lanes (`np.prod`) returning `(scale, blade, payload, meta)`.
    ///
    /// Immune to intermediate overflow/underflow up to `2^+-32767`.
    #[inline]
    pub fn reduce_prod(&self) -> (i16, u8, u32, u8) {
        let mut acc_scale: i32 = 0;
        let mut acc_blade: u8 = 0;
        let mut acc_pay: u32 = Q2_30_ONE;
        let mut acc_meta: u8 = 0;

        for i in 0..8 {
            acc_meta |= self.meta[i] & (VRC_META_ANOMALY_MASK | VRC_META_DOMAIN_ERR);
            if (self.meta[i] & VRC_META_ZERO) != 0 || self.payload[i] == 0 {
                return (0, 0, 0, VRC_META_ZERO | acc_meta);
            }
            acc_blade = Self::blade_mul_euclid(acc_blade, self.blades[i]);
            let prod = (acc_pay as u64) * (self.payload[i] as u64);
            let ov = (prod >> 61) as u32;
            let shift = 30 + ov;
            let round = 1u64 << (shift - 1);
            let mut q = ((prod + round) >> shift) as u32;
            acc_scale += (self.scales[i] as i32) + (ov as i32);
            if q >= (1u32 << 31) {
                q >>= 1;
                acc_scale += 1;
            }
            acc_pay = q;
        }
        let sat = acc_scale > (i16::MAX as i32) || acc_scale < (i16::MIN as i32);
        if sat {
            acc_meta |= VRC_META_SATURATED;
        }
        (
            acc_scale.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
            acc_blade,
            acc_pay,
            acc_meta,
        )
    }

    /// Hybrid-policy horizontal sum across all 8 lanes in `f64` (`np.sum`).
    #[inline]
    pub fn reduce_sum_f64(&self) -> f64 {
        let mut s = 0.0_f64;
        for i in 0..8 {
            s += self.decode_lane_f64(i).0;
        }
        s
    }

    /// Hybrid-policy 8-lane inner product (`np.dot`) in `VrcLine64` + `f64` reduction.
    #[inline]
    pub fn dot_f64(&self, rhs: &Self) -> f64 {
        self.geo_mul_normalized(rhs).reduce_sum_f64()
    }

    /// Hybrid-policy Euclidean L2 norm (`np.linalg.norm`) across all 8 lanes in `f64`.
    #[inline]
    pub fn norm_l2_f64(&self) -> f64 {
        let mut s = 0.0_f64;
        for i in 0..8 {
            let v = self.decode_lane_f64(i).0;
            s += v * v;
        }
        s.sqrt()
    }
}
