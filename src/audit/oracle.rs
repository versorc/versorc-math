//! 256-bit arbitrary-precision reference oracle using pure-Rust `dashu-float`
//! to measure exact ULP and relative errors of `Cl3Rotor`.

use dashu_base::{EstimatedLog2, SquareRoot};
use dashu_float::round::mode::HalfEven;
use dashu_float::FBig;

type F256 = FBig<HalfEven, 2>;

const PREC_BITS: usize = 256;

#[inline]
fn to_f256(v: f64) -> F256 {
    F256::try_from(v)
        .expect("finite f64 must convert to 256-bit FBig")
        .with_precision(PREC_BITS)
        .value()
}

#[inline]
fn to_f64(v: &F256) -> f64 {
    v.to_f64().value()
}

/// Exact ULP distance between two finite `f64` values (returns `u64::MAX` for non-finite inputs).
/// For values near exact zero (`|expected| < 1e-12`), returns `0` if `|actual - expected| <= 1e-14`
/// (since ULP spacing collapses toward subnormals near `0.0`), otherwise returns `u64::MAX`.
#[inline]
pub fn ulp_distance_f64(actual: f64, expected: f64) -> u64 {
    if !actual.is_finite() || !expected.is_finite() {
        return u64::MAX;
    }
    if actual == expected {
        return 0;
    }
    if expected.abs() < 1e-12 {
        return if (actual - expected).abs() <= 1e-14 {
            0
        } else {
            u64::MAX
        };
    }
    #[inline]
    fn ordered_bits(v: f64) -> i64 {
        let b = v.to_bits() as i64;
        if b < 0 {
            i64::MIN.wrapping_sub(b)
        } else {
            b
        }
    }
    ordered_bits(actual).abs_diff(ordered_bits(expected))
}

/// 256-bit reference output for `Cl3Rotor::align_z_to_unit_vec(ux, uy, uz)` and
/// its resulting `to_mopac_p_matrix()`.
pub struct OracleRotorAndP {
    pub s: f64,
    pub b23: f64,
    pub b31: f64,
    pub p: [[f64; 3]; 3],
}

/// Evaluates the exact $\mathrm{Cl}(3,0)$ rotor and rotated MOPAC basis `[e3', e1', e2']`
/// in 256-bit binary floating point, returning the nearest `f64` oracle values.
pub fn oracle_align_z_to_unit_vec(ux_in: f64, uy_in: f64, uz_in: f64) -> OracleRotorAndP {
    let ux = to_f256(ux_in);
    let uy = to_f256(uy_in);
    let uz = to_f256(uz_in);
    let one = to_f256(1.0);
    let two = to_f256(2.0);
    let zero = to_f256(0.0);

    let one_plus_uz = if uz_in >= 0.0 {
        &one + &uz
    } else {
        (&ux * &ux + &uy * &uy) / (&one - &uz)
    };

    // Check antiparallel threshold (1 + uz < 10^-28)
    let is_antiparallel = one_plus_uz == zero || one_plus_uz.log2_bounds().1 < -93.0;
    let (s, b23, b31) = if is_antiparallel {
        (zero.clone(), zero.clone(), one.clone())
    } else {
        let denom = &two * &one_plus_uz;
        let inv_norm = &one / denom.sqrt();
        (&one_plus_uz * &inv_norm, &uy * &inv_norm, -&ux * &inv_norm)
    };

    let x = -&b23;
    let y = -&b31;
    let xx = &x * &x;
    let yy = &y * &y;
    let xy = &x * &y;
    let sx = &s * &x;
    let sy = &s * &y;

    let e1 = [&one - &two * &yy, &two * &xy, -&two * &sy];
    let e2 = [&two * &xy, &one - &two * &xx, &two * &sx];
    let e3 = [&two * &sy, -&two * &sx, &one - &two * (&xx + &yy)];

    OracleRotorAndP {
        s: to_f64(&s),
        b23: to_f64(&b23),
        b31: to_f64(&b31),
        p: [
            [to_f64(&e3[0]), to_f64(&e3[1]), to_f64(&e3[2])],
            [to_f64(&e1[0]), to_f64(&e1[1]), to_f64(&e1[2])],
            [to_f64(&e2[0]), to_f64(&e2[1]), to_f64(&e2[2])],
        ],
    }
}
