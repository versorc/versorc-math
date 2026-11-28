// ============================================================================
// VERSORC-MATH: VrcLine64 EMPIRICAL FALSIFICATION & BENCHMARK SUITE vs IEEE 754
// License: Apache-2.0
//
// Evaluates three falsification metrics against IEEE 754 (f32 / f64):
//   1. Memory & Layout Cost (64-byte L1 cache-line contract, zero padding)
//   2. Precision & Norm/Scale Stability (unit blades, arbitrary rotors, extreme exponents)
//   3. Throughput (ns per 8-lane geometric product block in release mode)
// ============================================================================

use std::hint::black_box;
use std::mem::{align_of, offset_of, size_of};
use std::time::Instant;
use versorc_math::{Cl3, VrcLine64, VrcRotor2DBatch8, Q2_30_ONE, VRC_META_ZERO};

/// Reference IEEE 754 f32 blade block (AoS-like pair of 8 blades + 8 f32 magnitudes).
#[derive(Copy, Clone)]
struct Float32BladeBlock8 {
    blades: [u8; 8],
    values: [f32; 8],
}

impl Float32BladeBlock8 {
    #[inline(always)]
    fn geo_mul(&self, rhs: &Self) -> Self {
        let blades = VrcLine64::blade_mul_euclid_swar(self.blades, rhs.blades);
        let mut values = [0.0f32; 8];
        for i in 0..8 {
            values[i] = self.values[i] * rhs.values[i];
        }
        Self { blades, values }
    }
}

/// Reference IEEE 754 f64 blade block (8 blades + 8 f64 magnitudes).
#[derive(Copy, Clone)]
struct Float64BladeBlock8 {
    blades: [u8; 8],
    values: [f64; 8],
}

impl Float64BladeBlock8 {
    #[inline(always)]
    fn geo_mul(&self, rhs: &Self) -> Self {
        let blades = VrcLine64::blade_mul_euclid_swar(self.blades, rhs.blades);
        let mut values = [0.0f64; 8];
        for i in 0..8 {
            values[i] = self.values[i] * rhs.values[i];
        }
        Self { blades, values }
    }
}

#[test]
fn test_metric1_memory_and_layout_contract() {
    assert_eq!(size_of::<VrcLine64>(), 64);
    assert_eq!(align_of::<VrcLine64>(), 64);
    assert_eq!(offset_of!(VrcLine64, scales), 0);
    assert_eq!(offset_of!(VrcLine64, blades), 16);
    assert_eq!(offset_of!(VrcLine64, payload), 24);
    assert_eq!(offset_of!(VrcLine64, meta), 56);

    println!("\n=== METRIC 1: MEMORY & LAYOUT COST ===");
    println!(
        "VrcLine64          : {:3} B total ({:.1} B/elem), align = {:2} B, padding = 0 B",
        size_of::<VrcLine64>(),
        size_of::<VrcLine64>() as f64 / 8.0,
        align_of::<VrcLine64>()
    );
    println!(
        "Float32BladeBlock8 : {:3} B total ({:.1} B/elem), align = {:2} B (4B value + 1B blade + padding)",
        size_of::<Float32BladeBlock8>(),
        size_of::<Float32BladeBlock8>() as f64 / 8.0,
        align_of::<Float32BladeBlock8>()
    );
    println!(
        "Float64BladeBlock8 : {:3} B total ({:.1} B/elem), align = {:2} B (8B value + 1B blade + padding)",
        size_of::<Float64BladeBlock8>(),
        size_of::<Float64BladeBlock8>() as f64 / 8.0,
        align_of::<Float64BladeBlock8>()
    );
    println!(
        "[Cl3; 8] (full MV) : {:3} B total ({:.1} B/MV),   align = {:2} B",
        size_of::<[Cl3; 8]>(),
        size_of::<Cl3>() as f64,
        align_of::<[Cl3; 8]>()
    );
}

#[test]
fn test_metric2_precision_norm_and_scale_falsification() {
    const STEPS: usize = 100_000;

    // 2A. Unit basis blade composition (100,000 iterations)
    let unit_line = VrcLine64 {
        scales: [0; 8],
        blades: [0b0011; 8], // e12
        payload: [Q2_30_ONE; 8],
        meta: [0; 8],
    };
    let mut acc_unit = unit_line;
    for _ in 0..STEPS {
        acc_unit = acc_unit.geo_mul_fast(&unit_line);
    }
    assert_eq!(acc_unit.payload, [Q2_30_ONE; 8]);

    // 2B. Non-trivial rotor composition (theta = 0.37 rad, 100,000 steps)
    // Honest comparison: Q2.30 fixed-point vs IEEE 754 f32 vs IEEE 754 f64 (no renorm).
    let theta = 0.37_f64;
    let step_vrc = VrcRotor2DBatch8::splat_angle(theta);
    let mut acc_vrc = step_vrc;

    let (c32, s32) = ((0.5 * theta as f32).cos(), (0.5 * theta as f32).sin());
    let (mut ac32, mut as32) = (c32, s32);

    let (c64, s64) = ((0.5 * theta).cos(), (0.5 * theta).sin());
    let (mut ac64, mut as64) = (c64, s64);

    for _ in 0..STEPS {
        acc_vrc = acc_vrc.compose(&step_vrc);

        let nc32 = ac32 * c32 - as32 * s32;
        let ns32 = ac32 * s32 + as32 * c32;
        ac32 = nc32;
        as32 = ns32;

        let nc64 = ac64 * c64 - as64 * s64;
        let ns64 = ac64 * s64 + as64 * c64;
        ac64 = nc64;
        as64 = ns64;
    }

    let drift_vrc = (acc_vrc.norm_sq_f64(0) - 1.0).abs();
    let drift_f32 = ((ac32 as f64) * (ac32 as f64) + (as32 as f64) * (as32 as f64) - 1.0).abs();
    let drift_f64 = (ac64 * ac64 + as64 * as64 - 1.0).abs();

    // 2C. Extreme dynamic range / overflow resistance (2^20)^100 = 2^2000
    let (sc, bl, pl, mt) = VrcLine64::encode_lane_f64((1u64 << 20) as f64, 0b0001);
    let big_line = VrcLine64 {
        scales: [sc; 8],
        blades: [bl; 8],
        payload: [pl; 8],
        meta: [mt; 8],
    };
    let mut big_vrc = VrcLine64::identity();
    let mut big_f32 = 1.0_f32;
    let mut big_f64 = 1.0_f64;
    let factor = (1u64 << 20) as f64;
    for _ in 0..100 {
        big_vrc = big_vrc.geo_mul_normalized(&big_line);
        big_f32 *= factor as f32;
        big_f64 *= factor;
    }
    assert_eq!(big_vrc.scales[0], 2000);
    assert_eq!(big_vrc.payload[0], Q2_30_ONE);
    assert_eq!(big_vrc.meta[0] & VRC_META_ZERO, 0);
    assert!(big_f32.is_infinite());
    assert!(big_f64.is_infinite());

    println!("\n=== METRIC 2: PRECISION, NORM DRIFT & OVERFLOW FALSIFICATION ===");
    println!("2A. Unit e12 blade ({STEPS} steps)  -> VrcLine64 payload drift = 0 ULP (exact)");
    println!(
        "2B. Non-trivial 2D rotor (theta=0.37 rad, {STEPS} steps, unrenormalized |norm^2 - 1|):"
    );
    println!("    - IEEE 754 f32      : {:.6e}", drift_f32);
    println!("    - VrcLine64 (Q2.30) : {:.6e}", drift_vrc);
    println!("    - IEEE 754 f64      : {:.6e}", drift_f64);
    println!("2C. Extreme scale (2^20)^100 = 2^2000:");
    println!("    - IEEE 754 f32      : {} (overflow)", big_f32);
    println!("    - IEEE 754 f64      : {} (overflow)", big_f64);
    println!(
        "    - VrcLine64 (i16)   : 2^{} * {:.6} (exact, zero overflow)",
        big_vrc.scales[0],
        big_vrc.payload[0] as f64 / Q2_30_ONE as f64
    );

    // Sanity bounds: Q2.30 (30 frac bits) should beat f32 (23 frac bits) on norm drift,
    // while f64 (52 frac bits) remains strictly more accurate on mantissa.
    assert!(
        drift_vrc < 1e-4,
        "Q2.30 rotor drift unexpectedly large: {drift_vrc}"
    );
    assert!(
        drift_f64 < drift_vrc,
        "f64 should remain more precise than Q2.30"
    );
}

#[test]
fn test_metric3_throughput_benchmark_vs_ieee754() {
    const ITERS: usize = 2_000_000;

    let a_vrc = VrcLine64 {
        scales: [0; 8],
        blades: [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x0F],
        payload: [Q2_30_ONE; 8],
        meta: [0; 8],
    };
    let b_vrc = VrcLine64 {
        scales: [0; 8],
        blades: [0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x01, 0x83],
        payload: [Q2_30_ONE; 8],
        meta: [0; 8],
    };

    let a_f32 = Float32BladeBlock8 {
        blades: a_vrc.blades,
        values: [1.0; 8],
    };
    let b_f32 = Float32BladeBlock8 {
        blades: b_vrc.blades,
        values: [1.0; 8],
    };

    let a_f64 = Float64BladeBlock8 {
        blades: a_vrc.blades,
        values: [1.0; 8],
    };
    let b_f64 = Float64BladeBlock8 {
        blades: b_vrc.blades,
        values: [1.0; 8],
    };

    let a_cl3 = [Cl3::basis(1); 8];
    let b_cl3 = [Cl3::basis(2); 8];

    // 1. VrcLine64 portable
    let t0 = Instant::now();
    let mut acc_p = black_box(a_vrc);
    let rhs_p = black_box(b_vrc);
    for _ in 0..ITERS {
        acc_p = acc_p.geo_mul(&rhs_p);
    }
    black_box(acc_p);
    let dt_portable = t0.elapsed();

    // 2. VrcLine64 AVX2 / fast dispatch (hoisted feature check outside hot loop)
    let t1 = Instant::now();
    let mut acc_f = black_box(a_vrc);
    let rhs_f = black_box(b_vrc);
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            for _ in 0..ITERS {
                // SAFETY: AVX2 availability verified once outside the hot loop.
                acc_f = unsafe { acc_f.geo_mul_avx2(&rhs_f) };
            }
        } else {
            for _ in 0..ITERS {
                acc_f = acc_f.geo_mul(&rhs_f);
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        for _ in 0..ITERS {
            acc_f = acc_f.geo_mul(&rhs_f);
        }
    }
    black_box(acc_f);
    let dt_fast = t1.elapsed();

    // 3. IEEE 754 f32 blade block
    let t2 = Instant::now();
    let mut acc_32 = black_box(a_f32);
    let rhs_32 = black_box(b_f32);
    for _ in 0..ITERS {
        acc_32 = acc_32.geo_mul(&rhs_32);
    }
    black_box(acc_32);
    let dt_f32 = t2.elapsed();

    // 4. IEEE 754 f64 blade block
    let t3 = Instant::now();
    let mut acc_64 = black_box(a_f64);
    let rhs_64 = black_box(b_f64);
    for _ in 0..ITERS {
        acc_64 = acc_64.geo_mul(&rhs_64);
    }
    black_box(acc_64);
    let dt_f64 = t3.elapsed();

    // 5. Dense Cl3 multivector batch (8 full 8-component multivectors)
    let t4 = Instant::now();
    let mut acc_cl3 = black_box(a_cl3);
    let rhs_cl3 = black_box(b_cl3);
    for _ in 0..ITERS {
        for i in 0..8 {
            acc_cl3[i] = acc_cl3[i] * rhs_cl3[i];
        }
    }
    black_box(acc_cl3);
    let dt_cl3 = t4.elapsed();

    let ns_per_block = |d: std::time::Duration| d.as_secs_f64() * 1e9 / (ITERS as f64);
    let gops = |d: std::time::Duration| (ITERS as f64 * 8.0) / (d.as_secs_f64() * 1e9);

    println!("\n=== METRIC 3: THROUGHPUT ({ITERS} blocks x 8 lanes) ===");
    println!(
        "VrcLine64::geo_mul (portable) : {:6.2} ns/block | {:6.2} G-blade-ops/s",
        ns_per_block(dt_portable),
        gops(dt_portable)
    );
    println!(
        "VrcLine64::geo_mul_fast (SIMD): {:6.2} ns/block | {:6.2} G-blade-ops/s",
        ns_per_block(dt_fast),
        gops(dt_fast)
    );
    println!(
        "IEEE 754 f32 + SWAR blades    : {:6.2} ns/block | {:6.2} G-blade-ops/s",
        ns_per_block(dt_f32),
        gops(dt_f32)
    );
    println!(
        "IEEE 754 f64 + SWAR blades    : {:6.2} ns/block | {:6.2} G-blade-ops/s",
        ns_per_block(dt_f64),
        gops(dt_f64)
    );
    println!(
        "Dense [Cl3; 8] (f32 full MV)  : {:6.2} ns/block | {:6.2} G-mv-ops/s",
        ns_per_block(dt_cl3),
        gops(dt_cl3)
    );
}
