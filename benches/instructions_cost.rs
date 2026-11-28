// ============================================================================
// VERSORC-MATH: DETERMINISTIC INSTRUCTION & L1 CACHE COST HARNESS (CALLGRIND)
// License: Apache-2.0
//
// Designed to be profiled under Valgrind Callgrind:
//   valgrind --tool=callgrind --cache-sim=yes --branch-sim=yes \
//     <target/release/deps/instructions_cost-*>
//
// Each workload is isolated in an `#[inline(never)]` function so Callgrind
// reports exact deterministic Ir (instructions), D1mr/D1mw (L1 data misses),
// DLmr/DLmw (LL misses), and Bcm (branch mispredicts) per kernel.
// ============================================================================

use glam::{DQuat, DVec3, Quat, Vec3};
use std::hint::black_box;
use versorc_math::{VrcLine64, VrcRotor3DBatch8, Q2_30_ONE};
use wide::{f32x8, f64x4};

const N_BLOCKS: usize = 4096; // 256 KB working set per VrcLine64 array (stresses L1/L2)

#[repr(C)]
#[derive(Copy, Clone)]
struct WideF32Block8 {
    blades: [u8; 8],
    vals: f32x8,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct WideF64Block8 {
    blades: [u8; 8],
    lo: f64x4,
    hi: f64x4,
}

#[inline(never)]
fn kernel_vrc_line64_avx2(a: &[VrcLine64], b: &[VrcLine64], out: &mut [VrcLine64]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        for i in 0..a.len() {
            // SAFETY: AVX2 checked once outside loop.
            out[i] = unsafe { a[i].geo_mul_avx2(&b[i]) };
        }
        return;
    }
    for i in 0..a.len() {
        out[i] = a[i].geo_mul(&b[i]);
    }
}

#[inline(never)]
fn kernel_wide_f32x8_swar(a: &[WideF32Block8], b: &[WideF32Block8], out: &mut [WideF32Block8]) {
    for i in 0..a.len() {
        out[i] = WideF32Block8 {
            blades: VrcLine64::blade_mul_euclid_swar(a[i].blades, b[i].blades),
            vals: a[i].vals * b[i].vals,
        };
    }
}

#[inline(never)]
fn kernel_wide_f64x4x2_swar(a: &[WideF64Block8], b: &[WideF64Block8], out: &mut [WideF64Block8]) {
    for i in 0..a.len() {
        out[i] = WideF64Block8 {
            blades: VrcLine64::blade_mul_euclid_swar(a[i].blades, b[i].blades),
            lo: a[i].lo * b[i].lo,
            hi: a[i].hi * b[i].hi,
        };
    }
}

#[inline(never)]
fn kernel_vrc_rotor3d_batch8(
    a: &[VrcRotor3DBatch8],
    b: &[VrcRotor3DBatch8],
    out: &mut [VrcRotor3DBatch8],
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        for i in 0..a.len() {
            // SAFETY: AVX2 checked once outside loop.
            out[i] = unsafe { a[i].compose_avx2(&b[i]) };
        }
        return;
    }
    for i in 0..a.len() {
        out[i] = a[i].compose(&b[i]);
    }
}

#[inline(never)]
fn kernel_glam_quat_f32_x8(a: &[[Quat; 8]], b: &[[Quat; 8]], out: &mut [[Quat; 8]]) {
    for i in 0..a.len() {
        for k in 0..8 {
            out[i][k] = a[i][k] * b[i][k];
        }
    }
}

#[inline(never)]
fn kernel_glam_dquat_f64_x8(a: &[[DQuat; 8]], b: &[[DQuat; 8]], out: &mut [[DQuat; 8]]) {
    for i in 0..a.len() {
        for k in 0..8 {
            out[i][k] = a[i][k] * b[i][k];
        }
    }
}

fn main() {
    // 1. 8-lane blade streaming kernels (4096 blocks = 32,768 blade products each)
    let a_vrc = vec![
        VrcLine64 {
            scales: [0; 8],
            blades: [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x0F],
            payload: [Q2_30_ONE; 8],
            meta: [0; 8],
        };
        N_BLOCKS
    ];
    let b_vrc = vec![
        VrcLine64 {
            scales: [0; 8],
            blades: [0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x01, 0x83],
            payload: [Q2_30_ONE; 8],
            meta: [0; 8],
        };
        N_BLOCKS
    ];
    let mut out_vrc = vec![VrcLine64::zero(); N_BLOCKS];
    kernel_vrc_line64_avx2(
        black_box(&a_vrc),
        black_box(&b_vrc),
        black_box(&mut out_vrc),
    );

    let a_f32 = vec![
        WideF32Block8 {
            blades: [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x0F],
            vals: f32x8::splat(1.0),
        };
        N_BLOCKS
    ];
    let b_f32 = vec![
        WideF32Block8 {
            blades: [0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x01, 0x83],
            vals: f32x8::splat(1.0),
        };
        N_BLOCKS
    ];
    let mut out_f32 = vec![
        WideF32Block8 {
            blades: [0; 8],
            vals: f32x8::splat(0.0),
        };
        N_BLOCKS
    ];
    kernel_wide_f32x8_swar(
        black_box(&a_f32),
        black_box(&b_f32),
        black_box(&mut out_f32),
    );

    let a_f64 = vec![
        WideF64Block8 {
            blades: [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x0F],
            lo: f64x4::splat(1.0),
            hi: f64x4::splat(1.0),
        };
        N_BLOCKS
    ];
    let b_f64 = vec![
        WideF64Block8 {
            blades: [0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x01, 0x83],
            lo: f64x4::splat(1.0),
            hi: f64x4::splat(1.0),
        };
        N_BLOCKS
    ];
    let mut out_f64 = vec![
        WideF64Block8 {
            blades: [0; 8],
            lo: f64x4::splat(0.0),
            hi: f64x4::splat(0.0),
        };
        N_BLOCKS
    ];
    kernel_wide_f64x4x2_swar(
        black_box(&a_f64),
        black_box(&b_f64),
        black_box(&mut out_f64),
    );

    // 2. 3D rotor streaming kernels (1024 blocks = 8,192 3D rotations each)
    let n_rot = 1024;
    let r_vrc = VrcRotor3DBatch8::splat_axis_angle(1.0, 2.0, 3.0, 0.0137);
    let a_rv = vec![r_vrc; n_rot];
    let b_rv = vec![r_vrc; n_rot];
    let mut out_rv = vec![r_vrc; n_rot];
    kernel_vrc_rotor3d_batch8(black_box(&a_rv), black_box(&b_rv), black_box(&mut out_rv));

    let q32 = Quat::from_axis_angle(Vec3::new(1.0, 2.0, 3.0).normalize(), 0.0137);
    let a_q32 = vec![[q32; 8]; n_rot];
    let b_q32 = vec![[q32; 8]; n_rot];
    let mut out_q32 = vec![[Quat::IDENTITY; 8]; n_rot];
    kernel_glam_quat_f32_x8(
        black_box(&a_q32),
        black_box(&b_q32),
        black_box(&mut out_q32),
    );

    let q64 = DQuat::from_axis_angle(DVec3::new(1.0, 2.0, 3.0).normalize(), 0.0137);
    let a_q64 = vec![[q64; 8]; n_rot];
    let b_q64 = vec![[q64; 8]; n_rot];
    let mut out_q64 = vec![[DQuat::IDENTITY; 8]; n_rot];
    kernel_glam_dquat_f64_x8(
        black_box(&a_q64),
        black_box(&b_q64),
        black_box(&mut out_q64),
    );
}
