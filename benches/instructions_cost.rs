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

// True zero-padding SoA footprints: VrcLine64 = 64 B, f32x8+blades = 40 B, f64x4x2+blades = 72 B.
const _: () = assert!(std::mem::size_of::<VrcLine64>() == 64);
const _: () = assert!(std::mem::size_of::<[u8; 8]>() + std::mem::size_of::<f32x8>() == 40);
const _: () = assert!(std::mem::size_of::<[u8; 8]>() + 2 * std::mem::size_of::<f64x4>() == 72);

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
fn kernel_wide_f32x8_swar(
    a_b: &[[u8; 8]],
    b_b: &[[u8; 8]],
    a_v: &[f32x8],
    b_v: &[f32x8],
    out_b: &mut [[u8; 8]],
    out_v: &mut [f32x8],
) {
    for i in 0..a_b.len() {
        out_b[i] = VrcLine64::blade_mul_euclid_swar(a_b[i], b_b[i]);
        out_v[i] = a_v[i] * b_v[i];
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn kernel_wide_f64x4x2_swar(
    a_b: &[[u8; 8]],
    b_b: &[[u8; 8]],
    a_lo: &[f64x4],
    a_hi: &[f64x4],
    b_lo: &[f64x4],
    b_hi: &[f64x4],
    out_b: &mut [[u8; 8]],
    out_lo: &mut [f64x4],
    out_hi: &mut [f64x4],
) {
    for i in 0..a_b.len() {
        out_b[i] = VrcLine64::blade_mul_euclid_swar(a_b[i], b_b[i]);
        out_lo[i] = a_lo[i] * b_lo[i];
        out_hi[i] = a_hi[i] * b_hi[i];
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

    let a_b32 = vec![[0x01u8, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x0F]; N_BLOCKS];
    let b_b32 = vec![[0x02u8, 0x03, 0x04, 0x05, 0x06, 0x07, 0x01, 0x83]; N_BLOCKS];
    let a_v32 = vec![f32x8::splat(1.0); N_BLOCKS];
    let b_v32 = vec![f32x8::splat(1.0); N_BLOCKS];
    let mut out_b32 = vec![[0u8; 8]; N_BLOCKS];
    let mut out_v32 = vec![f32x8::splat(0.0); N_BLOCKS];
    kernel_wide_f32x8_swar(
        black_box(&a_b32),
        black_box(&b_b32),
        black_box(&a_v32),
        black_box(&b_v32),
        black_box(&mut out_b32),
        black_box(&mut out_v32),
    );

    let a_b64 = vec![[0x01u8, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x0F]; N_BLOCKS];
    let b_b64 = vec![[0x02u8, 0x03, 0x04, 0x05, 0x06, 0x07, 0x01, 0x83]; N_BLOCKS];
    let a_lo64 = vec![f64x4::splat(1.0); N_BLOCKS];
    let a_hi64 = vec![f64x4::splat(1.0); N_BLOCKS];
    let b_lo64 = vec![f64x4::splat(1.0); N_BLOCKS];
    let b_hi64 = vec![f64x4::splat(1.0); N_BLOCKS];
    let mut out_b64 = vec![[0u8; 8]; N_BLOCKS];
    let mut out_lo64 = vec![f64x4::splat(0.0); N_BLOCKS];
    let mut out_hi64 = vec![f64x4::splat(0.0); N_BLOCKS];
    kernel_wide_f64x4x2_swar(
        black_box(&a_b64),
        black_box(&b_b64),
        black_box(&a_lo64),
        black_box(&a_hi64),
        black_box(&b_lo64),
        black_box(&b_hi64),
        black_box(&mut out_b64),
        black_box(&mut out_lo64),
        black_box(&mut out_hi64),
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
