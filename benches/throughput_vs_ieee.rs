// ============================================================================
// VERSORC-MATH: CRITERION THROUGHPUT BENCHMARK — VrcLine64 vs wide, glam, nalgebra
// License: Apache-2.0
// ============================================================================

use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use glam::{DQuat, DVec3, Quat, Vec3};
use nalgebra::{Matrix4, UnitQuaternion, Vector3};
use std::time::Duration;
use versorc_math::{VrcLine64, VrcRotor3DBatch8, VrcVec3Batch8, Q2_30_ONE};
use wide::{f32x8, f64x4};

fn bench_blade_8lane_throughput(c: &mut Criterion) {
    let mut group = c.benchmark_group("blade_8lane_mul");
    group.throughput(Throughput::Elements(8));
    group.warm_up_time(Duration::from_millis(400));
    group.measurement_time(Duration::from_secs(2));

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

    group.bench_function("VrcLine64::geo_mul_portable", |b| {
        let mut acc = black_box(a_vrc);
        let rhs = black_box(b_vrc);
        b.iter(|| {
            acc = acc.geo_mul(black_box(&rhs));
            black_box(acc)
        })
    });

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        group.bench_function("VrcLine64::geo_mul_avx2", |b| {
            let mut acc = black_box(a_vrc);
            let rhs = black_box(b_vrc);
            b.iter(|| {
                // SAFETY: AVX2 checked above.
                acc = unsafe { acc.geo_mul_avx2(black_box(&rhs)) };
                black_box(acc)
            })
        });
    }

    group.bench_function("wide::f32x8 + SWAR_blades", |b| {
        let mut v = black_box(f32x8::splat(1.0));
        let mut bl = black_box(a_vrc.blades);
        let rhs_v = black_box(f32x8::splat(1.0));
        let rhs_bl = black_box(b_vrc.blades);
        b.iter(|| {
            bl = VrcLine64::blade_mul_euclid_swar(bl, black_box(rhs_bl));
            v *= black_box(rhs_v);
            black_box((bl, v))
        })
    });

    group.bench_function("wide::f64x4x2 + SWAR_blades", |b| {
        let mut v0 = black_box(f64x4::splat(1.0));
        let mut v1 = black_box(f64x4::splat(1.0));
        let mut bl = black_box(a_vrc.blades);
        let rhs_v0 = black_box(f64x4::splat(1.0));
        let rhs_v1 = black_box(f64x4::splat(1.0));
        let rhs_bl = black_box(b_vrc.blades);
        b.iter(|| {
            bl = VrcLine64::blade_mul_euclid_swar(bl, black_box(rhs_bl));
            v0 *= black_box(rhs_v0);
            v1 *= black_box(rhs_v1);
            black_box((bl, v0, v1))
        })
    });

    group.bench_function("VrcLine64::add_same_blade (arbitrary scales)", |b| {
        let mut a = VrcLine64::zero();
        let mut rhs = VrcLine64::zero();
        for i in 0..8 {
            let (sa, ba, pa, ma) = VrcLine64::encode_lane_f64(1.0e6 + i as f64, 0b0001);
            let (sb, bb, pb, mb) = VrcLine64::encode_lane_f64(1.0e-3 * (i + 1) as f64, 0b0001);
            a.scales[i] = sa;
            a.blades[i] = ba;
            a.payload[i] = pa;
            a.meta[i] = ma;
            rhs.scales[i] = sb;
            rhs.blades[i] = bb;
            rhs.payload[i] = pb;
            rhs.meta[i] = mb;
        }
        let mut acc = black_box(a);
        let rhs = black_box(rhs);
        b.iter(|| {
            acc = acc.add_same_blade(black_box(&rhs));
            black_box(acc)
        })
    });

    group.finish();
}

fn bench_3d_rotation_batch8_throughput(c: &mut Criterion) {
    let mut group = c.benchmark_group("rotor3d_batch8_compose");
    group.throughput(Throughput::Elements(8));
    group.warm_up_time(Duration::from_millis(400));
    group.measurement_time(Duration::from_secs(2));

    let step_vrc = VrcRotor3DBatch8::splat_axis_angle(1.0, 2.0, 3.0, 0.0137);
    let step_glam32 = Quat::from_axis_angle(Vec3::new(1.0, 2.0, 3.0).normalize(), 0.0137);
    let step_glam64 = DQuat::from_axis_angle(DVec3::new(1.0, 2.0, 3.0).normalize(), 0.0137);
    let na_axis = nalgebra::Unit::new_normalize(Vector3::new(1.0f32, 2.0, 3.0));
    let step_na_mat4: Matrix4<f32> =
        UnitQuaternion::from_axis_angle(&na_axis, 0.0137).to_homogeneous();

    group.bench_function("VrcRotor3DBatch8 (Q2.30 SoA scalar)", |b| {
        let mut acc = black_box(step_vrc);
        let rhs = black_box(step_vrc);
        b.iter(|| {
            acc = acc.compose(black_box(&rhs));
            black_box(acc)
        })
    });

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        group.bench_function("VrcRotor3DBatch8 (Q2.30 SoA AVX2)", |b| {
            let mut acc = black_box(step_vrc);
            let rhs = black_box(step_vrc);
            b.iter(|| {
                // SAFETY: AVX2 checked above.
                acc = unsafe { acc.compose_avx2(black_box(&rhs)) };
                black_box(acc)
            })
        });
    }

    group.bench_function("glam::Quat x8 (f32 SIMD)", |b| {
        let mut acc = black_box([step_glam32; 8]);
        let rhs = black_box([step_glam32; 8]);
        b.iter(|| {
            for i in 0..8 {
                acc[i] *= black_box(rhs[i]);
            }
            black_box(acc)
        })
    });

    group.bench_function("glam::DQuat x8 (f64 SIMD)", |b| {
        let mut acc = black_box([step_glam64; 8]);
        let rhs = black_box([step_glam64; 8]);
        b.iter(|| {
            for i in 0..8 {
                acc[i] *= black_box(rhs[i]);
            }
            black_box(acc)
        })
    });

    group.bench_function("nalgebra::Matrix4<f32> x8", |b| {
        let mut acc = black_box([step_na_mat4; 8]);
        let rhs = black_box([step_na_mat4; 8]);
        b.iter(|| {
            for i in 0..8 {
                acc[i] *= black_box(rhs[i]);
            }
            black_box(acc)
        })
    });

    group.finish();
}

fn bench_ga_sandwich_3d_batch8(c: &mut Criterion) {
    let mut group = c.benchmark_group("ga_sandwich_3d_batch8");
    group.throughput(Throughput::Elements(8));
    group.warm_up_time(Duration::from_millis(400));
    group.measurement_time(Duration::from_secs(2));

    let rot_vrc = VrcRotor3DBatch8::splat_axis_angle(1.0, 2.0, 3.0, 0.37);
    let vec_vrc = VrcVec3Batch8::splat(0.6, -0.3, 0.5);

    let rot_glam32 = Quat::from_axis_angle(Vec3::new(1.0, 2.0, 3.0).normalize(), 0.37);
    let vec_glam32 = Vec3::new(0.6, -0.3, 0.5);

    let rot_glam64 = DQuat::from_axis_angle(DVec3::new(1.0, 2.0, 3.0).normalize(), 0.37);
    let vec_glam64 = DVec3::new(0.6, -0.3, 0.5);

    let na_axis = nalgebra::Unit::new_normalize(Vector3::new(1.0f32, 2.0, 3.0));
    let mat_na: Matrix4<f32> = UnitQuaternion::from_axis_angle(&na_axis, 0.37).to_homogeneous();
    let vec_na = Vector3::new(0.6f32, -0.3, 0.5);

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        group.bench_function("VrcRotor3DBatch8::sandwich_vec3_avx2 (Q2.30)", |b| {
            let r = black_box(rot_vrc);
            let mut v = black_box(vec_vrc);
            b.iter(|| {
                // SAFETY: AVX2 checked above.
                v = unsafe { r.sandwich_vec3_avx2(black_box(&v)) };
                black_box(v)
            })
        });
    }

    group.bench_function("glam::Quat::mul_vec3 x8 (f32 SIMD)", |b| {
        let r = black_box([rot_glam32; 8]);
        let mut v = black_box([vec_glam32; 8]);
        b.iter(|| {
            for i in 0..8 {
                v[i] = r[i] * black_box(v[i]);
            }
            black_box(v)
        })
    });

    group.bench_function("glam::DQuat::mul_vec3 x8 (f64 SIMD)", |b| {
        let r = black_box([rot_glam64; 8]);
        let mut v = black_box([vec_glam64; 8]);
        b.iter(|| {
            for i in 0..8 {
                v[i] = r[i] * black_box(v[i]);
            }
            black_box(v)
        })
    });

    group.bench_function("nalgebra::Matrix4::transform_vector x8 (f32)", |b| {
        let m = black_box([mat_na; 8]);
        let mut v = black_box([vec_na; 8]);
        b.iter(|| {
            for i in 0..8 {
                v[i] = m[i].transform_vector(black_box(&v[i]));
            }
            black_box(v)
        })
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_blade_8lane_throughput,
    bench_3d_rotation_batch8_throughput,
    bench_ga_sandwich_3d_batch8
);
criterion_main!(benches);
