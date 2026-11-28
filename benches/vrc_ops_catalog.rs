// ============================================================================
// VERSORC-MATH: CRITERION SPEED & COST BENCHMARK FOR NUMPY-STYLE OP CATALOG
// License: Apache-2.0
// ============================================================================

use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use std::time::Duration;
use versorc_math::VrcLine64;

fn bench_catalog_vs_ieee(c: &mut Criterion) {
    let mut group = c.benchmark_group("vrc_ops_catalog_8lane");
    group.throughput(Throughput::Elements(8));
    group.warm_up_time(Duration::from_millis(250));
    group.measurement_time(Duration::from_secs(1));
    group.sample_size(40);

    let a_f64: [f64; 8] = [
        0.125,
        0.5,
        1.0,
        std::f64::consts::SQRT_2,
        std::f64::consts::E,
        10.0,
        123.456,
        1024.5,
    ];
    let b_f64: [f64; 8] = [2.0, 0.75, std::f64::consts::PI, 0.333, 5.5, 0.2, 7.89, 16.0];
    let a_f32: [f32; 8] = a_f64.map(|x| x as f32);
    let b_f32: [f32; 8] = b_f64.map(|x| x as f32);
    let masks = [0u8; 8];

    let va = VrcLine64::from_f64_slice(&a_f64, &masks);
    let vb = VrcLine64::from_f64_slice(&b_f64, &masks);

    // 1. SWAR bit shortcuts: abs + scale_pow2
    group.bench_function("abs_VrcLine64_SWAR", |b| {
        b.iter(|| black_box(black_box(&va).abs()))
    });
    group.bench_function("abs_f64x8", |b| {
        b.iter(|| black_box(black_box(a_f64).map(|x| x.abs())))
    });

    group.bench_function("scale_pow2_VrcLine64_i16", |b| {
        b.iter(|| black_box(black_box(&va).scale_pow2(3)))
    });
    group.bench_function("scale_pow2_f64x8", |b| {
        b.iter(|| black_box(black_box(a_f64).map(|x| x * 8.0)))
    });

    // 2. Division
    group.bench_function("div_VrcLine64", |b| {
        b.iter(|| black_box(black_box(&va).div(black_box(&vb))))
    });
    group.bench_function("div_f64x8", |b| {
        b.iter(|| {
            let a = black_box(a_f64);
            let bv = black_box(b_f64);
            let mut out = [0.0f64; 8];
            for i in 0..8 {
                out[i] = a[i] / bv[i];
            }
            black_box(out)
        })
    });

    // 3. sqrt
    group.bench_function("sqrt_VrcLine64_isqrt", |b| {
        b.iter(|| black_box(black_box(&va).sqrt()))
    });
    group.bench_function("sqrt_f64x8", |b| {
        b.iter(|| black_box(black_box(a_f64).map(|x| x.sqrt())))
    });

    // 4. log2
    group.bench_function("log2_VrcLine64_scale_poly", |b| {
        b.iter(|| black_box(black_box(&va).log2()))
    });
    group.bench_function("log2_f64x8_libm", |b| {
        b.iter(|| black_box(black_box(a_f64).map(|x| x.log2())))
    });
    group.bench_function("log2_f32x8_libm", |b| {
        b.iter(|| black_box(black_box(a_f32).map(|x| x.log2())))
    });

    // 5. exp2
    group.bench_function("exp2_VrcLine64_scale_poly", |b| {
        b.iter(|| black_box(black_box(&vb).exp2()))
    });
    group.bench_function("exp2_f64x8_libm", |b| {
        b.iter(|| black_box(black_box(b_f64).map(|x| x.exp2())))
    });
    group.bench_function("exp2_f32x8_libm", |b| {
        b.iter(|| black_box(black_box(b_f32).map(|x| x.exp2())))
    });

    // 6. sin_cos
    group.bench_function("sin_cos_VrcLine64_Q230", |b| {
        b.iter(|| black_box(black_box(&vb).sin_cos()))
    });
    group.bench_function("sin_cos_f64x8_libm", |b| {
        b.iter(|| black_box(black_box(b_f64).map(|x| x.sin_cos())))
    });

    // 7. minimum
    group.bench_function("minimum_VrcLine64_O1", |b| {
        b.iter(|| black_box(black_box(&va).minimum(black_box(&vb))))
    });
    group.bench_function("minimum_f64x8", |b| {
        b.iter(|| {
            let a = black_box(a_f64);
            let bv = black_box(b_f64);
            let mut out = [0.0f64; 8];
            for i in 0..8 {
                out[i] = a[i].min(bv[i]);
            }
            black_box(out)
        })
    });

    group.finish();
}

criterion_group!(benches, bench_catalog_vs_ieee);
criterion_main!(benches);
