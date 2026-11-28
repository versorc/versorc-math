// ============================================================================
// VERSORC-MATH: CRITERION BENCHMARK — VrcBlock64 & VrcQuire64 vs IEEE 754
// License: Apache-2.0
// ============================================================================

use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use std::time::Duration;
use versorc_math::{VrcBlock64, VrcLine64, VrcQuire64};

fn bench_subkernels_vs_ieee(c: &mut Criterion) {
    // 1. Local uniform-scale block addition: VrcBlock64 (14 lanes, 64 B) vs [f64; 14] (112 B) vs [f32; 14] (56 B)
    let mut g_add = c.benchmark_group("subkernel_block_add_14lanes");
    g_add.throughput(Throughput::Elements(14));
    g_add.warm_up_time(Duration::from_millis(250));
    g_add.measurement_time(Duration::from_secs(1));
    g_add.sample_size(40);

    let a_f64 = [
        1.0, -2.5, 3.25, 0.5, -0.125, 7.0, 4.5, -6.0, 2.0, 1.5, -3.0, 0.25, 5.5, -1.0,
    ];
    let b_f64 = [
        0.5, 1.5, -1.25, 2.5, 3.125, -2.0, 1.5, 4.0, -1.0, 0.5, 2.0, 1.75, -0.5, 3.0,
    ];
    let a_f32 = a_f64.map(|x| x as f32);
    let b_f32 = b_f64.map(|x| x as f32);

    let ba = VrcBlock64::from_f64_slice(&a_f64, 0x01);
    let bb = VrcBlock64::from_f64_slice(&b_f64, 0x01);

    g_add.bench_function("VrcBlock64::add_block_auto (64B, 14x i32)", |b| {
        b.iter(|| black_box(black_box(&ba).add_block_auto(black_box(&bb))))
    });

    g_add.bench_function("IEEE_f32x14_add (56B)", |b| {
        b.iter(|| {
            let a = black_box(a_f32);
            let bv = black_box(b_f32);
            let mut out = [0.0f32; 14];
            for i in 0..14 {
                out[i] = a[i] + bv[i];
            }
            black_box(out)
        })
    });

    g_add.bench_function("IEEE_f64x14_add (112B)", |b| {
        b.iter(|| {
            let a = black_box(a_f64);
            let bv = black_box(b_f64);
            let mut out = [0.0f64; 14];
            for i in 0..14 {
                out[i] = a[i] + bv[i];
            }
            black_box(out)
        })
    });

    g_add.finish();

    // 2. Global reduction (1024 elements): VrcQuire64 (exact 448-bit) vs f64 naive vs f64 Kahan
    let mut g_red = c.benchmark_group("subkernel_global_reduction_1024");
    g_red.throughput(Throughput::Elements(1024));
    g_red.warm_up_time(Duration::from_millis(250));
    g_red.measurement_time(Duration::from_secs(1));
    g_red.sample_size(40);

    let vals_f64: Vec<f64> = (0..1024)
        .map(|i| match i % 4 {
            0 => 1.0e18,
            1 => 1.0,
            2 => -1.0e18,
            _ => 0.125,
        })
        .collect();
    let lines: Vec<VrcLine64> = vals_f64
        .chunks_exact(8)
        .map(|c| {
            let arr: [f64; 8] = c.try_into().unwrap();
            VrcLine64::from_f64_slice(&arr, &[0; 8])
        })
        .collect();

    g_red.bench_function("VrcQuire64::accumulate_line (exact 448-bit)", |b| {
        b.iter(|| {
            let mut q = VrcQuire64::new();
            for line in black_box(&lines) {
                q.accumulate_line(line);
            }
            black_box(q.to_f64())
        })
    });

    g_red.bench_function("IEEE_f64_naive_sum (fails cancellation)", |b| {
        b.iter(|| {
            let mut s = 0.0_f64;
            for &v in black_box(&vals_f64) {
                s += v;
            }
            black_box(s)
        })
    });

    g_red.bench_function("IEEE_f64_kahan_sum (fails at 1e18)", |b| {
        b.iter(|| {
            let mut s = 0.0_f64;
            let mut comp = 0.0_f64;
            for &v in black_box(&vals_f64) {
                let y = v - comp;
                let t = s + y;
                comp = (t - s) - y;
                s = t;
            }
            black_box(s)
        })
    });

    g_red.finish();
}

criterion_group!(benches, bench_subkernels_vs_ieee);
criterion_main!(benches);
