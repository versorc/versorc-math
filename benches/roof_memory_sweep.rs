// ============================================================================
// VERSORC-MATH: ROOFLINE MEMORY HIERARCHY SWEEP (L1 -> L2/L3 -> DRAM)
// License: Apache-2.0
//
// Measures effective memory bandwidth (GB/s) and latency across working sets:
//   - L1 cache : ~16 KB  (256 blocks)
//   - L2/L3    : ~2 MB   (32,768 blocks)
//   - DRAM     : ~64 MB  (1,048,576 blocks)
// Compares VrcLine64 (64 B, 1 L1 line) vs wide::f32x8+blades (40 B) vs
// wide::f64x4x2+blades (72 B, split cache lines).
// ============================================================================

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use std::time::Duration;
use versorc_math::{VrcLine64, Q2_30_ONE};
use wide::{f32x8, f64x4};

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

fn bench_roofline_sweep(c: &mut Criterion) {
    // Working-set tiers (number of 8-lane blocks per array; 3 arrays = A, B, Out)
    // 256 blocks  -> ~16 KB per VrcLine64 array (48 KB total, L1/L2 boundary)
    // 16384 blocks -> ~1 MB per VrcLine64 array (3 MB total, L2/L3)
    // 524288 blocks -> ~32 MB per VrcLine64 array (96 MB total, DRAM)
    let tiers: [(&str, usize); 3] = [
        ("L1_16KB", 256),
        ("L2L3_3MB", 16_384),
        ("DRAM_96MB", 524_288),
    ];

    let mut group = c.benchmark_group("roofline_memory_sweep");
    group.warm_up_time(Duration::from_millis(300));
    group.measurement_time(Duration::from_secs(2));
    group.sample_size(20);

    for (label, n_blocks) in tiers {
        // Report bandwidth in terms of VrcLine64 bytes moved (2 reads + 1 write = 3 * 64 B/block)
        // so all three representations are compared on equal work (n_blocks * 8 algebraic products).
        let logical_bytes = (n_blocks * std::mem::size_of::<VrcLine64>() * 3) as u64;
        group.throughput(Throughput::Bytes(logical_bytes));

        let a_vrc = vec![
            VrcLine64 {
                scales: [0; 8],
                blades: [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x0F],
                payload: [Q2_30_ONE; 8],
                meta: [0; 8],
            };
            n_blocks
        ];
        let b_vrc = vec![
            VrcLine64 {
                scales: [0; 8],
                blades: [0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x01, 0x83],
                payload: [Q2_30_ONE; 8],
                meta: [0; 8],
            };
            n_blocks
        ];
        let mut out_vrc = vec![VrcLine64::zero(); n_blocks];

        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            group.bench_with_input(
                BenchmarkId::new("VrcLine64_64B_avx2", label),
                &n_blocks,
                |b, _| {
                    b.iter(|| {
                        for i in 0..n_blocks {
                            // SAFETY: AVX2 checked above.
                            out_vrc[i] = unsafe { a_vrc[i].geo_mul_avx2(&b_vrc[i]) };
                        }
                        black_box(&out_vrc);
                    })
                },
            );
        }

        drop(a_vrc);
        drop(b_vrc);
        drop(out_vrc);

        let a_f32 = vec![
            WideF32Block8 {
                blades: [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x0F],
                vals: f32x8::splat(1.0),
            };
            n_blocks
        ];
        let b_f32 = vec![
            WideF32Block8 {
                blades: [0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x01, 0x83],
                vals: f32x8::splat(1.0),
            };
            n_blocks
        ];
        let mut out_f32 = vec![
            WideF32Block8 {
                blades: [0; 8],
                vals: f32x8::splat(0.0),
            };
            n_blocks
        ];

        group.bench_with_input(
            BenchmarkId::new("wide_f32x8_40B", label),
            &n_blocks,
            |b, _| {
                b.iter(|| {
                    for i in 0..n_blocks {
                        out_f32[i] = WideF32Block8 {
                            blades: VrcLine64::blade_mul_euclid_swar(
                                a_f32[i].blades,
                                b_f32[i].blades,
                            ),
                            vals: a_f32[i].vals * b_f32[i].vals,
                        };
                    }
                    black_box(&out_f32);
                })
            },
        );

        drop(a_f32);
        drop(b_f32);
        drop(out_f32);

        let a_f64 = vec![
            WideF64Block8 {
                blades: [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x0F],
                lo: f64x4::splat(1.0),
                hi: f64x4::splat(1.0),
            };
            n_blocks
        ];
        let b_f64 = vec![
            WideF64Block8 {
                blades: [0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x01, 0x83],
                lo: f64x4::splat(1.0),
                hi: f64x4::splat(1.0),
            };
            n_blocks
        ];
        let mut out_f64 = vec![
            WideF64Block8 {
                blades: [0; 8],
                lo: f64x4::splat(0.0),
                hi: f64x4::splat(0.0),
            };
            n_blocks
        ];

        group.bench_with_input(
            BenchmarkId::new("wide_f64x4x2_72B", label),
            &n_blocks,
            |b, _| {
                b.iter(|| {
                    for i in 0..n_blocks {
                        out_f64[i] = WideF64Block8 {
                            blades: VrcLine64::blade_mul_euclid_swar(
                                a_f64[i].blades,
                                b_f64[i].blades,
                            ),
                            lo: a_f64[i].lo * b_f64[i].lo,
                            hi: a_f64[i].hi * b_f64[i].hi,
                        };
                    }
                    black_box(&out_f64);
                })
            },
        );
    }

    group.finish();
}

criterion_group!(benches, bench_roofline_sweep);
criterion_main!(benches);
