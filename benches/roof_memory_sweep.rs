// ============================================================================
// VERSORC-MATH: ROOFLINE MEMORY HIERARCHY SWEEP (L1 -> L2/L3 -> DRAM)
// License: Apache-2.0
//
// Measures effective throughput (Gelem/s) and latency across working sets:
//   - L1 cache : ~48 KB total (256 blocks x 3 arrays x 64 B)
//   - L2/L3    : ~3 MB total  (16,384 blocks x 3 arrays x 64 B)
//   - DRAM     : ~96 MB total (524,288 blocks x 3 arrays x 64 B)
// Compares VrcLine64 (64 B, 1 L1 line) vs SoA wide::f32x8+blades (true 40 B/blk) vs
// SoA wide::f64x4x2+blades (true 72 B/blk, zero alignment padding).
// ============================================================================

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use std::time::Duration;
use versorc_math::{VrcLine64, Q2_30_ONE};
use wide::{f32x8, f64x4};

const _: () = assert!(std::mem::size_of::<VrcLine64>() == 64);
const _: () = assert!(std::mem::size_of::<[u8; 8]>() + std::mem::size_of::<f32x8>() == 40);
const _: () = assert!(std::mem::size_of::<[u8; 8]>() + 2 * std::mem::size_of::<f64x4>() == 72);

fn bench_roofline_sweep(c: &mut Criterion) {
    // Working-set tiers (number of 8-lane blocks per array; 3 arrays = A, B, Out)
    // 256 blocks    -> ~16 KB per VrcLine64 array (48 KB total, L1/L2 boundary)
    // 16384 blocks  -> ~1 MB per VrcLine64 array (3 MB total, L2/L3)
    // 524288 blocks -> ~32 MB per VrcLine64 array (96 MB total, DRAM)
    let tiers: [(&str, usize); 3] = [
        ("L1_48KB", 256),
        ("L2L3_3MB", 16_384),
        ("DRAM_96MB", 524_288),
    ];

    let mut group = c.benchmark_group("roofline_memory_sweep");
    group.warm_up_time(Duration::from_millis(300));
    group.measurement_time(Duration::from_secs(2));
    group.sample_size(20);

    for (label, n_blocks) in tiers {
        // Equal-work throughput in algebraic 8-lane elements processed.
        group.throughput(Throughput::Elements((n_blocks * 8) as u64));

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

        let use_avx2 = {
            #[cfg(target_arch = "x86_64")]
            {
                is_x86_feature_detected!("avx2")
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                false
            }
        };
        let vrc_id = if use_avx2 {
            "VrcLine64_64B_avx2"
        } else {
            "VrcLine64_64B_portable"
        };
        group.bench_with_input(BenchmarkId::new(vrc_id, label), &n_blocks, |b, _| {
            b.iter(|| {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    for i in 0..n_blocks {
                        // SAFETY: AVX2 checked above.
                        out_vrc[i] = unsafe { a_vrc[i].geo_mul_avx2(&b_vrc[i]) };
                    }
                    black_box(&out_vrc);
                    return;
                }
                for i in 0..n_blocks {
                    out_vrc[i] = a_vrc[i].geo_mul(&b_vrc[i]);
                }
                black_box(&out_vrc);
            })
        });

        drop(a_vrc);
        drop(b_vrc);
        drop(out_vrc);

        let a_b32 = vec![[0x01u8, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x0F]; n_blocks];
        let b_b32 = vec![[0x02u8, 0x03, 0x04, 0x05, 0x06, 0x07, 0x01, 0x83]; n_blocks];
        let mut out_b32 = vec![[0u8; 8]; n_blocks];
        let a_v32 = vec![f32x8::splat(1.0); n_blocks];
        let b_v32 = vec![f32x8::splat(1.0); n_blocks];
        let mut out_v32 = vec![f32x8::splat(0.0); n_blocks];

        group.bench_with_input(
            BenchmarkId::new("wide_f32x8_soa_40B", label),
            &n_blocks,
            |b, _| {
                b.iter(|| {
                    for i in 0..n_blocks {
                        out_b32[i] = VrcLine64::blade_mul_euclid_swar(a_b32[i], b_b32[i]);
                        out_v32[i] = a_v32[i] * b_v32[i];
                    }
                    black_box((&out_b32, &out_v32));
                })
            },
        );

        drop(a_b32);
        drop(b_b32);
        drop(out_b32);
        drop(a_v32);
        drop(b_v32);
        drop(out_v32);

        let a_b64 = vec![[0x01u8, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x0F]; n_blocks];
        let b_b64 = vec![[0x02u8, 0x03, 0x04, 0x05, 0x06, 0x07, 0x01, 0x83]; n_blocks];
        let mut out_b64 = vec![[0u8; 8]; n_blocks];
        let a_lo64 = vec![f64x4::splat(1.0); n_blocks];
        let a_hi64 = vec![f64x4::splat(1.0); n_blocks];
        let b_lo64 = vec![f64x4::splat(1.0); n_blocks];
        let b_hi64 = vec![f64x4::splat(1.0); n_blocks];
        let mut out_lo64 = vec![f64x4::splat(0.0); n_blocks];
        let mut out_hi64 = vec![f64x4::splat(0.0); n_blocks];

        group.bench_with_input(
            BenchmarkId::new("wide_f64x4x2_soa_72B", label),
            &n_blocks,
            |b, _| {
                b.iter(|| {
                    for i in 0..n_blocks {
                        out_b64[i] = VrcLine64::blade_mul_euclid_swar(a_b64[i], b_b64[i]);
                        out_lo64[i] = a_lo64[i] * b_lo64[i];
                        out_hi64[i] = a_hi64[i] * b_hi64[i];
                    }
                    black_box((&out_b64, &out_lo64, &out_hi64));
                })
            },
        );
    }

    group.finish();
}

criterion_group!(benches, bench_roofline_sweep);
criterion_main!(benches);
