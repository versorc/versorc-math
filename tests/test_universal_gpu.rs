use versorc_math::prelude::*;

#[test]
fn test_universal_probe_and_cpu_fallback_never_panic() {
    let devs = probe_compute_devices();
    let cpu = ComputeDeviceCapabilities::host_cpu();
    assert_eq!(cpu.backend, ComputeBackendKind::CpuFallback);
    assert_eq!(cpu.memory_tier, DeviceMemoryTier::HostCpuSimd);

    let ctx = UniversalComputeContext::init_auto();
    println!(
        "Discovered {} GPU devices; UniversalComputeContext selected {} ({})",
        devs.len(),
        ctx.backend(),
        ctx.capabilities().memory_tier
    );

    if cfg!(any(feature = "cuda", feature = "vulkan")) {
        for d in &devs {
            println!(
                " - [{}] #{} {} | tier={} | vram={:.2} GiB | fp64={} | {}",
                d.backend,
                d.device_index,
                d.device_name,
                d.memory_tier,
                (d.total_vram_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                d.supports_float64,
                d.api_version,
            );
        }
    } else {
        assert_eq!(ctx.backend(), ComputeBackendKind::CpuFallback);
        assert!(!ctx.is_gpu_active());
    }
}

#[cfg(feature = "cuda")]
#[test]
fn test_cuda_smart_memory_ptx_kernel_and_cublas_f64() {
    use versorc_math::gpu::universal::cuda::{
        is_cuda_driver_available, CudaComputeRuntime, CudaLaunchDims, Gemm, GemmConfig,
        PushKernelArg,
    };

    if !is_cuda_driver_available() {
        eprintln!("[SKIPPED] CUDA driver library unavailable on this host.");
        return;
    }

    let rt = CudaComputeRuntime::init(0).expect("CUDA runtime init failed on CUDA host");
    println!(
        "Active CUDA device: {} | tier={} | vram={:.2} GiB | fp64={}",
        rt.capabilities.device_name,
        rt.capabilities.memory_tier,
        (rt.capabilities.total_vram_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        rt.capabilities.supports_float64
    );
    assert!(rt.capabilities.total_vram_bytes > 0);
    assert!(rt.capabilities.supports_pinned_async);

    // 1. Minimal PTX f64 vector add kernel: out[i] = a[i] + b[i]
    let ptx_vec_add_f64 = r#"
.version 7.0
.target sm_50
.address_size 64

.visible .entry vec_add_f64(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_out,
    .param .u32 param_n
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<10>;
    .reg .f64 %fd<4>;

    ld.param.u64 %rd1, [param_a];
    ld.param.u64 %rd2, [param_b];
    ld.param.u64 %rd3, [param_out];
    ld.param.u32 %r1, [param_n];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.s32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra DONE;

    cvt.u64.u32 %rd4, %r5;
    shl.b64 %rd5, %rd4, 3;
    add.s64 %rd6, %rd1, %rd5;
    add.s64 %rd7, %rd2, %rd5;
    add.s64 %rd8, %rd3, %rd5;

    ld.global.f64 %fd1, [%rd6];
    ld.global.f64 %fd2, [%rd7];
    add.f64 %fd3, %fd1, %fd2;
    st.global.f64 [%rd8], %fd3;

DONE:
    ret;
}
"#;

    let n = 1024usize;
    let a_host: Vec<f64> = (0..n).map(|i| (i as f64) * 0.25 + 1.0).collect();
    let b_host: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.1).sin()).collect();

    let mut a_dev = rt.alloc_smart::<f64>(n).expect("alloc a");
    let mut b_dev = rt.alloc_smart::<f64>(n).expect("alloc b");
    let mut out_dev = rt.alloc_smart::<f64>(n).expect("alloc out");

    a_dev.upload(&rt.stream, &a_host).unwrap();
    b_dev.upload(&rt.stream, &b_host).unwrap();

    let func = rt
        .load_ptx_function("test_vec_add_f64", ptx_vec_add_f64, "vec_add_f64")
        .expect("PTX load function failed");
    let n_u32 = n as u32;
    rt.launch_with(&func, CudaLaunchDims::linear(n_u32, 256), true, |args| {
        CudaComputeRuntime::push_smart_arg(args, &mut a_dev);
        CudaComputeRuntime::push_smart_arg(args, &mut b_dev);
        CudaComputeRuntime::push_smart_arg(args, &mut out_dev);
        args.arg(&n_u32);
    })
    .expect("CUDA kernel launch failed");

    let mut out_host = vec![0.0f64; n];
    out_dev.download(&rt.stream, &mut out_host).unwrap();
    for i in 0..n {
        let diff = (out_host[i] - (a_host[i] + b_host[i])).abs();
        assert!(diff < 1e-14, "Mismatch at {i}: diff={diff}");
    }

    // 2. Unified managed memory roundtrip if supported by driver
    if rt.capabilities.supports_unified_memory {
        let mut u_buf = rt.alloc_unified_zero_copy::<f64>(8).unwrap();
        u_buf.as_mut_slice().unwrap()[0] = 42.5;
        assert!((u_buf.as_slice().unwrap()[0] - 42.5).abs() < 1e-15);
    }

    // 3. Double-precision cuBLAS DGEMM parity check if libcublas is present
    if let Ok(blas) = rt.create_blas() {
        let m = 4;
        // Column-major 4x4 A and B
        let a_mat = vec![
            1.0, 2.0, 3.0, 4.0, 0.5, 1.5, -1.0, 2.0, -2.0, 0.0, 1.0, 3.0, 4.0, -1.0, 2.0, 0.5,
        ];
        let b_mat = vec![
            2.0, -1.0, 0.0, 1.0, 1.0, 3.0, 2.0, -0.5, -1.0, 2.0, 1.0, 4.0, 0.5, 0.0, -3.0, 2.0,
        ];
        let a_g = rt.stream.clone_htod(&a_mat).unwrap();
        let b_g = rt.stream.clone_htod(&b_mat).unwrap();
        let mut c_g = rt.alloc_device_zeros::<f64>(m * m).unwrap();
        let cfg = GemmConfig {
            transa: versorc_math::gpu::universal::cuda::cublasOperation_t::CUBLAS_OP_N,
            transb: versorc_math::gpu::universal::cuda::cublasOperation_t::CUBLAS_OP_N,
            m: m as i32,
            n: m as i32,
            k: m as i32,
            alpha: 1.0,
            lda: m as i32,
            ldb: m as i32,
            beta: 0.0,
            ldc: m as i32,
        };
        unsafe { blas.gemm(cfg, &a_g, &b_g, &mut c_g) }.expect("cuBLAS DGEMM failed");
        let c_host = rt.stream.clone_dtoh(&c_g).unwrap();
        for col in 0..m {
            for row in 0..m {
                let mut cpu = 0.0;
                for k in 0..m {
                    cpu += a_mat[k * m + row] * b_mat[col * m + k];
                }
                assert!((c_host[col * m + row] - cpu).abs() < 1e-13);
            }
        }
    }
}

fn assert_contexts_match_all_14_kernels(
    ctx_a: &UniversalComputeContext,
    ctx_b: &UniversalComputeContext,
    label: &str,
) {
    let eps = 1e-4f32;

    // 1. PGA rigid motor transform (unnormalized input motor checks normalization too)
    let pts: Vec<[f32; 3]> = (0..137)
        .map(|i| {
            let t = i as f32 * 0.13;
            [t.sin() * 2.5, t.cos() * 1.7, (t * 0.7).sin() - 0.3]
        })
        .collect();
    let rot = PgaMotor::from_rotation(&[0.3, 0.7, -0.6], 1.15);
    let trans = PgaMotor::from_translation(1.2, -0.8, 0.4);
    let motor = trans.geometric_product(&rot);
    let scaled = PgaMotor {
        s: motor.s * 2.25,
        b23: motor.b23 * 2.25,
        b31: motor.b31 * 2.25,
        b12: motor.b12 * 2.25,
        d01: motor.d01 * 2.25,
        d02: motor.d02 * 2.25,
        d03: motor.d03 * 2.25,
        e0123: motor.e0123 * 2.25,
    };
    let pga_a = ctx_a.dispatch_pga_transform(&pts, &scaled).unwrap();
    let pga_b = ctx_b.dispatch_pga_transform(&pts, &scaled).unwrap();
    for (i, (pa, pb)) in pga_a.iter().zip(pga_b.iter()).enumerate() {
        for k in 0..3 {
            assert!(
                (pa[k] - pb[k]).abs() < eps,
                "[{label}] PGA mismatch at {i}[{k}]: {} vs {}",
                pa[k],
                pb[k]
            );
        }
    }

    // 2. VecAdd
    let va: Vec<f32> = (0..311).map(|i| (i as f32 * 0.17).sin()).collect();
    let vb: Vec<f32> = (0..311).map(|i| (i as f32 * 0.09).cos() * 3.0).collect();
    let vadd_a = ctx_a.dispatch_vec_add(&va, &vb).unwrap();
    let vadd_b = ctx_b.dispatch_vec_add(&va, &vb).unwrap();
    for i in 0..va.len() {
        assert!(
            (vadd_a[i] - vadd_b[i]).abs() < 1e-5,
            "[{label}] VecAdd mismatch at {i}"
        );
    }

    // 3. Cl3Batch (all 13 operators 0..=12, including unary with empty &[])
    let n_mv = 97usize;
    let a_mv: Vec<[f32; 8]> = (0..n_mv)
        .map(|i| {
            let f = i as f32;
            [
                (f * 0.1).sin(),
                (f * 0.2).cos(),
                (f * 0.3 + 0.5).sin(),
                (f * 0.15).cos() * 0.5,
                (f * 0.25 - 0.3).sin(),
                (f * 0.05).cos(),
                (f * 0.18 + 0.2).sin(),
                (f * 0.12).cos() * 0.3,
            ]
        })
        .collect();
    let b_mv: Vec<[f32; 8]> = (0..n_mv)
        .map(|i| {
            let f = i as f32;
            [
                (f * 0.14 + 0.3).cos(),
                (f * 0.22 - 0.1).sin(),
                (f * 0.08).cos(),
                (f * 0.31).sin() * 0.4,
                (f * 0.17 + 0.8).cos(),
                (f * 0.21).sin(),
                (f * 0.11 - 0.4).cos(),
                (f * 0.09).sin() * 0.2,
            ]
        })
        .collect();
    for op in 0..=12u32 {
        let b_in: &[[f32; 8]] = if (8..=12).contains(&op) { &[] } else { &b_mv };
        let ra = ctx_a.dispatch_cl3_batch(&a_mv, b_in, op).unwrap();
        let rb = ctx_b.dispatch_cl3_batch(&a_mv, b_in, op).unwrap();
        for i in 0..n_mv {
            for k in 0..8 {
                assert!(
                    (ra[i][k] - rb[i][k]).abs() < eps,
                    "[{label}] Cl3 op {op} mismatch at {i}[{k}]: {} vs {}",
                    ra[i][k],
                    rb[i][k]
                );
            }
        }
    }

    // 4. PoincareMobiusBatch (all 6 op_codes 0..=5)
    let n_poin = 89usize;
    let pu: Vec<[f32; 3]> = (0..n_poin)
        .map(|i| {
            let f = i as f32;
            [
                (f * 0.1).sin() * 0.4,
                (f * 0.2).cos() * 0.4,
                (f * 0.3).sin() * 0.4,
            ]
        })
        .collect();
    let pv: Vec<[f32; 3]> = (0..n_poin)
        .map(|i| {
            let f = i as f32;
            [
                (f * 0.15 + 0.2).cos() * 0.4,
                (f * 0.25 - 0.1).sin() * 0.4,
                (f * 0.05).cos() * 0.4,
            ]
        })
        .collect();
    for op in 0..=5u32 {
        let v_in: &[[f32; 3]] = if (2..=4).contains(&op) { &[] } else { &pv };
        let ra = ctx_a
            .dispatch_poincare_batch(&pu, v_in, op, [1.0, -0.5, 0.5], 2.0)
            .unwrap();
        let rb = ctx_b
            .dispatch_poincare_batch(&pu, v_in, op, [1.0, -0.5, 0.5], 2.0)
            .unwrap();
        for i in 0..n_poin {
            for k in 0..3 {
                assert!(
                    (ra[i][k] - rb[i][k]).abs() < eps,
                    "[{label}] Poincare op {op} mismatch at {i}[{k}]: {} vs {}",
                    ra[i][k],
                    rb[i][k]
                );
            }
        }
    }

    // 5. CGA transform (0=Inversion, 1=Dilation, 2=Translation)
    let cga_pcs = [
        CgaTransformPushConstants::spherical_inversion(0, [0.5, -0.25, 0.75], 2.5),
        CgaTransformPushConstants::dilation(0, 1.35),
        CgaTransformPushConstants::translation(0, [-1.2, 0.4, 2.1]),
    ];
    for (op_idx, pc) in cga_pcs.iter().enumerate() {
        let ca = ctx_a.dispatch_cga_transform(&pts, pc).unwrap();
        let cb = ctx_b.dispatch_cga_transform(&pts, pc).unwrap();
        for i in 0..pts.len() {
            for k in 0..3 {
                assert!(
                    (ca[i][k] - cb[i][k]).abs() < eps,
                    "[{label}] CGA op {op_idx} mismatch at {i}[{k}]: {} vs {}",
                    ca[i][k],
                    cb[i][k]
                );
            }
        }
    }

    // 6. RoPE (NeoX & LLaMA)
    let rope_init: Vec<f32> = (0..512).map(|i| (i as f32 * 0.05).sin()).collect();
    for &is_neox in &[true, false] {
        let mut ra = rope_init.clone();
        let mut rb = rope_init.clone();
        ctx_a
            .dispatch_rope(&mut ra, 19, 8, 64, 10000.0, is_neox)
            .unwrap();
        ctx_b
            .dispatch_rope(&mut rb, 19, 8, 64, 10000.0, is_neox)
            .unwrap();
        for i in 0..rope_init.len() {
            assert!(
                (ra[i] - rb[i]).abs() < eps,
                "[{label}] RoPE (neox={is_neox}) mismatch at {i}: {} vs {}",
                ra[i],
                rb[i]
            );
        }
    }

    // 7. RMSNorm (subgroup/warp reduction)
    let rx: Vec<f32> = (0..1027).map(|i| (i as f32 * 0.03).sin() * 1.7).collect();
    let rgamma: Vec<f32> = (0..1027)
        .map(|i| 1.0 + (i as f32 * 0.11).cos() * 0.25)
        .collect();
    let rma = ctx_a.dispatch_rmsnorm(&rx, &rgamma, 1e-5).unwrap();
    let rmb = ctx_b.dispatch_rmsnorm(&rx, &rgamma, 1e-5).unwrap();
    for i in 0..rx.len() {
        assert!(
            (rma[i] - rmb[i]).abs() < eps,
            "[{label}] RMSNorm mismatch at {i}: {} vs {}",
            rma[i],
            rmb[i]
        );
    }

    // 8. SiLU-Mul (SwiGLU fusion)
    let gate: Vec<f32> = (0..1027).map(|i| (i as f32 * 0.02).sin() * 2.5).collect();
    let up: Vec<f32> = (0..1027).map(|i| (i as f32 * 0.07).cos() * 1.5).collect();
    let sa = ctx_a.dispatch_silu_mul(&gate, &up).unwrap();
    let sb = ctx_b.dispatch_silu_mul(&gate, &up).unwrap();
    for i in 0..gate.len() {
        assert!(
            (sa[i] - sb[i]).abs() < 1e-5,
            "[{label}] SiLU-Mul mismatch at {i}: {} vs {}",
            sa[i],
            sb[i]
        );
    }

    // 9. Cl(2,0) batch (all 5 op_codes 0..=4)
    let n_cl2 = 97usize;
    let cl2_a: Vec<[f32; 4]> = (0..n_cl2)
        .map(|i| {
            let f = i as f32;
            [
                1.5 + (f * 0.1).sin(),
                (f * 0.2).cos(),
                (f * 0.3).sin(),
                (f * 0.17).cos() * 0.5,
            ]
        })
        .collect();
    let cl2_b: Vec<[f32; 4]> = (0..n_cl2)
        .map(|i| {
            let f = i as f32;
            [
                (f * 0.13).cos(),
                (f * 0.21).sin(),
                (f * 0.09).cos(),
                (f * 0.19).sin(),
            ]
        })
        .collect();
    for op in 0..=4u32 {
        let b_in: &[[f32; 4]] = if op >= 2 { &[] } else { &cl2_b };
        let ra = ctx_a.dispatch_cl2_batch(&cl2_a, b_in, op).unwrap();
        let rb = ctx_b.dispatch_cl2_batch(&cl2_a, b_in, op).unwrap();
        for i in 0..n_cl2 {
            for k in 0..4 {
                let tol = if op == 4 {
                    // Near-null Cl(2,0) inverses amplify 1-ULP f32 rounding in denom by 1/|denom| (~100x here).
                    eps.max(1e-5 * ra[i][k].abs().max(rb[i][k].abs()))
                } else {
                    eps
                };
                assert!(
                    (ra[i][k] - rb[i][k]).abs() < tol,
                    "[{label}] Cl2 op {op} mismatch at {i}[{k}]: {} vs {} (tol={tol})",
                    ra[i][k],
                    rb[i][k]
                );
            }
        }
    }

    // 10. Quaternion & DualQuaternion batch (op_codes 0..=2)
    let n_q = 73usize;
    let qa: Vec<[f32; 4]> = (0..n_q)
        .map(|i| {
            let f = i as f32;
            [(f * 0.11).sin(), (f * 0.23).cos(), (f * 0.31).sin(), 0.25]
        })
        .collect();
    let qb4: Vec<f32> = (0..n_q)
        .flat_map(|i| {
            let ang = (i as f32) * 0.07;
            let (s, c) = (0.5 * ang).sin_cos();
            [c, 0.0, s * 0.6, s * 0.8]
        })
        .collect();
    let qb8: Vec<f32> = (0..n_q)
        .flat_map(|i| {
            let ang = (i as f32) * 0.07;
            let (s, c) = (0.5 * ang).sin_cos();
            let q = [c, 0.0, s * 0.6, s * 0.8];
            let d = [0.1, -0.2, 0.3, -0.15];
            [q[0], q[1], q[2], q[3], d[0], d[1], d[2], d[3]]
        })
        .collect();
    for op in 0..=2u32 {
        let b_in = if op == 2 { &qb8[..] } else { &qb4[..] };
        let ra = ctx_a.dispatch_quat_batch(&qa, b_in, op).unwrap();
        let rb = ctx_b.dispatch_quat_batch(&qa, b_in, op).unwrap();
        for i in 0..n_q {
            for k in 0..4 {
                assert!(
                    (ra[i][k] - rb[i][k]).abs() < eps,
                    "[{label}] Quat op {op} mismatch at {i}[{k}]: {} vs {}",
                    ra[i][k],
                    rb[i][k]
                );
            }
        }
    }

    // 11. STA Cl(1,3) batch (op_codes 0=interval_sq, 1=bilinear_covariants)
    let n_sta = 65usize;
    let sta_in: Vec<[f32; 8]> = (0..n_sta)
        .map(|i| {
            let f = i as f32;
            [
                1.0 + (f * 0.09).sin(),
                (f * 0.14).cos() * 0.7,
                (f * 0.17).sin() * 0.6,
                (f * 0.21).cos() * 0.5,
                (f * 0.25).sin() * 0.3,
                (f * 0.29).cos() * 0.3,
                (f * 0.33).sin() * 0.3,
                (f * 0.37).cos() * 0.4,
            ]
        })
        .collect();
    for op in 0..=1u32 {
        let ra = ctx_a.dispatch_sta_batch(&sta_in, op).unwrap();
        let rb = ctx_b.dispatch_sta_batch(&sta_in, op).unwrap();
        for i in 0..n_sta {
            for k in 0..8 {
                assert!(
                    (ra[i][k] - rb[i][k]).abs() < eps,
                    "[{label}] STA op {op} mismatch at {i}[{k}]: {} vs {}",
                    ra[i][k],
                    rb[i][k]
                );
            }
        }
    }

    // 12. Quantization / Lattice / FWHT8 batch (op_codes 0=E8, 1=D8, 2=FWHT8)
    let n_ql = 81usize;
    let ql_in: Vec<[f32; 8]> = (0..n_ql)
        .map(|i| {
            let f = i as f32;
            [
                (f * 0.13).sin() * 2.3,
                (f * 0.19).cos() * 1.9,
                (f * 0.23).sin() * 1.7,
                (f * 0.29).cos() * 2.1,
                (f * 0.31).sin() * 1.4,
                (f * 0.37).cos() * 2.6,
                (f * 0.41).sin() * 1.8,
                (f * 0.43).cos() * 2.2,
            ]
        })
        .collect();
    for op in 0..=2u32 {
        let ra = ctx_a.dispatch_quant_lattice_batch(&ql_in, op).unwrap();
        let rb = ctx_b.dispatch_quant_lattice_batch(&ql_in, op).unwrap();
        for i in 0..n_ql {
            for k in 0..8 {
                assert!(
                    (ra[i][k] - rb[i][k]).abs() < eps,
                    "[{label}] QuantLattice op {op} mismatch at {i}[{k}]: {} vs {}",
                    ra[i][k],
                    rb[i][k]
                );
            }
        }
    }

    // 13. ManifoldGridBatch (op_codes 0=K/H, 1=pullback, 2=spectral conditioning, NaN-aware)
    let (mg_r, mg_c, mg_d) = (9usize, 11usize, 3usize);
    let mut mg_scalar: Vec<f32> = Vec::with_capacity(mg_r * mg_c);
    for r in 0..mg_r {
        for c in 0..mg_c {
            let x = r as f32 - 4.0;
            let y = c as f32 - 5.0;
            mg_scalar.push(0.25 * x * x - 0.15 * x * y + 0.35 * y * y);
        }
    }
    mg_scalar[0] = f32::NAN;
    mg_scalar[4 * mg_c + 5] = f32::NAN; // interior NaN tests mask handling
    let ka = ctx_a
        .dispatch_manifold_grid_batch(&mg_scalar, mg_r, mg_c, 1, 0, 1.0, 0.5)
        .unwrap();
    let kb = ctx_b
        .dispatch_manifold_grid_batch(&mg_scalar, mg_r, mg_c, 1, 0, 1.0, 0.5)
        .unwrap();
    for i in 0..ka.len() {
        for k in 0..4 {
            let (va, vb) = (ka[i][k], kb[i][k]);
            assert_eq!(
                va.is_nan(),
                vb.is_nan(),
                "[{label}] ManifoldGrid op 0 NaN mismatch at {i}[{k}]: {va} vs {vb}"
            );
            if va.is_finite() && vb.is_finite() {
                assert!(
                    (va - vb).abs() < eps,
                    "[{label}] ManifoldGrid op 0 mismatch at {i}[{k}]: {va} vs {vb}"
                );
            }
        }
    }
    let mut mg_desc: Vec<f32> = Vec::with_capacity(mg_r * mg_c * mg_d);
    for r in 0..mg_r {
        for c in 0..mg_c {
            let rf = r as f32;
            let cf = c as f32;
            mg_desc.push(rf * 0.7 + (cf * 0.2).sin());
            mg_desc.push(cf * 1.1 + (rf * 0.3).cos());
            mg_desc.push(0.3 * rf * cf);
        }
    }
    mg_desc[0] = f32::NAN;
    for op in 1..=2u32 {
        let ra = ctx_a
            .dispatch_manifold_grid_batch(&mg_desc, mg_r, mg_c, mg_d, op, 1.0, 1.0)
            .unwrap();
        let rb = ctx_b
            .dispatch_manifold_grid_batch(&mg_desc, mg_r, mg_c, mg_d, op, 1.0, 1.0)
            .unwrap();
        for i in 0..ra.len() {
            for k in 0..4 {
                let (va, vb) = (ra[i][k], rb[i][k]);
                assert_eq!(
                    va.is_nan(),
                    vb.is_nan(),
                    "[{label}] ManifoldGrid op {op} NaN mismatch at {i}[{k}]: {va} vs {vb}"
                );
                assert_eq!(va.is_infinite(), vb.is_infinite());
                if va.is_finite() && vb.is_finite() {
                    let tol = eps.max(1e-4 * va.abs().max(vb.abs()));
                    assert!(
                        (va - vb).abs() < tol,
                        "[{label}] ManifoldGrid op {op} mismatch at {i}[{k}]: {va} vs {vb}"
                    );
                }
            }
        }
    }

    // 14. StatLatentBatch (0=Gaussian Fisher-Rao, 1=Cauchy Fisher-Rao, 2=Pairwise L2)
    let n_p = 77usize;
    let mut pa: Vec<f32> = Vec::with_capacity(n_p * 2);
    let mut pb: Vec<f32> = Vec::with_capacity(n_p * 2);
    for i in 0..n_p {
        let f = i as f32;
        pa.push((f * 0.13).sin() * 2.0);
        pa.push(0.2 + (f * 0.07).cos().abs() * 1.8);
        pb.push((f * 0.19 + 0.4).cos() * 2.5);
        pb.push(0.3 + (f * 0.11).sin().abs() * 1.5);
    }
    pa[1] = 0.0; // invalid sigma -> must yield NaN on all backends
    for op in 0..=1u32 {
        let ra = ctx_a
            .dispatch_stat_latent_batch(&pa, &pb, n_p, n_p, 2, op)
            .unwrap();
        let rb = ctx_b
            .dispatch_stat_latent_batch(&pa, &pb, n_p, n_p, 2, op)
            .unwrap();
        for i in 0..n_p {
            assert_eq!(ra[i].is_nan(), rb[i].is_nan());
            if ra[i].is_finite() && rb[i].is_finite() {
                assert!(
                    (ra[i] - rb[i]).abs() < eps,
                    "[{label}] StatLatent op {op} mismatch at {i}: {} vs {}",
                    ra[i],
                    rb[i]
                );
            }
        }
    }
    let (na, nb, dim_pw) = (19usize, 23usize, 17usize);
    let xa: Vec<f32> = (0..na * dim_pw).map(|i| (i as f32 * 0.17).sin()).collect();
    let xb: Vec<f32> = (0..nb * dim_pw)
        .map(|i| (i as f32 * 0.11 + 0.3).cos())
        .collect();
    let da = ctx_a
        .dispatch_stat_latent_batch(&xa, &xb, na, nb, dim_pw, 2)
        .unwrap();
    let db = ctx_b
        .dispatch_stat_latent_batch(&xa, &xb, na, nb, dim_pw, 2)
        .unwrap();
    for i in 0..da.len() {
        assert!(
            (da[i] - db[i]).abs() < eps,
            "[{label}] StatLatent pairwise L2 mismatch at {i}: {} vs {}",
            da[i],
            db[i]
        );
    }
}

#[test]
fn test_universal_cpu_fallback_dispatches_all_14_kernels() {
    let cpu_ctx = UniversalComputeContext::CpuFallback(ComputeDeviceCapabilities::host_cpu());
    assert_eq!(cpu_ctx.backend(), ComputeBackendKind::CpuFallback);
    assert_contexts_match_all_14_kernels(&cpu_ctx, &cpu_ctx, "CPU self-check");
}

#[cfg(feature = "cuda")]
#[test]
fn test_cuda_slang_aot_all_14_kernels_and_nvrtc_fallback() {
    use versorc_math::gpu::universal::cuda::{
        is_cuda_driver_available, is_nvrtc_available, SlangKernelId,
    };

    if !is_cuda_driver_available() {
        eprintln!("[SKIPPED] CUDA driver unavailable.");
        return;
    }

    let cpu_ctx = UniversalComputeContext::CpuFallback(ComputeDeviceCapabilities::host_cpu());
    let cuda_ctx = UniversalComputeContext::init_cuda(0).expect("CUDA init failed");
    assert_contexts_match_all_14_kernels(&cpu_ctx, &cuda_ctx, "CPU vs CUDA Slang AOT");

    let UniversalComputeContext::Cuda(rt) = &cuda_ctx else {
        unreachable!()
    };

    // Verify persistent VRAM SmartCudaBuffer device pipeline: silu_mul -> vec_add with zero host copy in between
    let n = 515usize;
    let gate_h: Vec<f32> = (0..n).map(|i| (i as f32 * 0.05).sin() * 2.0).collect();
    let up_h: Vec<f32> = (0..n).map(|i| (i as f32 * 0.09).cos() * 1.5).collect();
    let add_h: Vec<f32> = (0..n).map(|i| (i as f32 * 0.13).sin()).collect();

    let mut gate_dev = rt.alloc_smart::<f32>(n).unwrap();
    let mut up_dev = rt.alloc_smart::<f32>(n).unwrap();
    let mut add_dev = rt.alloc_smart::<f32>(n).unwrap();
    let mut out_dev = rt.alloc_smart::<f32>(n).unwrap();
    gate_dev.upload(&rt.stream, &gate_h).unwrap();
    up_dev.upload(&rt.stream, &up_h).unwrap();
    add_dev.upload(&rt.stream, &add_h).unwrap();

    rt.dispatch_silu_mul_device(&gate_dev, &up_dev, &mut out_dev, n as u32, false)
        .unwrap();
    rt.dispatch_vec_add_device(&add_dev, &mut out_dev, n as u32, true)
        .unwrap();

    let mut out_gpu = vec![0.0f32; n];
    out_dev.download(&rt.stream, &mut out_gpu).unwrap();
    for i in 0..n {
        let silu = gate_h[i] / (1.0 + (-gate_h[i]).exp());
        let expected = silu * up_h[i] + add_h[i];
        assert!((out_gpu[i] - expected).abs() < 1e-5);
    }

    // Verify NVRTC fallback path compiles all 15 Slang CUDA bodies cleanly if libnvrtc is present
    if is_nvrtc_available() {
        for kernel in [
            SlangKernelId::PgaTransform,
            SlangKernelId::VecAdd,
            SlangKernelId::Cl3Batch,
            SlangKernelId::PoincareBatch,
            SlangKernelId::CgaTransform,
            SlangKernelId::Rope,
            SlangKernelId::RmsNorm,
            SlangKernelId::SiluMul,
            SlangKernelId::Cl2Batch,
            SlangKernelId::QuatBatch,
            SlangKernelId::StaBatch,
            SlangKernelId::QuantLatticeBatch,
            SlangKernelId::ManifoldGridBatch,
            SlangKernelId::StatLatentBatch,
            SlangKernelId::SpectralAlignBatch,
        ] {
            rt.compile_slang_rtc_kernel(kernel)
                .unwrap_or_else(|e| panic!("NVRTC fallback failed for {:?}: {}", kernel, e));
        }
        println!("NVRTC fallback compiled all 15 Slang CUDA kernels cleanly.");
    } else {
        println!(
            "[INFO] libnvrtc not in default loader search path; skipping NVRTC fallback compile."
        );
    }
}

#[cfg(feature = "gpu-universal")]
#[test]
fn test_universal_dual_parity_cpu_vulkan_cuda_all_14_kernels() {
    use versorc_math::gpu::universal::cuda::is_cuda_driver_available;

    let cpu_ctx = UniversalComputeContext::CpuFallback(ComputeDeviceCapabilities::host_cpu());
    let vk_ctx = UniversalComputeContext::init_vulkan().expect("Vulkan init failed");
    assert_contexts_match_all_14_kernels(&cpu_ctx, &vk_ctx, "CPU vs Vulkan Slang AOT");

    if is_cuda_driver_available() {
        let cuda_ctx = UniversalComputeContext::init_cuda(0).expect("CUDA init failed");
        assert_contexts_match_all_14_kernels(&vk_ctx, &cuda_ctx, "Vulkan .spv vs CUDA .ptx");
    }
}
