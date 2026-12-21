// ============================================================================
// VERSORC-MATH: UNIVERSAL GPU / CPU-SIMD HARDENED AUDIT SUITE (RUST MIRROR)
// License: Apache-2.0
//
// Covers all 12 Slang AOT kernels across CPU-SIMD, Vulkan (.spv), CUDA (.ptx),
// live NVRTC-vs-AOT PTX launch parity, SmartCudaBuffer persistent VRAM soak
// checks with cuMemGetInfo delta reporting, unnormalized PgaMotor scaling,
// deterministic seeded fuzzing (ChaCha8Rng), and input validation contracts.
// ============================================================================

use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};

use crate::gpu::shaders::CgaTransformPushConstants;
use crate::gpu::universal::{ComputeDeviceCapabilities, UniversalComputeContext};
use crate::pga::PgaMotor;

#[derive(Debug, Clone)]
pub struct GpuAuditConfig {
    pub seed: u64,
    pub n_random: usize,
    pub soak_iters: usize,
    pub run_nvrtc_parity: bool,
    pub run_vram_soak: bool,
    pub abs_tol: f32,
    pub rel_tol: f32,
}

impl Default for GpuAuditConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            n_random: 67,
            soak_iters: 256,
            run_nvrtc_parity: true,
            run_vram_soak: true,
            abs_tol: 1e-4,
            rel_tol: 1e-5,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GpuAuditCheck {
    pub suite: String,
    pub kernel: String,
    pub backend: String,
    pub passed: bool,
    pub max_abs: f32,
    pub max_rel: f32,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct GpuAuditSummary {
    pub checks: Vec<GpuAuditCheck>,
    pub skipped: Vec<String>,
    pub vram_delta_bytes: Option<isize>,
    pub nvrtc_kernels_launched: usize,
}

impl GpuAuditSummary {
    pub fn passed(&self) -> bool {
        self.checks.iter().all(|c| c.passed)
    }

    pub fn passed_count(&self) -> usize {
        self.checks.iter().filter(|c| c.passed).count()
    }

    pub fn failed_count(&self) -> usize {
        self.checks.iter().filter(|c| !c.passed).count()
    }
}

fn rand_f32(rng: &mut ChaCha8Rng, lo: f32, hi: f32) -> f32 {
    let u = (rng.next_u32() as f64) / (u32::MAX as f64);
    lo + (hi - lo) * (u as f32)
}

fn err_stats(
    actual: &[f32],
    expected: &[f32],
    abs_tol: f32,
    rel_tol: f32,
) -> (bool, f32, f32, String) {
    if actual.len() != expected.len() {
        return (
            false,
            f32::INFINITY,
            f32::INFINITY,
            format!("length mismatch: {} vs {}", actual.len(), expected.len()),
        );
    }
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut ok = true;
    let mut detail = String::new();
    for (i, (&a, &b)) in actual.iter().zip(expected.iter()).enumerate() {
        if !a.is_finite() || !b.is_finite() {
            return (
                false,
                f32::INFINITY,
                f32::INFINITY,
                format!("non-finite at [{i}]: {a} vs {b}"),
            );
        }
        let d = (a - b).abs();
        let scale = a.abs().max(b.abs()).max(1.0);
        let r = d / scale;
        if d > max_abs {
            max_abs = d;
        }
        if r > max_rel {
            max_rel = r;
        }
        let lim = abs_tol.max(rel_tol * a.abs().max(b.abs()));
        if ok && d > lim {
            ok = false;
            detail = format!("at [{i}]: {a} vs {b} (lim={lim:.2e})");
        }
    }
    (ok, max_abs, max_rel, detail)
}

#[allow(clippy::too_many_arguments)]
fn push_slice_check(
    checks: &mut Vec<GpuAuditCheck>,
    suite: &str,
    kernel: &str,
    backend: &str,
    actual: &[f32],
    expected: &[f32],
    abs_tol: f32,
    rel_tol: f32,
) {
    let (passed, max_abs, max_rel, detail) = err_stats(actual, expected, abs_tol, rel_tol);
    checks.push(GpuAuditCheck {
        suite: suite.to_string(),
        kernel: kernel.to_string(),
        backend: backend.to_string(),
        passed,
        max_abs,
        max_rel,
        detail,
    });
}

fn flatten_2(v: &[[f32; 2]]) -> Vec<f32> {
    v.iter().flat_map(|x| x.iter().copied()).collect()
}

fn flatten_3(v: &[[f32; 3]]) -> Vec<f32> {
    v.iter().flat_map(|x| x.iter().copied()).collect()
}

fn flatten_4(v: &[[f32; 4]]) -> Vec<f32> {
    v.iter().flat_map(|x| x.iter().copied()).collect()
}

fn flatten_8(v: &[[f32; 8]]) -> Vec<f32> {
    v.iter().flat_map(|x| x.iter().copied()).collect()
}

struct FuzzFixtures {
    va: Vec<f32>,
    vb: Vec<f32>,
    pts3: Vec<[f32; 3]>,
    motor_scaled: PgaMotor,
    motor_unit: PgaMotor,
    cga_inv: CgaTransformPushConstants,
    rope_in: Vec<f32>,
    rmsnorm_x: Vec<f32>,
    rmsnorm_g: Vec<f32>,
    cl3_a: Vec<[f32; 8]>,
    cl3_b: Vec<[f32; 8]>,
    cl2_a: Vec<[f32; 4]>,
    cl2_b: Vec<[f32; 4]>,
    quat_a: Vec<[f32; 4]>,
    quat_b4: Vec<f32>,
    quat_b8: Vec<f32>,
    poin_u: Vec<[f32; 3]>,
    poin_v: Vec<[f32; 3]>,
    sta_in: Vec<[f32; 8]>,
    ql_in: Vec<[f32; 8]>,
}

impl FuzzFixtures {
    fn generate(seed: u64, n: usize) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let n_eff = n.max(17);
        let va: Vec<f32> = (0..n_eff).map(|_| rand_f32(&mut rng, -5.0, 5.0)).collect();
        let vb: Vec<f32> = (0..n_eff).map(|_| rand_f32(&mut rng, -5.0, 5.0)).collect();
        let pts3: Vec<[f32; 3]> = (0..n_eff)
            .map(|_| {
                [
                    rand_f32(&mut rng, -3.0, 3.0),
                    rand_f32(&mut rng, -3.0, 3.0),
                    rand_f32(&mut rng, -3.0, 3.0),
                ]
            })
            .collect();
        let rot = PgaMotor::from_rotation(&[0.3, 0.7, -0.6], 1.15);
        let trans = PgaMotor::from_translation(1.2, -0.8, 0.4);
        let motor_unit = trans.geometric_product(&rot);
        let motor_scaled = PgaMotor {
            s: motor_unit.s * 2.25,
            b23: motor_unit.b23 * 2.25,
            b31: motor_unit.b31 * 2.25,
            b12: motor_unit.b12 * 2.25,
            d01: motor_unit.d01 * 2.25,
            d02: motor_unit.d02 * 2.25,
            d03: motor_unit.d03 * 2.25,
            e0123: motor_unit.e0123 * 2.25,
        };
        let cga_inv =
            CgaTransformPushConstants::spherical_inversion(n_eff as u32, [0.5, -0.25, 0.75], 2.5);
        let rope_in: Vec<f32> = (0..512).map(|_| rand_f32(&mut rng, -2.0, 2.0)).collect();
        let rmsnorm_x: Vec<f32> = (0..257).map(|_| rand_f32(&mut rng, -3.0, 3.0)).collect();
        let rmsnorm_g: Vec<f32> = (0..257).map(|_| rand_f32(&mut rng, 0.5, 1.5)).collect();
        let cl3_a: Vec<[f32; 8]> = (0..n_eff)
            .map(|_| std::array::from_fn(|_| rand_f32(&mut rng, -1.5, 1.5)))
            .collect();
        let cl3_b: Vec<[f32; 8]> = (0..n_eff)
            .map(|_| std::array::from_fn(|_| rand_f32(&mut rng, -1.5, 1.5)))
            .collect();
        // Keep Cl(2,0) fuzz samples well-conditioned for op=4 while still spanning all signs.
        let cl2_a: Vec<[f32; 4]> = (0..n_eff)
            .map(|_| {
                let s = if rng.next_u32() & 1 == 0 { 2.0 } else { -2.0 };
                [
                    s + rand_f32(&mut rng, -0.5, 0.5),
                    rand_f32(&mut rng, -0.6, 0.6),
                    rand_f32(&mut rng, -0.6, 0.6),
                    rand_f32(&mut rng, -0.6, 0.6),
                ]
            })
            .collect();
        let cl2_b: Vec<[f32; 4]> = (0..n_eff)
            .map(|_| std::array::from_fn(|_| rand_f32(&mut rng, -1.5, 1.5)))
            .collect();
        let quat_a: Vec<[f32; 4]> = (0..n_eff)
            .map(|_| std::array::from_fn(|_| rand_f32(&mut rng, -1.5, 1.5)))
            .collect();
        let quat_b4: Vec<f32> = (0..n_eff)
            .flat_map(|_| {
                let v = [
                    rand_f32(&mut rng, -1.0, 1.0),
                    rand_f32(&mut rng, -1.0, 1.0),
                    rand_f32(&mut rng, -1.0, 1.0),
                    rand_f32(&mut rng, -1.0, 1.0),
                ];
                let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3])
                    .sqrt()
                    .max(1e-6);
                [v[0] / norm, v[1] / norm, v[2] / norm, v[3] / norm]
            })
            .collect();
        let quat_b8: Vec<f32> = (0..n_eff)
            .flat_map(|i| {
                let r = &quat_b4[i * 4..(i + 1) * 4];
                [
                    r[0] * 1.5,
                    r[1] * 1.5,
                    r[2] * 1.5,
                    r[3] * 1.5,
                    rand_f32(&mut rng, -0.8, 0.8),
                    rand_f32(&mut rng, -0.8, 0.8),
                    rand_f32(&mut rng, -0.8, 0.8),
                    rand_f32(&mut rng, -0.8, 0.8),
                ]
            })
            .collect();
        let poin_u: Vec<[f32; 3]> = (0..n_eff)
            .map(|_| {
                [
                    rand_f32(&mut rng, -0.45, 0.45),
                    rand_f32(&mut rng, -0.45, 0.45),
                    rand_f32(&mut rng, -0.45, 0.45),
                ]
            })
            .collect();
        let poin_v: Vec<[f32; 3]> = (0..n_eff)
            .map(|_| {
                [
                    rand_f32(&mut rng, -0.45, 0.45),
                    rand_f32(&mut rng, -0.45, 0.45),
                    rand_f32(&mut rng, -0.45, 0.45),
                ]
            })
            .collect();
        let sta_in: Vec<[f32; 8]> = (0..n_eff)
            .map(|_| std::array::from_fn(|_| rand_f32(&mut rng, -2.0, 2.0)))
            .collect();
        let ql_in: Vec<[f32; 8]> = (0..n_eff)
            .map(|_| std::array::from_fn(|_| rand_f32(&mut rng, -3.0, 3.0)))
            .collect();

        Self {
            va,
            vb,
            pts3,
            motor_scaled,
            motor_unit,
            cga_inv,
            rope_in,
            rmsnorm_x,
            rmsnorm_g,
            cl3_a,
            cl3_b,
            cl2_a,
            cl2_b,
            quat_a,
            quat_b4,
            quat_b8,
            poin_u,
            poin_v,
            sta_in,
            ql_in,
        }
    }
}

fn audit_backend_against_cpu(
    cpu: &UniversalComputeContext,
    target: &UniversalComputeContext,
    backend_name: &str,
    fx: &FuzzFixtures,
    cfg: &GpuAuditConfig,
    checks: &mut Vec<GpuAuditCheck>,
) {
    // 1. PGA unnormalized vs unit scaling invariance + cross-backend parity
    let pga_unit = cpu
        .dispatch_pga_transform(&fx.pts3, &fx.motor_unit)
        .unwrap();
    let pga_scaled = target
        .dispatch_pga_transform(&fx.pts3, &fx.motor_scaled)
        .unwrap();
    push_slice_check(
        checks,
        "fuzz_parity",
        "pga_transform_unnormalized",
        backend_name,
        &flatten_3(&pga_scaled),
        &flatten_3(&pga_unit),
        cfg.abs_tol,
        cfg.rel_tol,
    );

    // 2. VecAdd
    let va_ref = cpu.dispatch_vec_add(&fx.va, &fx.vb).unwrap();
    let va_act = target.dispatch_vec_add(&fx.va, &fx.vb).unwrap();
    push_slice_check(
        checks,
        "fuzz_parity",
        "vec_add",
        backend_name,
        &va_act,
        &va_ref,
        cfg.abs_tol,
        cfg.rel_tol,
    );

    // 3. SiLU-Mul
    let sm_ref = cpu.dispatch_silu_mul(&fx.va, &fx.vb).unwrap();
    let sm_act = target.dispatch_silu_mul(&fx.va, &fx.vb).unwrap();
    push_slice_check(
        checks,
        "fuzz_parity",
        "silu_mul",
        backend_name,
        &sm_act,
        &sm_ref,
        cfg.abs_tol,
        cfg.rel_tol,
    );

    // 4. RMSNorm
    let rm_ref = cpu
        .dispatch_rmsnorm(&fx.rmsnorm_x, &fx.rmsnorm_g, 1e-5)
        .unwrap();
    let rm_act = target
        .dispatch_rmsnorm(&fx.rmsnorm_x, &fx.rmsnorm_g, 1e-5)
        .unwrap();
    push_slice_check(
        checks,
        "fuzz_parity",
        "rmsnorm",
        backend_name,
        &rm_act,
        &rm_ref,
        cfg.abs_tol,
        cfg.rel_tol,
    );

    // 5. RoPE (both layouts)
    for &neox in &[true, false] {
        let mut r_ref = fx.rope_in.clone();
        let mut r_act = fx.rope_in.clone();
        cpu.dispatch_rope(&mut r_ref, 29, 8, 64, 10000.0, neox)
            .unwrap();
        target
            .dispatch_rope(&mut r_act, 29, 8, 64, 10000.0, neox)
            .unwrap();
        push_slice_check(
            checks,
            "fuzz_parity",
            if neox {
                "rope_neox"
            } else {
                "rope_interleaved"
            },
            backend_name,
            &r_act,
            &r_ref,
            cfg.abs_tol,
            cfg.rel_tol,
        );
    }

    // 6. CGA spherical inversion
    let cg_ref = cpu.dispatch_cga_transform(&fx.pts3, &fx.cga_inv).unwrap();
    let cg_act = target
        .dispatch_cga_transform(&fx.pts3, &fx.cga_inv)
        .unwrap();
    push_slice_check(
        checks,
        "fuzz_parity",
        "cga_transform",
        backend_name,
        &flatten_3(&cg_act),
        &flatten_3(&cg_ref),
        cfg.abs_tol,
        cfg.rel_tol,
    );

    // 7. Cl(3,0) ops 0..=12
    for op in 0..=12u32 {
        let b_in: &[[f32; 8]] = if op >= 8 { &[] } else { &fx.cl3_b };
        let ref_v = cpu.dispatch_cl3_batch(&fx.cl3_a, b_in, op).unwrap();
        let act_v = target.dispatch_cl3_batch(&fx.cl3_a, b_in, op).unwrap();
        push_slice_check(
            checks,
            "fuzz_parity",
            &format!("cl3_op{op}"),
            backend_name,
            &flatten_8(&act_v),
            &flatten_8(&ref_v),
            cfg.abs_tol,
            cfg.rel_tol,
        );
    }

    // 8. Poincare ops 0..=5
    for op in 0..=5u32 {
        let v_in: &[[f32; 3]] = if (2..=4).contains(&op) {
            &[]
        } else {
            &fx.poin_v
        };
        let ref_v = cpu
            .dispatch_poincare_batch(&fx.poin_u, v_in, op, [0.1, -0.2, 0.3], 1.5)
            .unwrap();
        let act_v = target
            .dispatch_poincare_batch(&fx.poin_u, v_in, op, [0.1, -0.2, 0.3], 1.5)
            .unwrap();
        push_slice_check(
            checks,
            "fuzz_parity",
            &format!("poincare_op{op}"),
            backend_name,
            &flatten_3(&act_v),
            &flatten_3(&ref_v),
            cfg.abs_tol,
            cfg.rel_tol,
        );
    }

    // 9. Cl(2,0) ops 0..=4
    for op in 0..=4u32 {
        let b_in: &[[f32; 4]] = if op >= 2 { &[] } else { &fx.cl2_b };
        let ref_v = cpu.dispatch_cl2_batch(&fx.cl2_a, b_in, op).unwrap();
        let act_v = target.dispatch_cl2_batch(&fx.cl2_a, b_in, op).unwrap();
        push_slice_check(
            checks,
            "fuzz_parity",
            &format!("cl2_op{op}"),
            backend_name,
            &flatten_4(&act_v),
            &flatten_4(&ref_v),
            cfg.abs_tol,
            cfg.rel_tol,
        );
    }

    // 10. Quaternion & DualQuaternion ops 0..=2
    for op in 0..=2u32 {
        let b_in = if op == 2 {
            &fx.quat_b8[..]
        } else {
            &fx.quat_b4[..]
        };
        let ref_v = cpu.dispatch_quat_batch(&fx.quat_a, b_in, op).unwrap();
        let act_v = target.dispatch_quat_batch(&fx.quat_a, b_in, op).unwrap();
        push_slice_check(
            checks,
            "fuzz_parity",
            &format!("quat_op{op}"),
            backend_name,
            &flatten_4(&act_v),
            &flatten_4(&ref_v),
            cfg.abs_tol,
            cfg.rel_tol,
        );
    }

    // 11. STA Cl(1,3) ops 0..=1
    for op in 0..=1u32 {
        let ref_v = cpu.dispatch_sta_batch(&fx.sta_in, op).unwrap();
        let act_v = target.dispatch_sta_batch(&fx.sta_in, op).unwrap();
        push_slice_check(
            checks,
            "fuzz_parity",
            &format!("sta_op{op}"),
            backend_name,
            &flatten_8(&act_v),
            &flatten_8(&ref_v),
            cfg.abs_tol,
            cfg.rel_tol,
        );
    }

    // 12. Quantization / Lattice / FWHT8 ops 0..=2
    for op in 0..=2u32 {
        let ref_v = cpu.dispatch_quant_lattice_batch(&fx.ql_in, op).unwrap();
        let act_v = target.dispatch_quant_lattice_batch(&fx.ql_in, op).unwrap();
        push_slice_check(
            checks,
            "fuzz_parity",
            &format!("quant_lattice_op{op}"),
            backend_name,
            &flatten_8(&act_v),
            &flatten_8(&ref_v),
            cfg.abs_tol,
            cfg.rel_tol,
        );
    }

    // Contract check: out-of-range op_code and shape mismatch must return Err, never panic.
    let bad_op = target.dispatch_cl2_batch(&fx.cl2_a, &[], 99);
    let bad_shape = target.dispatch_vec_add(&[1.0, 2.0], &[1.0]);
    let bad_rope = target.dispatch_rope(&mut [1.0, 2.0, 3.0], 1, 1, 3, 10000.0, true);
    let contracts_ok = bad_op.is_err() && bad_shape.is_err() && bad_rope.is_err();
    checks.push(GpuAuditCheck {
        suite: "contract".to_string(),
        kernel: "invalid_args".to_string(),
        backend: backend_name.to_string(),
        passed: contracts_ok,
        max_abs: 0.0,
        max_rel: 0.0,
        detail: if contracts_ok {
            String::new()
        } else {
            "expected Err on invalid op_code/shape/odd head_dim".to_string()
        },
    });

    // Repeatability soak (bounded for CPU/Vulkan/CUDA)
    let base_soak = target.dispatch_cl2_batch(&fx.cl2_a, &[], 4).unwrap();
    let mut soak_ok = true;
    let mut soak_max = 0.0f32;
    let repeat_n = cfg.soak_iters.clamp(2, 64);
    for _ in 0..repeat_n {
        let cur = target.dispatch_cl2_batch(&fx.cl2_a, &[], 4).unwrap();
        let (ok, ma, _, _) = err_stats(&flatten_4(&cur), &flatten_4(&base_soak), 0.0, 0.0);
        if !ok {
            soak_ok = false;
            soak_max = soak_max.max(ma);
        }
    }
    checks.push(GpuAuditCheck {
        suite: "soak".to_string(),
        kernel: "cl2_repeatability".to_string(),
        backend: backend_name.to_string(),
        passed: soak_ok,
        max_abs: soak_max,
        max_rel: soak_max,
        detail: if soak_ok {
            format!("{repeat_n} exact repeats")
        } else {
            "non-deterministic repeat detected".to_string()
        },
    });
    let _ = flatten_2;
}

#[cfg(feature = "cuda")]
fn audit_cuda_nvrtc_and_smart_soak(
    rt: &crate::gpu::universal::cuda::CudaComputeRuntime,
    fx: &FuzzFixtures,
    cfg: &GpuAuditConfig,
    checks: &mut Vec<GpuAuditCheck>,
    skipped: &mut Vec<String>,
) -> (usize, Option<isize>) {
    use crate::gpu::common::WORKGROUP_SIZE_1D;
    use crate::gpu::shaders::{
        Cl2BatchPushConstants, GaCl3BatchPushConstants, PgaTransformPushConstants,
        PoincareBatchPushConstants, QuantLatticeBatchPushConstants, QuatBatchPushConstants,
        RmsNormPushConstants, RopePushConstants, SiluMulPushConstants, StaBatchPushConstants,
        VecAddPushConstants,
    };
    use crate::gpu::universal::cuda::{
        is_nvrtc_available, CudaLaunchDims, PushKernelArg, SlangKernelId,
    };

    let mut nvrtc_launched = 0usize;
    if cfg.run_nvrtc_parity {
        if !is_nvrtc_available() {
            skipped.push("cuda_nvrtc: libnvrtc unavailable".to_string());
        } else {
            let n = fx.pts3.len() as u32;
            let linear = CudaLaunchDims::linear(n, WORKGROUP_SIZE_1D);

            // 1. PgaTransform AOT vs NVRTC launch
            let f_pga = rt
                .compile_slang_rtc_kernel(SlangKernelId::PgaTransform)
                .unwrap();
            let pts4: Vec<[f32; 4]> = fx.pts3.iter().map(|p| [p[0], p[1], p[2], 1.0]).collect();
            let in_dev = rt
                .clone_to_device(bytemuck::cast_slice::<[f32; 4], f32>(&pts4))
                .unwrap();
            let mut out_dev = rt.alloc_device_zeros::<f32>(pts4.len() * 4).unwrap();
            let pc_pga = PgaTransformPushConstants::new(n, &fx.motor_unit.normalized());
            rt.launch_with(&f_pga, linear, false, |a| {
                a.arg(&pc_pga);
                a.arg(&in_dev);
                a.arg(&mut out_dev);
            })
            .unwrap();
            let mut out_h = vec![0.0f32; pts4.len() * 4];
            rt.copy_from_device(&out_dev, &mut out_h).unwrap();
            let aot = rt.dispatch_pga_transform(&fx.pts3, &fx.motor_unit).unwrap();
            let rtc3: Vec<f32> = out_h
                .chunks_exact(4)
                .flat_map(|c| [c[0], c[1], c[2]])
                .collect();
            push_slice_check(
                checks,
                "nvrtc_vs_aot",
                "pga_transform",
                "cuda_nvrtc",
                &rtc3,
                &flatten_3(&aot),
                cfg.abs_tol,
                cfg.rel_tol,
            );
            nvrtc_launched += 1;

            // 2. VecAdd
            let f_va = rt.compile_slang_rtc_kernel(SlangKernelId::VecAdd).unwrap();
            let a_dev = rt.clone_to_device(&fx.va).unwrap();
            let mut y_dev = rt.clone_to_device(&fx.vb).unwrap();
            let pc_va = VecAddPushConstants::new(n);
            rt.launch_with(&f_va, linear, false, |a| {
                a.arg(&pc_va);
                a.arg(&a_dev);
                a.arg(&mut y_dev);
            })
            .unwrap();
            let mut va_h = vec![0.0f32; fx.va.len()];
            rt.copy_from_device(&y_dev, &mut va_h).unwrap();
            let va_aot = rt.dispatch_vec_add(&fx.va, &fx.vb).unwrap();
            push_slice_check(
                checks,
                "nvrtc_vs_aot",
                "vec_add",
                "cuda_nvrtc",
                &va_h,
                &va_aot,
                cfg.abs_tol,
                cfg.rel_tol,
            );
            nvrtc_launched += 1;

            // 3. Cl3Batch (op=0)
            let f_cl3 = rt
                .compile_slang_rtc_kernel(SlangKernelId::Cl3Batch)
                .unwrap();
            let a_dev = rt
                .clone_to_device(bytemuck::cast_slice::<[f32; 8], f32>(&fx.cl3_a))
                .unwrap();
            let b_dev = rt
                .clone_to_device(bytemuck::cast_slice::<[f32; 8], f32>(&fx.cl3_b))
                .unwrap();
            let mut out_dev = rt.alloc_device_zeros::<f32>(fx.cl3_a.len() * 8).unwrap();
            let pc_cl3 = GaCl3BatchPushConstants::new(n, 0);
            rt.launch_with(&f_cl3, linear, false, |a| {
                a.arg(&pc_cl3);
                a.arg(&a_dev);
                a.arg(&b_dev);
                a.arg(&mut out_dev);
            })
            .unwrap();
            let mut cl3_h = vec![0.0f32; fx.cl3_a.len() * 8];
            rt.copy_from_device(&out_dev, &mut cl3_h).unwrap();
            let cl3_aot = rt.dispatch_cl3_batch(&fx.cl3_a, &fx.cl3_b, 0).unwrap();
            push_slice_check(
                checks,
                "nvrtc_vs_aot",
                "cl3_batch",
                "cuda_nvrtc",
                &cl3_h,
                &flatten_8(&cl3_aot),
                cfg.abs_tol,
                cfg.rel_tol,
            );
            nvrtc_launched += 1;

            // 4. PoincareBatch (op=0)
            let f_po = rt
                .compile_slang_rtc_kernel(SlangKernelId::PoincareBatch)
                .unwrap();
            let u_dev = rt
                .clone_to_device(bytemuck::cast_slice::<[f32; 3], f32>(&fx.poin_u))
                .unwrap();
            let v_dev = rt
                .clone_to_device(bytemuck::cast_slice::<[f32; 3], f32>(&fx.poin_v))
                .unwrap();
            let mut out_dev = rt.alloc_device_zeros::<f32>(fx.poin_u.len() * 3).unwrap();
            let pc_po = PoincareBatchPushConstants::new(n, 0, [0.0; 3], 1.0);
            rt.launch_with(&f_po, linear, false, |a| {
                a.arg(&pc_po);
                a.arg(&u_dev);
                a.arg(&v_dev);
                a.arg(&mut out_dev);
            })
            .unwrap();
            let mut po_h = vec![0.0f32; fx.poin_u.len() * 3];
            rt.copy_from_device(&out_dev, &mut po_h).unwrap();
            let po_aot = rt
                .dispatch_poincare_batch(&fx.poin_u, &fx.poin_v, 0, [0.0; 3], 1.0)
                .unwrap();
            push_slice_check(
                checks,
                "nvrtc_vs_aot",
                "poincare_batch",
                "cuda_nvrtc",
                &po_h,
                &flatten_3(&po_aot),
                cfg.abs_tol,
                cfg.rel_tol,
            );
            nvrtc_launched += 1;

            // 5. CgaTransform (op=0)
            let f_cg = rt
                .compile_slang_rtc_kernel(SlangKernelId::CgaTransform)
                .unwrap();
            let mut cg_out = rt.alloc_device_zeros::<f32>(pts4.len() * 4).unwrap();
            let pc_cg = fx.cga_inv;
            rt.launch_with(&f_cg, linear, false, |a| {
                a.arg(&pc_cg);
                a.arg(&in_dev);
                a.arg(&mut cg_out);
            })
            .unwrap();
            let mut cg_h = vec![0.0f32; pts4.len() * 4];
            rt.copy_from_device(&cg_out, &mut cg_h).unwrap();
            let cg_aot = rt.dispatch_cga_transform(&fx.pts3, &fx.cga_inv).unwrap();
            let cg3: Vec<f32> = cg_h
                .chunks_exact(4)
                .flat_map(|c| [c[0], c[1], c[2]])
                .collect();
            push_slice_check(
                checks,
                "nvrtc_vs_aot",
                "cga_transform",
                "cuda_nvrtc",
                &cg3,
                &flatten_3(&cg_aot),
                cfg.abs_tol,
                cfg.rel_tol,
            );
            nvrtc_launched += 1;

            // 6. Rope
            let f_rp = rt.compile_slang_rtc_kernel(SlangKernelId::Rope).unwrap();
            let mut rp_dev = rt.clone_to_device(&fx.rope_in).unwrap();
            let pc_rp = RopePushConstants::new(29, 8, 64, 10000.0, true);
            rt.launch_with(
                &f_rp,
                CudaLaunchDims::linear(256, WORKGROUP_SIZE_1D),
                false,
                |a| {
                    a.arg(&pc_rp);
                    a.arg(&mut rp_dev);
                },
            )
            .unwrap();
            let mut rp_h = vec![0.0f32; fx.rope_in.len()];
            rt.copy_from_device(&rp_dev, &mut rp_h).unwrap();
            let mut rp_aot = fx.rope_in.clone();
            rt.dispatch_rope(&mut rp_aot, 29, 8, 64, 10000.0, true)
                .unwrap();
            push_slice_check(
                checks,
                "nvrtc_vs_aot",
                "rope",
                "cuda_nvrtc",
                &rp_h,
                &rp_aot,
                cfg.abs_tol,
                cfg.rel_tol,
            );
            nvrtc_launched += 1;

            // 7. RmsNorm
            let f_rn = rt.compile_slang_rtc_kernel(SlangKernelId::RmsNorm).unwrap();
            let x_dev = rt.clone_to_device(&fx.rmsnorm_x).unwrap();
            let g_dev = rt.clone_to_device(&fx.rmsnorm_g).unwrap();
            let mut rn_out = rt.alloc_device_zeros::<f32>(fx.rmsnorm_x.len()).unwrap();
            let pc_rn = RmsNormPushConstants::new(fx.rmsnorm_x.len() as u32, 1e-5, 0);
            let rn_dims = CudaLaunchDims {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            rt.launch_with(&f_rn, rn_dims, false, |a| {
                a.arg(&pc_rn);
                a.arg(&x_dev);
                a.arg(&g_dev);
                a.arg(&mut rn_out);
            })
            .unwrap();
            let mut rn_h = vec![0.0f32; fx.rmsnorm_x.len()];
            rt.copy_from_device(&rn_out, &mut rn_h).unwrap();
            let rn_aot = rt
                .dispatch_rmsnorm(&fx.rmsnorm_x, &fx.rmsnorm_g, 1e-5)
                .unwrap();
            push_slice_check(
                checks,
                "nvrtc_vs_aot",
                "rmsnorm",
                "cuda_nvrtc",
                &rn_h,
                &rn_aot,
                cfg.abs_tol,
                cfg.rel_tol,
            );
            nvrtc_launched += 1;

            // 8. SiluMul
            let f_sm = rt.compile_slang_rtc_kernel(SlangKernelId::SiluMul).unwrap();
            let gate_dev = rt.clone_to_device(&fx.va).unwrap();
            let up_dev = rt.clone_to_device(&fx.vb).unwrap();
            let mut sm_out = rt.alloc_device_zeros::<f32>(fx.va.len()).unwrap();
            let pc_sm = SiluMulPushConstants::new(n);
            rt.launch_with(&f_sm, linear, false, |a| {
                a.arg(&pc_sm);
                a.arg(&gate_dev);
                a.arg(&up_dev);
                a.arg(&mut sm_out);
            })
            .unwrap();
            let mut sm_h = vec![0.0f32; fx.va.len()];
            rt.copy_from_device(&sm_out, &mut sm_h).unwrap();
            let sm_aot = rt.dispatch_silu_mul(&fx.va, &fx.vb).unwrap();
            push_slice_check(
                checks,
                "nvrtc_vs_aot",
                "silu_mul",
                "cuda_nvrtc",
                &sm_h,
                &sm_aot,
                cfg.abs_tol,
                cfg.rel_tol,
            );
            nvrtc_launched += 1;

            // 9. Cl2Batch (op=4 inverse)
            let f_cl2 = rt
                .compile_slang_rtc_kernel(SlangKernelId::Cl2Batch)
                .unwrap();
            let a_dev = rt
                .clone_to_device(bytemuck::cast_slice::<[f32; 4], f32>(&fx.cl2_a))
                .unwrap();
            let b_dev = rt.alloc_device_zeros::<f32>(fx.cl2_a.len() * 4).unwrap();
            let mut out_dev = rt.alloc_device_zeros::<f32>(fx.cl2_a.len() * 4).unwrap();
            let pc_cl2 = Cl2BatchPushConstants::new(n, 4);
            rt.launch_with(&f_cl2, linear, false, |a| {
                a.arg(&pc_cl2);
                a.arg(&a_dev);
                a.arg(&b_dev);
                a.arg(&mut out_dev);
            })
            .unwrap();
            let mut cl2_h = vec![0.0f32; fx.cl2_a.len() * 4];
            rt.copy_from_device(&out_dev, &mut cl2_h).unwrap();
            let mut cl2_aot = vec![[0.0f32; 4]; fx.cl2_a.len()];
            rt.dispatch_cl2_batch_into(&fx.cl2_a, &[], 4, &mut cl2_aot)
                .unwrap();
            push_slice_check(
                checks,
                "nvrtc_vs_aot",
                "cl2_batch",
                "cuda_nvrtc",
                &cl2_h,
                &flatten_4(&cl2_aot),
                cfg.abs_tol,
                cfg.rel_tol,
            );
            nvrtc_launched += 1;

            // 10. QuatBatch (op=2 dual quaternion)
            let f_q = rt
                .compile_slang_rtc_kernel(SlangKernelId::QuatBatch)
                .unwrap();
            let qa_dev = rt
                .clone_to_device(bytemuck::cast_slice::<[f32; 4], f32>(&fx.quat_a))
                .unwrap();
            let qb_dev = rt.clone_to_device(&fx.quat_b8).unwrap();
            let mut q_out = rt.alloc_device_zeros::<f32>(fx.quat_a.len() * 4).unwrap();
            let pc_q = QuatBatchPushConstants::new(n, 2);
            rt.launch_with(&f_q, linear, false, |a| {
                a.arg(&pc_q);
                a.arg(&qa_dev);
                a.arg(&qb_dev);
                a.arg(&mut q_out);
            })
            .unwrap();
            let mut q_h = vec![0.0f32; fx.quat_a.len() * 4];
            rt.copy_from_device(&q_out, &mut q_h).unwrap();
            let mut q_aot = vec![[0.0f32; 4]; fx.quat_a.len()];
            rt.dispatch_quat_batch_into(&fx.quat_a, &fx.quat_b8, 2, &mut q_aot)
                .unwrap();
            push_slice_check(
                checks,
                "nvrtc_vs_aot",
                "quat_batch",
                "cuda_nvrtc",
                &q_h,
                &flatten_4(&q_aot),
                cfg.abs_tol,
                cfg.rel_tol,
            );
            nvrtc_launched += 1;

            // 11. StaBatch (op=1 bilinear covariants)
            let f_st = rt
                .compile_slang_rtc_kernel(SlangKernelId::StaBatch)
                .unwrap();
            let st_in = rt
                .clone_to_device(bytemuck::cast_slice::<[f32; 8], f32>(&fx.sta_in))
                .unwrap();
            let mut st_out = rt.alloc_device_zeros::<f32>(fx.sta_in.len() * 8).unwrap();
            let pc_st = StaBatchPushConstants::new(n, 1);
            rt.launch_with(&f_st, linear, false, |a| {
                a.arg(&pc_st);
                a.arg(&st_in);
                a.arg(&mut st_out);
            })
            .unwrap();
            let mut st_h = vec![0.0f32; fx.sta_in.len() * 8];
            rt.copy_from_device(&st_out, &mut st_h).unwrap();
            let mut st_aot = vec![[0.0f32; 8]; fx.sta_in.len()];
            rt.dispatch_sta_batch_into(&fx.sta_in, 1, &mut st_aot)
                .unwrap();
            push_slice_check(
                checks,
                "nvrtc_vs_aot",
                "sta_batch",
                "cuda_nvrtc",
                &st_h,
                &flatten_8(&st_aot),
                cfg.abs_tol,
                cfg.rel_tol,
            );
            nvrtc_launched += 1;

            // 12. QuantLatticeBatch (op=0 E8)
            let f_ql = rt
                .compile_slang_rtc_kernel(SlangKernelId::QuantLatticeBatch)
                .unwrap();
            let ql_in = rt
                .clone_to_device(bytemuck::cast_slice::<[f32; 8], f32>(&fx.ql_in))
                .unwrap();
            let mut ql_out = rt.alloc_device_zeros::<f32>(fx.ql_in.len() * 8).unwrap();
            let pc_ql = QuantLatticeBatchPushConstants::new(n, 0);
            rt.launch_with(&f_ql, linear, false, |a| {
                a.arg(&pc_ql);
                a.arg(&ql_in);
                a.arg(&mut ql_out);
            })
            .unwrap();
            let mut ql_h = vec![0.0f32; fx.ql_in.len() * 8];
            rt.copy_from_device(&ql_out, &mut ql_h).unwrap();
            let mut ql_aot = vec![[0.0f32; 8]; fx.ql_in.len()];
            rt.dispatch_quant_lattice_batch_into(&fx.ql_in, 0, &mut ql_aot)
                .unwrap();
            push_slice_check(
                checks,
                "nvrtc_vs_aot",
                "quant_lattice_batch",
                "cuda_nvrtc",
                &ql_h,
                &flatten_8(&ql_aot),
                cfg.abs_tol,
                cfg.rel_tol,
            );
            nvrtc_launched += 1;
        }
    }

    let mut vram_delta_bytes = None;
    if cfg.run_vram_soak {
        let len = 4099usize;
        let gate_h: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.03).sin() * 2.0).collect();
        let up_h: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.07).cos() * 1.5).collect();
        let add_h: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.11).sin()).collect();
        let expected: Vec<f32> = (0..len)
            .map(|i| {
                let g = gate_h[i] as f64;
                ((g / (1.0 + (-g).exp())) * (up_h[i] as f64) + (add_h[i] as f64)) as f32
            })
            .collect();

        // Warm up once before measuring baseline free VRAM so lazy module/pool allocs settle.
        {
            let mut g_d = rt.alloc_smart::<f32>(len).unwrap();
            let mut u_d = rt.alloc_smart::<f32>(len).unwrap();
            let mut a_d = rt.alloc_smart::<f32>(len).unwrap();
            let mut o_d = rt.alloc_smart::<f32>(len).unwrap();
            g_d.upload(&rt.stream, &gate_h).unwrap();
            u_d.upload(&rt.stream, &up_h).unwrap();
            a_d.upload(&rt.stream, &add_h).unwrap();
            rt.dispatch_silu_mul_device(&g_d, &u_d, &mut o_d, len as u32, false)
                .unwrap();
            rt.dispatch_vec_add_device(&a_d, &mut o_d, len as u32, true)
                .unwrap();
        }
        let free_before = rt.mem_get_info().ok().map(|(f, _)| f);

        let mut g_d = rt.alloc_smart::<f32>(len).unwrap();
        let mut u_d = rt.alloc_smart::<f32>(len).unwrap();
        let mut a_d = rt.alloc_smart::<f32>(len).unwrap();
        let mut o_d = rt.alloc_smart::<f32>(len).unwrap();
        g_d.upload(&rt.stream, &gate_h).unwrap();
        u_d.upload(&rt.stream, &up_h).unwrap();
        a_d.upload(&rt.stream, &add_h).unwrap();
        let iters = cfg.soak_iters.max(1);
        for _ in 0..iters {
            rt.dispatch_silu_mul_device(&g_d, &u_d, &mut o_d, len as u32, false)
                .unwrap();
            rt.dispatch_vec_add_device(&a_d, &mut o_d, len as u32, false)
                .unwrap();
        }
        let mut out_h = vec![0.0f32; len];
        o_d.download(&rt.stream, &mut out_h).unwrap();
        drop((g_d, u_d, a_d, o_d));
        let free_after = rt.mem_get_info().ok().map(|(f, _)| f);

        let (ok, max_abs, max_rel, detail) = err_stats(&out_h, &expected, 1e-5, 1e-5);
        let delta = match (free_before, free_after) {
            (Some(b), Some(a)) => Some((b as isize) - (a as isize)),
            _ => None,
        };
        vram_delta_bytes = delta;
        let mem_ok = delta.map(|d| d <= 0).unwrap_or(true);
        checks.push(GpuAuditCheck {
            suite: "smart_vram_soak".to_string(),
            kernel: "silu_mul_to_vec_add".to_string(),
            backend: "cuda_smart".to_string(),
            passed: ok && mem_ok,
            max_abs,
            max_rel,
            detail: format!("iters={iters}, vram_delta_bytes={delta:?} {detail}"),
        });
    }

    (nvrtc_launched, vram_delta_bytes)
}

/// Run the hardened Rust GPU/CPU-SIMD audit across every compiled and available backend.
pub fn run_universal_gpu_audit(cfg: &GpuAuditConfig) -> GpuAuditSummary {
    let cpu = UniversalComputeContext::CpuFallback(ComputeDeviceCapabilities::host_cpu());
    let fx = FuzzFixtures::generate(cfg.seed, cfg.n_random);
    let mut checks = Vec::new();
    #[allow(unused_mut)]
    let mut skipped = Vec::new();
    #[allow(unused_mut)]
    let mut vram_delta_bytes = None;
    #[allow(unused_mut)]
    let mut nvrtc_kernels_launched = 0usize;

    audit_backend_against_cpu(&cpu, &cpu, "cpu", &fx, cfg, &mut checks);

    #[cfg(feature = "vulkan")]
    {
        match UniversalComputeContext::init_vulkan() {
            Ok(vk) => audit_backend_against_cpu(&cpu, &vk, "vulkan", &fx, cfg, &mut checks),
            Err(e) => skipped.push(format!("vulkan: {e}")),
        }
    }

    #[cfg(feature = "cuda")]
    {
        if crate::gpu::universal::cuda::is_cuda_driver_available() {
            match UniversalComputeContext::init_cuda(0) {
                Ok(cuda_ctx) => {
                    audit_backend_against_cpu(&cpu, &cuda_ctx, "cuda", &fx, cfg, &mut checks);
                    if let UniversalComputeContext::Cuda(rt) = &cuda_ctx {
                        let (n_rtc, delta) = audit_cuda_nvrtc_and_smart_soak(
                            rt,
                            &fx,
                            cfg,
                            &mut checks,
                            &mut skipped,
                        );
                        nvrtc_kernels_launched = n_rtc;
                        vram_delta_bytes = delta;
                    }
                }
                Err(e) => skipped.push(format!("cuda: {e}")),
            }
        } else {
            skipped.push("cuda: driver unavailable".to_string());
        }
    }

    GpuAuditSummary {
        checks,
        skipped,
        vram_delta_bytes,
        nvrtc_kernels_launched,
    }
}
