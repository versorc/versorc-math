// ============================================================================
// VERSORC-MATH: GPU HARDWARE COMPUTE & VULKAN DISPATCH PRIMITIVES
// License: Apache-2.0
// ============================================================================

pub mod shaders;
pub mod universal;

pub use shaders::{
    CgaTransformPushConstants, Cl2BatchPushConstants, GaCl3BatchPushConstants,
    ManifoldGridBatchPushConstants, PgaTransformPushConstants, PoincareBatchPushConstants,
    QuantLatticeBatchPushConstants, QuatBatchPushConstants, RmsNormPushConstants,
    RopePushConstants, SiluMulPushConstants, SpectralAlignBatchPushConstants,
    StaBatchPushConstants, StatLatentBatchPushConstants, VecAddPushConstants,
    CGA_TRANSFORM_CUDA_CU, CGA_TRANSFORM_PTX, CGA_TRANSFORM_SPV, CL2_BATCH_CUDA_CU, CL2_BATCH_PTX,
    CL2_BATCH_SPV, GA_CL3_BATCH_CUDA_CU, GA_CL3_BATCH_PTX, GA_CL3_BATCH_SPV,
    MANIFOLD_GRID_BATCH_CUDA_CU, MANIFOLD_GRID_BATCH_PTX, MANIFOLD_GRID_BATCH_SPV,
    PGA_TRANSFORM_CUDA_CU, PGA_TRANSFORM_PTX, PGA_TRANSFORM_SPV, POINCARE_MOBIUS_BATCH_CUDA_CU,
    POINCARE_MOBIUS_BATCH_PTX, POINCARE_MOBIUS_BATCH_SPV, QUANT_LATTICE_BATCH_CUDA_CU,
    QUANT_LATTICE_BATCH_PTX, QUANT_LATTICE_BATCH_SPV, QUAT_BATCH_CUDA_CU, QUAT_BATCH_PTX,
    QUAT_BATCH_SPV, RMSNORM_CUDA_CU, RMSNORM_PTX, RMSNORM_SPV, ROPE_CUDA_CU, ROPE_PTX, ROPE_SPV,
    SILU_MUL_CUDA_CU, SILU_MUL_PTX, SILU_MUL_SPV, SLANG_CUDA_PRELUDE_CUH,
    SPECTRAL_ALIGN_BATCH_CUDA_CU, SPECTRAL_ALIGN_BATCH_PTX, SPECTRAL_ALIGN_BATCH_SPV,
    STAT_LATENT_BATCH_CUDA_CU, STAT_LATENT_BATCH_PTX, STAT_LATENT_BATCH_SPV, STA_BATCH_CUDA_CU,
    STA_BATCH_PTX, STA_BATCH_SPV, VEC_ADD_CUDA_CU, VEC_ADD_PTX, VEC_ADD_SPV,
};
pub use universal::*;

/// Shared parameter validation and deterministic CPU fallback helpers for GPU kernels.
pub(crate) mod common {
    use crate::multivector::Cl3;
    use crate::pga::{PgaMotor, PgaPoint};
    use crate::poincare::PoincarePoint;
    use crate::versor::PlanarSpinorBank;

    use super::shaders::CgaTransformPushConstants;

    #[cfg(feature = "cuda")]
    pub(crate) const WORKGROUP_SIZE_1D: u32 = 64;

    pub(crate) fn checked_u32(val: usize, label: &str) -> Result<u32, String> {
        u32::try_from(val)
            .map_err(|_| format!("{} ({}) exceeds u32 GPU dispatch limit", label, val))
    }

    pub(crate) fn validate_pga_lengths(in_len: usize, out_len: usize) -> Result<u32, String> {
        if out_len != in_len {
            return Err(format!(
                "PGA output length mismatch (expected {}, got {})",
                in_len, out_len
            ));
        }
        checked_u32(in_len, "points_xyzw.len()")
    }

    pub(crate) fn validate_vec_add(a: &[f32], b: &[f32], out: &[f32]) -> Result<u32, String> {
        if a.len() != b.len() || out.len() != a.len() {
            return Err(format!(
                "Vectors a, b, and out must have identical length (got {}, {}, {})",
                a.len(),
                b.len(),
                out.len()
            ));
        }
        checked_u32(a.len(), "a.len()")
    }

    pub(crate) fn validate_cl3_batch(
        a: &[[f32; 8]],
        b: &[[f32; 8]],
        op_code: u32,
        results: &[[f32; 8]],
    ) -> Result<u32, String> {
        if op_code > 12 {
            return Err(format!(
                "Invalid Cl(3, 0) batch op_code {} (expected 0..=12)",
                op_code
            ));
        }
        let n = a.len();
        if results.len() != n {
            return Err(format!(
                "Cl(3, 0) output length mismatch (expected {}, got {})",
                n,
                results.len()
            ));
        }
        let is_unary = (8..=12).contains(&op_code);
        if !is_unary && b.len() != n {
            return Err(format!(
                "Binary Cl(3, 0) operator op_code {} requires b.len() == a.len() (got {} vs {})",
                op_code,
                b.len(),
                n
            ));
        }
        checked_u32(n, "a.len()")
    }

    pub(crate) fn validate_poincare_batch(
        u: &[[f32; 3]],
        v: &[[f32; 3]],
        op_code: u32,
        results: &[[f32; 3]],
    ) -> Result<u32, String> {
        if op_code > 5 {
            return Err(format!(
                "Invalid Poincare batch op_code {} (expected 0..=5)",
                op_code
            ));
        }
        let n = u.len();
        if results.len() != n {
            return Err(format!(
                "Poincare output length mismatch (expected {}, got {})",
                n,
                results.len()
            ));
        }
        let is_binary = op_code == 0 || op_code == 1 || op_code == 5;
        if is_binary && v.len() != n {
            return Err(format!(
                "Binary Poincare operator op_code {} requires v.len() == u.len() (got {} vs {})",
                op_code,
                v.len(),
                n
            ));
        }
        checked_u32(n, "u.len()")
    }

    pub(crate) fn validate_cga_transform(
        points_len: usize,
        op_type: u32,
        out_len: usize,
    ) -> Result<u32, String> {
        if op_type > 2 {
            return Err(format!(
                "Invalid CGA transform op_type {} (expected 0..=2)",
                op_type
            ));
        }
        if out_len != points_len {
            return Err(format!(
                "CGA output length mismatch (expected {}, got {})",
                points_len, out_len
            ));
        }
        checked_u32(points_len, "points_xyzw.len()")
    }

    pub(crate) fn validate_rope(v_len: usize, n_heads: u32, head_dim: u32) -> Result<u32, String> {
        let total_elements = (n_heads as usize)
            .checked_mul(head_dim as usize)
            .ok_or_else(|| "RoPE element count overflow".to_string())?;
        if v_len != total_elements {
            return Err(format!(
                "RoPE vector length mismatch: expected {} (n_heads * head_dim), got {}",
                total_elements, v_len
            ));
        }
        if !head_dim.is_multiple_of(2) {
            return Err(format!(
                "head_dim ({}) must be even for 2D spinor rotations",
                head_dim
            ));
        }
        n_heads
            .checked_mul(head_dim / 2)
            .ok_or_else(|| "RoPE pair count overflow".to_string())
    }

    pub(crate) fn validate_rmsnorm(x: &[f32], gamma: &[f32], out: &[f32]) -> Result<u32, String> {
        if x.len() != gamma.len() || out.len() != x.len() {
            return Err(format!(
                "Vectors x, gamma, and out must have identical dimension (got {}, {}, {})",
                x.len(),
                gamma.len(),
                out.len()
            ));
        }
        checked_u32(x.len(), "x.len()")
    }

    pub(crate) fn validate_silu_mul(gate: &[f32], up: &[f32], out: &[f32]) -> Result<u32, String> {
        if gate.len() != up.len() || out.len() != gate.len() {
            return Err(format!(
                "Gate, Up, and Out vector lengths must match (got {}, {}, {})",
                gate.len(),
                up.len(),
                out.len()
            ));
        }
        checked_u32(gate.len(), "gate.len()")
    }

    pub(crate) fn cpu_pga_transform_homogeneous_into(
        points_xyzw: &[[f32; 4]],
        motor: &PgaMotor,
        out_xyzw: &mut [[f32; 4]],
    ) -> Result<(), String> {
        let _ = validate_pga_lengths(points_xyzw.len(), out_xyzw.len())?;
        if points_xyzw.is_empty() {
            return Ok(());
        }
        let unit = motor.normalized();
        for (src, dst) in points_xyzw.iter().zip(out_xyzw.iter_mut()) {
            let p = unit
                .transform_point(&PgaPoint::new(src[0], src[1], src[2]))
                .to_euclidean();
            *dst = [p[0], p[1], p[2], 1.0];
        }
        Ok(())
    }

    pub(crate) fn cpu_vec_add_into(a: &[f32], b: &[f32], out: &mut [f32]) -> Result<(), String> {
        let _ = validate_vec_add(a, b, out)?;
        for ((&ai, &bi), dst) in a.iter().zip(b.iter()).zip(out.iter_mut()) {
            *dst = bi + ai;
        }
        Ok(())
    }

    pub(crate) fn cpu_cl3_batch_into(
        a: &[[f32; 8]],
        b: &[[f32; 8]],
        op_code: u32,
        results: &mut [[f32; 8]],
    ) -> Result<(), String> {
        let _ = validate_cl3_batch(a, b, op_code, results)?;
        if a.is_empty() {
            return Ok(());
        }
        let zero_b = [0.0f32; 8];
        for (i, (&ai, dst)) in a.iter().zip(results.iter_mut()).enumerate() {
            let ma = Cl3 { coords: ai };
            let mb = Cl3 {
                coords: *b.get(i).unwrap_or(&zero_b),
            };
            let res = match op_code {
                0 => ma.geometric_product(&mb),
                1 => ma.wedge(&mb),
                2 => ma.left_contraction(&mb),
                3 => ma.hestenes_inner_product(&mb),
                4 => ma
                    .regressive_product(&mb)
                    .ok_or_else(|| "Cl3 regressive meet failed".to_string())?,
                5 => ma.commutator(&mb),
                6 => ma.anticommutator(&mb),
                7 => ma.sandwich(&mb),
                8 => ma.dual().ok_or_else(|| "Cl3 dual failed".to_string())?,
                9 => ma.reverse(),
                10 => ma.grade_involution(),
                11 => ma.conjugation(),
                12 => ma.undual(),
                _ => Cl3::zero(),
            };
            *dst = res.coords;
        }
        Ok(())
    }

    pub(crate) fn cpu_poincare_batch_into(
        u: &[[f32; 3]],
        v: &[[f32; 3]],
        op_code: u32,
        sphere_center: [f32; 3],
        sphere_radius: f32,
        results: &mut [[f32; 3]],
    ) -> Result<(), String> {
        let _ = validate_poincare_batch(u, v, op_code, results)?;
        if u.is_empty() {
            return Ok(());
        }
        for (i, (&ui, dst)) in u.iter().zip(results.iter_mut()).enumerate() {
            match op_code {
                0 => {
                    let pu = PoincarePoint::new(ui.to_vec());
                    let pv = PoincarePoint::new(v[i].to_vec());
                    let r = pu.mobius_add(&pv);
                    *dst = [r.coords[0], r.coords[1], r.coords[2]];
                }
                1 => {
                    let pu = PoincarePoint::new(ui.to_vec());
                    let pv = PoincarePoint::new(v[i].to_vec());
                    *dst = [pu.geodesic_distance(&pv), 0.0, 0.0];
                }
                2 => {
                    let dx = ui[0] - sphere_center[0];
                    let dy = ui[1] - sphere_center[1];
                    let dz = ui[2] - sphere_center[2];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 < 1e-12 {
                        *dst = sphere_center;
                    } else {
                        let f = (sphere_radius * sphere_radius) / d2;
                        *dst = [
                            sphere_center[0] + dx * f,
                            sphere_center[1] + dy * f,
                            sphere_center[2] + dz * f,
                        ];
                    }
                }
                3 => {
                    let pu = PoincarePoint::new(ui.to_vec());
                    let k = pu.to_klein();
                    *dst = [k[0], k[1], k[2]];
                }
                4 => {
                    let k2 = (ui[0] * ui[0] + ui[1] * ui[1] + ui[2] * ui[2]).min(0.999_999);
                    let denom = 1.0 + (1.0 - k2).max(1e-12).sqrt();
                    *dst = [ui[0] / denom, ui[1] / denom, ui[2] / denom];
                }
                5 => {
                    let pu = PoincarePoint::new(ui.to_vec());
                    let pv = PoincarePoint::new(v[i].to_vec());
                    let m = PoincarePoint::einstein_midpoint(&[pu, pv], &[1.0, 1.0]);
                    *dst = [m.coords[0], m.coords[1], m.coords[2]];
                }
                _ => {}
            }
        }
        Ok(())
    }

    pub(crate) fn cpu_cga_transform_homogeneous_into(
        points_xyzw: &[[f32; 4]],
        pc: &CgaTransformPushConstants,
        out_xyzw: &mut [[f32; 4]],
    ) -> Result<(), String> {
        let _ = validate_cga_transform(points_xyzw.len(), pc.op_type, out_xyzw.len())?;
        if points_xyzw.is_empty() {
            return Ok(());
        }
        for (src, dst) in points_xyzw.iter().zip(out_xyzw.iter_mut()) {
            let p = [src[0], src[1], src[2]];
            *dst = match pc.op_type {
                0 => {
                    let dx = p[0] - pc.sphere_cx;
                    let dy = p[1] - pc.sphere_cy;
                    let dz = p[2] - pc.sphere_cz;
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 > 1e-12 {
                        let f = (pc.sphere_radius * pc.sphere_radius) / d2;
                        [
                            pc.sphere_cx + dx * f,
                            pc.sphere_cy + dy * f,
                            pc.sphere_cz + dz * f,
                            1.0,
                        ]
                    } else {
                        [pc.sphere_cx, pc.sphere_cy, pc.sphere_cz, 0.0]
                    }
                }
                1 => [
                    p[0] * pc.param_lambda,
                    p[1] * pc.param_lambda,
                    p[2] * pc.param_lambda,
                    1.0,
                ],
                _ => [
                    p[0] + pc.param_lambda,
                    p[1] + pc.param_dy,
                    p[2] + pc.param_dz,
                    1.0,
                ],
            };
        }
        Ok(())
    }

    pub(crate) fn cpu_rope(
        v: &mut [f32],
        pos: u32,
        n_heads: u32,
        head_dim: u32,
        rope_theta: f32,
        is_neox: bool,
    ) -> Result<(), String> {
        let total_pairs = validate_rope(v.len(), n_heads, head_dim)?;
        if total_pairs == 0 {
            return Ok(());
        }
        let bank = PlanarSpinorBank::from_rope(head_dim as usize, pos as usize, rope_theta);
        for h in 0..(n_heads as usize) {
            let head = &mut v[h * (head_dim as usize)..(h + 1) * (head_dim as usize)];
            if is_neox {
                bank.apply_in_place_neox(head);
            } else {
                bank.apply_in_place(head);
            }
        }
        Ok(())
    }

    pub(crate) fn cpu_rmsnorm_into(
        x: &[f32],
        gamma: &[f32],
        eps: f32,
        out: &mut [f32],
    ) -> Result<(), String> {
        let d_model = validate_rmsnorm(x, gamma, out)?;
        if d_model == 0 {
            return Ok(());
        }
        let sum_sq: f32 = x.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0 / (sum_sq / (d_model as f32) + eps).sqrt();
        for ((&xi, &gi), dst) in x.iter().zip(gamma.iter()).zip(out.iter_mut()) {
            *dst = xi * inv_rms * gi;
        }
        Ok(())
    }

    pub(crate) fn cpu_silu_mul_into(
        gate: &[f32],
        up: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        let _ = validate_silu_mul(gate, up, out)?;
        for ((&g, &u), dst) in gate.iter().zip(up.iter()).zip(out.iter_mut()) {
            *dst = (g / (1.0 + (-g).exp())) * u;
        }
        Ok(())
    }

    pub(crate) fn validate_cl2_batch(
        a: &[[f32; 4]],
        b: &[[f32; 4]],
        op_code: u32,
        out: &[[f32; 4]],
    ) -> Result<u32, String> {
        if op_code > 4 {
            return Err(format!(
                "Invalid Cl(2, 0) batch op_code {} (expected 0..=4)",
                op_code
            ));
        }
        if out.len() != a.len() {
            return Err(format!(
                "Cl(2, 0) output length mismatch (expected {}, got {})",
                a.len(),
                out.len()
            ));
        }
        if (op_code == 0 || op_code == 1) && b.len() != a.len() {
            return Err(format!(
                "Binary Cl(2, 0) op_code {} requires b.len() == a.len() (got {} vs {})",
                op_code,
                b.len(),
                a.len()
            ));
        }
        checked_u32(a.len(), "a.len()")
    }

    pub(crate) fn cpu_cl2_batch_into(
        a: &[[f32; 4]],
        b: &[[f32; 4]],
        op_code: u32,
        out: &mut [[f32; 4]],
    ) -> Result<(), String> {
        use crate::multivector::Cl2;
        let _ = validate_cl2_batch(a, b, op_code, out)?;
        for (i, dst) in out.iter_mut().enumerate() {
            let ma = Cl2 { coords: a[i] };
            let r = match op_code {
                0 => ma.geometric_product(&Cl2 { coords: b[i] }),
                1 => ma.wedge(&Cl2 { coords: b[i] }),
                2 => ma.dual().unwrap_or_else(Cl2::zero),
                3 => ma.reverse(),
                4 => ma.inverse().unwrap_or_else(Cl2::zero),
                _ => unreachable!(),
            };
            *dst = r.coords;
        }
        Ok(())
    }

    pub(crate) fn validate_quat_batch(
        a: &[[f32; 4]],
        b_flat: &[f32],
        op_code: u32,
        out: &[[f32; 4]],
    ) -> Result<u32, String> {
        if op_code > 2 {
            return Err(format!(
                "Invalid Quaternion batch op_code {} (expected 0..=2)",
                op_code
            ));
        }
        if out.len() != a.len() {
            return Err(format!(
                "Quaternion output length mismatch (expected {}, got {})",
                a.len(),
                out.len()
            ));
        }
        let expected_b = if op_code == 2 {
            a.len() * 8
        } else {
            a.len() * 4
        };
        if b_flat.len() != expected_b {
            return Err(format!(
                "Quaternion op_code {} expects b length {} floats, got {}",
                op_code,
                expected_b,
                b_flat.len()
            ));
        }
        checked_u32(a.len(), "a.len()")
    }

    pub(crate) fn cpu_quat_batch_into(
        a: &[[f32; 4]],
        b_flat: &[f32],
        op_code: u32,
        out: &mut [[f32; 4]],
    ) -> Result<(), String> {
        use crate::versor::{DualQuaternion, Quaternion};
        let _ = validate_quat_batch(a, b_flat, op_code, out)?;
        for (i, dst) in out.iter_mut().enumerate() {
            let ai = a[i];
            *dst = match op_code {
                0 => {
                    let q = Quaternion::new(
                        b_flat[i * 4],
                        b_flat[i * 4 + 1],
                        b_flat[i * 4 + 2],
                        b_flat[i * 4 + 3],
                    );
                    let r = q.rotate_vector3(&[ai[0], ai[1], ai[2]]);
                    [r[0], r[1], r[2], 0.0]
                }
                1 => {
                    let qa = Quaternion::new(ai[0], ai[1], ai[2], ai[3]);
                    let qb = Quaternion::new(
                        b_flat[i * 4],
                        b_flat[i * 4 + 1],
                        b_flat[i * 4 + 2],
                        b_flat[i * 4 + 3],
                    );
                    let r = qa * qb;
                    [r.w, r.x, r.y, r.z]
                }
                2 => {
                    let qr = Quaternion::new(
                        b_flat[i * 8],
                        b_flat[i * 8 + 1],
                        b_flat[i * 8 + 2],
                        b_flat[i * 8 + 3],
                    );
                    let qd = Quaternion::new(
                        b_flat[i * 8 + 4],
                        b_flat[i * 8 + 5],
                        b_flat[i * 8 + 6],
                        b_flat[i * 8 + 7],
                    );
                    let r = DualQuaternion::new(qr, qd).transform_point(&[ai[0], ai[1], ai[2]]);
                    [r[0], r[1], r[2], 0.0]
                }
                _ => unreachable!(),
            };
        }
        Ok(())
    }

    pub(crate) fn validate_sta_batch(
        input: &[[f32; 8]],
        op_code: u32,
        out: &[[f32; 8]],
    ) -> Result<u32, String> {
        if op_code > 1 {
            return Err(format!(
                "Invalid STA batch op_code {} (expected 0..=1)",
                op_code
            ));
        }
        if out.len() != input.len() {
            return Err(format!(
                "STA output length mismatch (expected {}, got {})",
                input.len(),
                out.len()
            ));
        }
        checked_u32(input.len(), "input.len()")
    }

    pub(crate) fn cpu_sta_batch_into(
        input: &[[f32; 8]],
        op_code: u32,
        out: &mut [[f32; 8]],
    ) -> Result<(), String> {
        use crate::sta::{StaSpinor, StaVector};
        let _ = validate_sta_batch(input, op_code, out)?;
        for (src, dst) in input.iter().zip(out.iter_mut()) {
            *dst = match op_code {
                0 => {
                    let s2 = StaVector::new(src[0], src[1], src[2], src[3]).interval_sq();
                    let causal = if s2 > 1e-12 {
                        1.0
                    } else if s2 < -1e-12 {
                        -1.0
                    } else {
                        0.0
                    };
                    [s2, causal, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                }
                1 => {
                    let cov = StaSpinor::new(
                        src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7],
                    )
                    .bilinear_covariants();
                    [
                        cov.sigma, cov.omega, cov.j.ct, cov.j.x, cov.j.y, cov.j.z, 0.0, 0.0,
                    ]
                }
                _ => unreachable!(),
            };
        }
        Ok(())
    }

    pub(crate) fn validate_quant_lattice_batch(
        input: &[[f32; 8]],
        op_code: u32,
        out: &[[f32; 8]],
    ) -> Result<u32, String> {
        if op_code > 2 {
            return Err(format!(
                "Invalid quant/lattice batch op_code {} (expected 0..=2)",
                op_code
            ));
        }
        if out.len() != input.len() {
            return Err(format!(
                "Quant/lattice output length mismatch (expected {}, got {})",
                input.len(),
                out.len()
            ));
        }
        checked_u32(input.len(), "input.len()")
    }

    pub(crate) fn cpu_quant_lattice_batch_into(
        input: &[[f32; 8]],
        op_code: u32,
        out: &mut [[f32; 8]],
    ) -> Result<(), String> {
        use crate::lattice::E8Lattice;
        use crate::versor::DyadicWalshVersor;
        let _ = validate_quant_lattice_batch(input, op_code, out)?;
        for (src, dst) in input.iter().zip(out.iter_mut()) {
            *dst = match op_code {
                0 => E8Lattice::project_to_e8(src),
                1 => E8Lattice::project_to_d8(src).map(|v| v as f32),
                2 => {
                    let mut buf = *src;
                    DyadicWalshVersor::fwht_in_place(&mut buf);
                    buf
                }
                _ => unreachable!(),
            };
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn validate_manifold_grid_batch(
        input: &[f32],
        rows: usize,
        cols: usize,
        dim: usize,
        op_code: u32,
        dr: f32,
        dc: f32,
        out: &[[f32; 4]],
    ) -> Result<(u32, u32, u32, u32), String> {
        if op_code > 2 {
            return Err(format!(
                "Invalid manifold_grid_batch op_code {} (expected 0..=2)",
                op_code
            ));
        }
        if !dr.is_finite() || !dc.is_finite() || dr <= 0.0 || dc <= 0.0 {
            return Err("Grid spacing dr and dc must be finite and > 0".to_string());
        }
        let eff_dim = if op_code == 0 { 1usize } else { dim };
        if eff_dim == 0 {
            return Err("Descriptor dim must be > 0".to_string());
        }
        let total = rows
            .checked_mul(cols)
            .ok_or_else(|| "Grid cell count overflow".to_string())?;
        let need_in = total
            .checked_mul(eff_dim)
            .ok_or_else(|| "Grid input size overflow".to_string())?;
        if input.len() != need_in {
            return Err(format!(
                "manifold_grid_batch input length mismatch (expected {}, got {})",
                need_in,
                input.len()
            ));
        }
        if out.len() != total {
            return Err(format!(
                "manifold_grid_batch output length mismatch (expected {}, got {})",
                total,
                out.len()
            ));
        }
        Ok((
            checked_u32(rows, "rows")?,
            checked_u32(cols, "cols")?,
            checked_u32(eff_dim, "dim")?,
            checked_u32(total, "rows*cols")?,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cpu_manifold_grid_batch_into(
        input: &[f32],
        rows: usize,
        cols: usize,
        dim: usize,
        op_code: u32,
        dr: f32,
        dc: f32,
        out: &mut [[f32; 4]],
    ) -> Result<(), String> {
        let (_, _, eff_dim_u32, total) =
            validate_manifold_grid_batch(input, rows, cols, dim, op_code, dr, dc, out)?;
        if total == 0 {
            return Ok(());
        }
        let eff_dim = eff_dim_u32 as usize;
        let inv_dr = 1.0f32 / dr;
        let inv_dc = 1.0f32 / dc;
        let inv_dr2 = inv_dr * inv_dr;
        let inv_dc2 = inv_dc * inv_dc;
        let inv_4drdc = 0.25f32 * inv_dr * inv_dc;

        let get_s = |r: isize, c: isize| -> Option<f32> {
            if r < 0 || c < 0 || (r as usize) >= rows || (c as usize) >= cols {
                return None;
            }
            let v = input[(r as usize) * cols + (c as usize)];
            v.is_finite().then_some(v)
        };
        let get_cell = |r: isize, c: isize| -> Option<&[f32]> {
            if r < 0 || c < 0 || (r as usize) >= rows || (c as usize) >= cols {
                return None;
            }
            let base = ((r as usize) * cols + (c as usize)) * eff_dim;
            let s = &input[base..base + eff_dim];
            s.iter().all(|v| v.is_finite()).then_some(s)
        };

        for r in 0..rows {
            let ri = r as isize;
            for c in 0..cols {
                let ci = c as isize;
                let idx = r * cols + c;
                if op_code == 0 {
                    let Some(center) = get_s(ri, ci) else {
                        out[idx] = [f32::NAN, f32::NAN, f32::NAN, 0.0];
                        continue;
                    };
                    let (d_r, d_rr, central_r) = match (get_s(ri - 1, ci), get_s(ri + 1, ci)) {
                        (Some(rm), Some(rp)) => (
                            0.5 * (rp - rm) * inv_dr,
                            (rp - 2.0 * center + rm) * inv_dr2,
                            true,
                        ),
                        (None, Some(rp)) => ((rp - center) * inv_dr, f32::NAN, false),
                        (Some(rm), None) => ((center - rm) * inv_dr, f32::NAN, false),
                        (None, None) => (f32::NAN, f32::NAN, false),
                    };
                    let (d_c, d_cc, central_c) = match (get_s(ri, ci - 1), get_s(ri, ci + 1)) {
                        (Some(cm), Some(cp)) => (
                            0.5 * (cp - cm) * inv_dc,
                            (cp - 2.0 * center + cm) * inv_dc2,
                            true,
                        ),
                        (None, Some(cp)) => ((cp - center) * inv_dc, f32::NAN, false),
                        (Some(cm), None) => ((center - cm) * inv_dc, f32::NAN, false),
                        (None, None) => (f32::NAN, f32::NAN, false),
                    };
                    let d_rc = match (
                        get_s(ri + 1, ci + 1),
                        get_s(ri + 1, ci - 1),
                        get_s(ri - 1, ci + 1),
                        get_s(ri - 1, ci - 1),
                    ) {
                        (Some(pp), Some(pm), Some(mp), Some(mm)) => (pp - pm - mp + mm) * inv_4drdc,
                        _ => f32::NAN,
                    };
                    let grad_norm = if d_r.is_finite() && d_c.is_finite() {
                        (d_r * d_r + d_c * d_c).sqrt()
                    } else {
                        f32::NAN
                    };
                    let (gk, mh) = if d_r.is_finite()
                        && d_c.is_finite()
                        && d_rr.is_finite()
                        && d_rc.is_finite()
                        && d_cc.is_finite()
                    {
                        let pr2 = d_r * d_r;
                        let pc2 = d_c * d_c;
                        let det_i = 1.0 + pr2 + pc2;
                        let k_val = (d_rr * d_cc - d_rc * d_rc) / (det_i * det_i);
                        let h_val = ((1.0 + pr2) * d_cc - 2.0 * d_r * d_c * d_rc
                            + (1.0 + pc2) * d_rr)
                            / (2.0 * det_i * det_i.sqrt());
                        (k_val, h_val)
                    } else {
                        (f32::NAN, f32::NAN)
                    };
                    out[idx] = [
                        gk,
                        mh,
                        grad_norm,
                        if central_r && central_c { 1.0 } else { 0.0 },
                    ];
                } else {
                    let Some(center) = get_cell(ri, ci) else {
                        out[idx] = [f32::NAN; 4];
                        continue;
                    };
                    let rm = get_cell(ri - 1, ci);
                    let rp = get_cell(ri + 1, ci);
                    let cm = get_cell(ri, ci - 1);
                    let cp = get_cell(ri, ci + 1);
                    if (rm.is_none() && rp.is_none()) || (cm.is_none() && cp.is_none()) {
                        out[idx] = [f32::NAN; 4];
                        continue;
                    }
                    let mut grr = 0.0f32;
                    let mut grc = 0.0f32;
                    let mut gcc = 0.0f32;
                    for d in 0..eff_dim {
                        let dxr = match (rm, rp) {
                            (Some(a), Some(b)) => 0.5 * (b[d] - a[d]) * inv_dr,
                            (None, Some(b)) => (b[d] - center[d]) * inv_dr,
                            (Some(a), None) => (center[d] - a[d]) * inv_dr,
                            (None, None) => unreachable!(),
                        };
                        let dxc = match (cm, cp) {
                            (Some(a), Some(b)) => 0.5 * (b[d] - a[d]) * inv_dc,
                            (None, Some(b)) => (b[d] - center[d]) * inv_dc,
                            (Some(a), None) => (center[d] - a[d]) * inv_dc,
                            (None, None) => unreachable!(),
                        };
                        grr += dxr * dxr;
                        grc += dxr * dxc;
                        gcc += dxc * dxc;
                    }
                    let area = (grr * gcc - grc * grc).max(0.0).sqrt();
                    if op_code == 1 {
                        out[idx] = [grr, grc, gcc, area];
                    } else {
                        let half_tr = 0.5 * (grr + gcc);
                        let half_diff = 0.5 * (grr - gcc);
                        let rad = half_diff.hypot(grc);
                        let lmax = (half_tr + rad).max(0.0);
                        let lmin = (half_tr - rad).max(0.0);
                        let cond = if lmax > 0.0 {
                            if lmin <= 1e-6 * lmax {
                                f32::INFINITY
                            } else {
                                lmax / lmin
                            }
                        } else {
                            f32::NAN
                        };
                        out[idx] = [area, lmin, lmax, cond];
                    }
                }
            }
        }
        Ok(())
    }

    pub(crate) fn validate_stat_latent_batch(
        a: &[f32],
        b: &[f32],
        n_a: usize,
        n_b: usize,
        dim: usize,
        op_code: u32,
        out: &[f32],
    ) -> Result<(u32, u32, u32, u32), String> {
        if op_code > 2 {
            return Err(format!(
                "Invalid stat_latent_batch op_code {} (expected 0..=2)",
                op_code
            ));
        }
        let (need_a, need_b, need_out, eff_dim) = if op_code == 2 {
            if dim == 0 {
                return Err("dim must be > 0 for pairwise Euclidean distance".to_string());
            }
            (
                n_a.checked_mul(dim)
                    .ok_or_else(|| "a size overflow".to_string())?,
                n_b.checked_mul(dim)
                    .ok_or_else(|| "b size overflow".to_string())?,
                n_a.checked_mul(n_b)
                    .ok_or_else(|| "output size overflow".to_string())?,
                dim,
            )
        } else {
            let pair_len = n_a
                .checked_mul(2)
                .ok_or_else(|| "pair input overflow".to_string())?;
            (pair_len, pair_len, n_a, 2)
        };
        if a.len() != need_a || b.len() != need_b || out.len() != need_out {
            return Err(format!(
                "stat_latent_batch shape mismatch (a={} vs {}, b={} vs {}, out={} vs {})",
                a.len(),
                need_a,
                b.len(),
                need_b,
                out.len(),
                need_out
            ));
        }
        Ok((
            checked_u32(n_a, "n_a")?,
            checked_u32(n_b, "n_b")?,
            checked_u32(eff_dim, "dim")?,
            checked_u32(need_out, "n_out")?,
        ))
    }

    pub(crate) fn cpu_stat_latent_batch_into(
        a: &[f32],
        b: &[f32],
        n_a: usize,
        n_b: usize,
        dim: usize,
        op_code: u32,
        out: &mut [f32],
    ) -> Result<(), String> {
        let (_, _, eff_dim_u32, need_out) =
            validate_stat_latent_batch(a, b, n_a, n_b, dim, op_code, out)?;
        if need_out == 0 {
            return Ok(());
        }
        let eff_dim = eff_dim_u32 as usize;
        match op_code {
            0 => {
                for (i, dst) in out.iter_mut().enumerate().take(n_a) {
                    let (mu1, s1) = (a[2 * i], a[2 * i + 1]);
                    let (mu2, s2) = (b[2 * i], b[2 * i + 1]);
                    if !mu1.is_finite()
                        || !s1.is_finite()
                        || !mu2.is_finite()
                        || !s2.is_finite()
                        || s1 <= 0.0
                        || s2 <= 0.0
                    {
                        *dst = f32::NAN;
                    } else {
                        let dm = mu1 - mu2;
                        let ds = s1 - s2;
                        let arg = ((dm * dm + 2.0 * ds * ds) / (8.0 * s1 * s2)).sqrt();
                        *dst = 2.0 * std::f32::consts::SQRT_2 * arg.asinh();
                    }
                }
            }
            1 => {
                for (i, dst) in out.iter_mut().enumerate().take(n_a) {
                    let (l1, s1) = (a[2 * i], a[2 * i + 1]);
                    let (l2, s2) = (b[2 * i], b[2 * i + 1]);
                    if !l1.is_finite()
                        || !s1.is_finite()
                        || !l2.is_finite()
                        || !s2.is_finite()
                        || s1 <= 0.0
                        || s2 <= 0.0
                    {
                        *dst = f32::NAN;
                    } else {
                        let dl = l1 - l2;
                        let ds = s1 - s2;
                        let arg = ((dl * dl + ds * ds) / (4.0 * s1 * s2)).sqrt();
                        *dst = std::f32::consts::SQRT_2 * arg.asinh();
                    }
                }
            }
            2 => {
                for i in 0..n_a {
                    let ai = &a[i * eff_dim..(i + 1) * eff_dim];
                    for j in 0..n_b {
                        let bj = &b[j * eff_dim..(j + 1) * eff_dim];
                        let mut sum_sq = 0.0f32;
                        for d in 0..eff_dim {
                            let diff = ai[d] - bj[d];
                            sum_sq += diff * diff;
                        }
                        out[i * n_b + j] = sum_sq.sqrt();
                    }
                }
            }
            _ => unreachable!(),
        }
        Ok(())
    }

    #[inline]
    fn spectral_interp_weights_f32(
        alpha: f32,
        interp_mode: u32,
        na_sq: f32,
        nb_sq: f32,
        dot_ab: f32,
    ) -> (f32, f32) {
        if alpha <= 0.0 {
            return (1.0, 0.0);
        }
        if alpha >= 1.0 {
            return (0.0, 1.0);
        }
        if interp_mode == 0 || na_sq <= 0.0 || nb_sq <= 0.0 {
            return (1.0 - alpha, alpha);
        }
        let na = na_sq.sqrt();
        let nb = nb_sq.sqrt();
        let r_interp = ((1.0 - alpha) * na.ln() + alpha * nb.ln()).exp();
        let cos_t = (dot_ab / (na * nb)).clamp(-1.0, 1.0);
        let theta = cos_t.acos();
        if theta < 1e-4 {
            let va = (1.0 - alpha) / na;
            let vb = alpha / nb;
            let n_mix = (va * va * na_sq + vb * vb * nb_sq + 2.0 * va * vb * dot_ab)
                .max(1e-30)
                .sqrt();
            let scale = r_interp / n_mix;
            (va * scale, vb * scale)
        } else if cos_t < -0.99 {
            (1.0 - alpha, alpha)
        } else {
            let sin_t = theta.sin();
            (
                r_interp * (((1.0 - alpha) * theta).sin() / sin_t) / na,
                r_interp * ((alpha * theta).sin() / sin_t) / nb,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn validate_spectral_align_batch(
        a: &[f32],
        b: &[f32],
        n_a: usize,
        n_b: usize,
        param0: usize,
        param1: usize,
        alpha: f32,
        op_code: u32,
        interp_mode: u32,
        flags: u32,
        out: &[f32],
    ) -> Result<u32, String> {
        if op_code > 3 {
            return Err(format!(
                "Invalid spectral_align_batch op_code {} (expected 0..=3)",
                op_code
            ));
        }
        let (need_a, need_b, need_out, work_items) = match op_code {
            0 => {
                if interp_mode > 1 {
                    return Err(format!(
                        "GPU walsh_deploy supports interp_mode 0 (linear) or 1 (polar_geodesic), got {}",
                        interp_mode
                    ));
                }
                if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
                    return Err("alpha must be finite and in [0.0, 1.0]".to_string());
                }
                let (rows, dim, k, blk) = (n_a, n_b, param0, param1);
                if rows == 0 || dim == 0 {
                    return Ok(0);
                }
                if blk < 2 || !blk.is_power_of_two() || !dim.is_multiple_of(blk) {
                    return Err(format!("Invalid Walsh block_size ({blk}) for dim ({dim})"));
                }
                if k == 0 || k > dim {
                    return Err(format!("Invalid top_k ({k}) for dim ({dim})"));
                }
                let rk = rows
                    .checked_mul(k)
                    .ok_or_else(|| "walsh_deploy coeff overflow".to_string())?;
                let na = k
                    .checked_add(rk)
                    .ok_or_else(|| "walsh_deploy a_buf overflow".to_string())?;
                let signs_len = if (flags & 1) != 0 { dim } else { 0 };
                let nb = rk
                    .checked_add(signs_len)
                    .ok_or_else(|| "walsh_deploy b_buf overflow".to_string())?;
                let out_n = rows
                    .checked_mul(dim)
                    .ok_or_else(|| "walsh_deploy out overflow".to_string())?;
                (na, nb, out_n, out_n)
            }
            1 => {
                if interp_mode > 1 {
                    return Err(format!(
                        "GPU dct2_deploy supports interp_mode 0 (linear) or 1 (polar_geodesic), got {}",
                        interp_mode
                    ));
                }
                if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
                    return Err("alpha must be finite and in [0.0, 1.0]".to_string());
                }
                let (rows, cols, mr, mc) = (n_a, n_b, param0, param1);
                if rows < 2 || cols < 2 || mr == 0 || mc == 0 || mr > rows || mc > cols {
                    return Err("Invalid dct2_deploy dimensions or mode counts".to_string());
                }
                let modes = mr
                    .checked_mul(mc)
                    .ok_or_else(|| "dct2_deploy modes overflow".to_string())?;
                let out_n = rows
                    .checked_mul(cols)
                    .ok_or_else(|| "dct2_deploy out overflow".to_string())?;
                (modes, modes, out_n, out_n)
            }
            2 => {
                let (ns, da, db) = (n_a, n_b, param0);
                if da == 0 || db == 0 {
                    return Err("procrustes_apply requires dim_a > 0 and dim_b > 0".to_string());
                }
                let na = ns
                    .checked_mul(da)
                    .ok_or_else(|| "procrustes_apply a overflow".to_string())?;
                let nb = da
                    .checked_mul(db)
                    .ok_or_else(|| "procrustes_apply b overflow".to_string())?;
                let out_n = ns
                    .checked_mul(db)
                    .ok_or_else(|| "procrustes_apply out overflow".to_string())?;
                (na, nb, out_n, out_n)
            }
            3 => {
                let ng = n_a.div_ceil(64);
                let out_n = ng
                    .checked_mul(2)
                    .ok_or_else(|| "isometry_partials out overflow".to_string())?;
                (n_a, n_a, out_n, n_a)
            }
            _ => unreachable!(),
        };
        if a.len() != need_a || b.len() != need_b || out.len() != need_out {
            return Err(format!(
                "spectral_align_batch shape mismatch (op={op_code}: a={} vs {need_a}, b={} vs {need_b}, out={} vs {need_out})",
                a.len(),
                b.len(),
                out.len()
            ));
        }
        checked_u32(work_items, "spectral_align_batch work_items")
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cpu_spectral_align_batch_into(
        a: &[f32],
        b: &[f32],
        n_a: usize,
        n_b: usize,
        param0: usize,
        param1: usize,
        alpha: f32,
        op_code: u32,
        interp_mode: u32,
        flags: u32,
        out: &mut [f32],
    ) -> Result<(), String> {
        let work_items = validate_spectral_align_batch(
            a,
            b,
            n_a,
            n_b,
            param0,
            param1,
            alpha,
            op_code,
            interp_mode,
            flags,
            out,
        )?;
        if work_items == 0 {
            return Ok(());
        }
        match op_code {
            0 => {
                let (rows, dim, k, blk) = (n_a, n_b, param0, param1);
                let scale = 1.0 / (blk as f32).sqrt();
                let has_signs = (flags & 1) != 0;
                for r in 0..rows {
                    let ca = &a[k + r * k..k + (r + 1) * k];
                    let cb = &b[r * k..(r + 1) * k];
                    let (wa, wb) = if interp_mode == 1 && alpha > 0.0 && alpha < 1.0 {
                        let mut na_sq = 0.0f32;
                        let mut nb_sq = 0.0f32;
                        let mut dot = 0.0f32;
                        for m in 0..k {
                            na_sq += ca[m] * ca[m];
                            nb_sq += cb[m] * cb[m];
                            dot += ca[m] * cb[m];
                        }
                        spectral_interp_weights_f32(alpha, 1, na_sq, nb_sq, dot)
                    } else if alpha <= 0.0 {
                        (1.0, 0.0)
                    } else if alpha >= 1.0 {
                        (0.0, 1.0)
                    } else {
                        (1.0 - alpha, alpha)
                    };
                    for c in 0..dim {
                        let b_id = c / blk;
                        let lc = c % blk;
                        let mut acc = 0.0f32;
                        for m in 0..k {
                            let mode_idx = (a[m] + 0.5) as usize;
                            if mode_idx / blk != b_id {
                                continue;
                            }
                            let li = mode_idx % blk;
                            let h = if ((lc & li).count_ones() & 1) == 0 {
                                1.0
                            } else {
                                -1.0
                            };
                            acc += (wa * ca[m] + wb * cb[m]) * h;
                        }
                        let s = if has_signs { b[rows * k + c] } else { 1.0 };
                        out[r * dim + c] = acc * scale * s;
                    }
                }
            }
            1 => {
                let (rows, cols, mr, mc) = (n_a, n_b, param0, param1);
                let num_modes = mr * mc;
                let (wa, wb) = if interp_mode == 1 && alpha > 0.0 && alpha < 1.0 {
                    let mut na_sq = 0.0f32;
                    let mut nb_sq = 0.0f32;
                    let mut dot = 0.0f32;
                    for t in 0..num_modes {
                        na_sq += a[t] * a[t];
                        nb_sq += b[t] * b[t];
                        dot += a[t] * b[t];
                    }
                    spectral_interp_weights_f32(alpha, 1, na_sq, nb_sq, dot)
                } else if alpha <= 0.0 {
                    (1.0, 0.0)
                } else if alpha >= 1.0 {
                    (0.0, 1.0)
                } else {
                    (1.0 - alpha, alpha)
                };
                let nr0 = 1.0 / (rows as f32).sqrt();
                let nrk = (2.0 / rows as f32).sqrt();
                let nc0 = 1.0 / (cols as f32).sqrt();
                let nck = (2.0 / cols as f32).sqrt();
                for r in 0..rows {
                    let pir = (std::f32::consts::PI / rows as f32) * (r as f32 + 0.5);
                    for c in 0..cols {
                        let pic = (std::f32::consts::PI / cols as f32) * (c as f32 + 0.5);
                        let mut acc = 0.0f32;
                        for m in 0..mr {
                            let br = (if m == 0 { nr0 } else { nrk }) * (pir * m as f32).cos();
                            let mut inner = 0.0f32;
                            for n in 0..mc {
                                let bc = (if n == 0 { nc0 } else { nck }) * (pic * n as f32).cos();
                                let coeff = wa * a[m * mc + n] + wb * b[m * mc + n];
                                inner += coeff * bc;
                            }
                            acc += br * inner;
                        }
                        out[r * cols + c] = acc;
                    }
                }
            }
            2 => {
                let (ns, da, db) = (n_a, n_b, param0);
                for row in 0..ns {
                    let a_row = &a[row * da..(row + 1) * da];
                    for col in 0..db {
                        let mut acc = 0.0f32;
                        for k in 0..da {
                            acc += a_row[k] * b[k * db + col];
                        }
                        out[row * db + col] = acc;
                    }
                }
            }
            3 => {
                let ng = n_a.div_ceil(64);
                for g in 0..ng {
                    let start = g * 64;
                    let end = (start + 64).min(n_a);
                    let mut d_sum = 0.0f32;
                    let mut r_sum = 0.0f32;
                    for i in start..end {
                        let diff = a[i] - b[i];
                        d_sum += diff * diff;
                        r_sum += a[i] * a[i];
                    }
                    out[g * 2] = d_sum;
                    out[g * 2 + 1] = r_sum;
                }
            }
            _ => unreachable!(),
        }
        Ok(())
    }
}

#[cfg(feature = "vulkan")]
pub mod vulkan {
    use crate::gpu::shaders::*;
    use crate::pga::PgaMotor;
    use ash::{vk, Device, Entry, Instance};
    use std::collections::HashMap;
    use std::ffi::CStr;
    use std::sync::Mutex;

    const WORKGROUP_SIZE_1D: u32 = 64;
    const MAX_STAGING_POOL_BUFFERS: usize = 16;
    const MAX_KERNEL_BINDINGS: u32 = 3;
    const MAX_PERSISTENT_BATCH_OPS: u32 = 64;

    /// Discovered Vulkan Compute Device.
    #[derive(Debug, Clone)]
    pub struct DiscoveredGpu {
        pub name: String,
        pub is_discrete: bool,
        pub driver_version: u32,
        pub api_version: u32,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum ComputeKernel {
        PgaTransform,
        VecAdd,
        Cl3Batch,
        PoincareBatch,
        CgaTransform,
        Rope,
        RmsNorm,
        SiluMul,
        Cl2Batch,
        QuatBatch,
        StaBatch,
        QuantLatticeBatch,
        ManifoldGridBatch,
        StatLatentBatch,
        SpectralAlignBatch,
    }

    struct KernelSpec {
        spirv: &'static [u8],
        binding_count: u32,
        push_constant_size: u32,
    }

    impl ComputeKernel {
        fn spec(self) -> KernelSpec {
            match self {
                Self::PgaTransform => KernelSpec {
                    spirv: PGA_TRANSFORM_SPV,
                    binding_count: 2,
                    push_constant_size: std::mem::size_of::<PgaTransformPushConstants>() as u32,
                },
                Self::VecAdd => KernelSpec {
                    spirv: VEC_ADD_SPV,
                    binding_count: 2,
                    push_constant_size: std::mem::size_of::<VecAddPushConstants>() as u32,
                },
                Self::Cl3Batch => KernelSpec {
                    spirv: GA_CL3_BATCH_SPV,
                    binding_count: 3,
                    push_constant_size: std::mem::size_of::<GaCl3BatchPushConstants>() as u32,
                },
                Self::PoincareBatch => KernelSpec {
                    spirv: POINCARE_MOBIUS_BATCH_SPV,
                    binding_count: 3,
                    push_constant_size: std::mem::size_of::<PoincareBatchPushConstants>() as u32,
                },
                Self::CgaTransform => KernelSpec {
                    spirv: CGA_TRANSFORM_SPV,
                    binding_count: 2,
                    push_constant_size: std::mem::size_of::<CgaTransformPushConstants>() as u32,
                },
                Self::Rope => KernelSpec {
                    spirv: ROPE_SPV,
                    binding_count: 1,
                    push_constant_size: std::mem::size_of::<RopePushConstants>() as u32,
                },
                Self::RmsNorm => KernelSpec {
                    spirv: RMSNORM_SPV,
                    binding_count: 3,
                    push_constant_size: std::mem::size_of::<RmsNormPushConstants>() as u32,
                },
                Self::SiluMul => KernelSpec {
                    spirv: SILU_MUL_SPV,
                    binding_count: 3,
                    push_constant_size: std::mem::size_of::<SiluMulPushConstants>() as u32,
                },
                Self::Cl2Batch => KernelSpec {
                    spirv: CL2_BATCH_SPV,
                    binding_count: 3,
                    push_constant_size: std::mem::size_of::<Cl2BatchPushConstants>() as u32,
                },
                Self::QuatBatch => KernelSpec {
                    spirv: QUAT_BATCH_SPV,
                    binding_count: 3,
                    push_constant_size: std::mem::size_of::<QuatBatchPushConstants>() as u32,
                },
                Self::StaBatch => KernelSpec {
                    spirv: STA_BATCH_SPV,
                    binding_count: 2,
                    push_constant_size: std::mem::size_of::<StaBatchPushConstants>() as u32,
                },
                Self::QuantLatticeBatch => KernelSpec {
                    spirv: QUANT_LATTICE_BATCH_SPV,
                    binding_count: 2,
                    push_constant_size: std::mem::size_of::<QuantLatticeBatchPushConstants>()
                        as u32,
                },
                Self::ManifoldGridBatch => KernelSpec {
                    spirv: MANIFOLD_GRID_BATCH_SPV,
                    binding_count: 2,
                    push_constant_size: std::mem::size_of::<ManifoldGridBatchPushConstants>()
                        as u32,
                },
                Self::StatLatentBatch => KernelSpec {
                    spirv: STAT_LATENT_BATCH_SPV,
                    binding_count: 3,
                    push_constant_size: std::mem::size_of::<StatLatentBatchPushConstants>() as u32,
                },
                Self::SpectralAlignBatch => KernelSpec {
                    spirv: SPECTRAL_ALIGN_BATCH_SPV,
                    binding_count: 3,
                    push_constant_size: std::mem::size_of::<SpectralAlignBatchPushConstants>()
                        as u32,
                },
            }
        }
    }

    /// RAII guard preventing `vk::Instance` leaks on early errors during probe/init.
    struct InstanceGuard(Option<Instance>);

    impl Drop for InstanceGuard {
        fn drop(&mut self) {
            if let Some(instance) = self.0.take() {
                unsafe {
                    instance.destroy_instance(None);
                }
            }
        }
    }

    /// RAII guard preventing `vk::Device` leaks on early errors during runtime creation.
    struct DeviceGuard(Option<Device>);

    impl Drop for DeviceGuard {
        fn drop(&mut self) {
            if let Some(device) = self.0.take() {
                unsafe {
                    device.destroy_device(None);
                }
            }
        }
    }

    /// RAII guard ensuring partially constructed buffer/memory pairs are cleaned up on error.
    struct PartialBufferGuard<'a> {
        device: &'a Device,
        buffer: Option<vk::Buffer>,
        memory: Option<vk::DeviceMemory>,
    }

    impl Drop for PartialBufferGuard<'_> {
        fn drop(&mut self) {
            unsafe {
                if let Some(buf) = self.buffer.take() {
                    self.device.destroy_buffer(buf, None);
                }
                if let Some(mem) = self.memory.take() {
                    self.device.free_memory(mem, None);
                }
            }
        }
    }

    /// RAII guard ensuring temporary pipeline construction objects never leak on failure.
    struct PipelineBuildGuard<'a> {
        device: &'a Device,
        desc_layout: Option<vk::DescriptorSetLayout>,
        pipeline_layout: Option<vk::PipelineLayout>,
        shader_module: Option<vk::ShaderModule>,
    }

    impl Drop for PipelineBuildGuard<'_> {
        fn drop(&mut self) {
            unsafe {
                if let Some(module) = self.shader_module.take() {
                    self.device.destroy_shader_module(module, None);
                }
                if let Some(layout) = self.pipeline_layout.take() {
                    self.device.destroy_pipeline_layout(layout, None);
                }
                if let Some(layout) = self.desc_layout.take() {
                    self.device.destroy_descriptor_set_layout(layout, None);
                }
            }
        }
    }

    /// Cached compiled Vulkan compute pipeline and associated layouts.
    #[derive(Clone, Copy)]
    struct VulkanComputePipeline {
        desc_layout: vk::DescriptorSetLayout,
        pipeline_layout: vk::PipelineLayout,
        pipeline: vk::Pipeline,
    }

    impl VulkanComputePipeline {
        fn build(
            ctx: &GpuComputeContext,
            pipeline_cache: vk::PipelineCache,
            spec: &KernelSpec,
        ) -> Result<Self, String> {
            let mut guard = PipelineBuildGuard {
                device: &ctx.device,
                desc_layout: None,
                pipeline_layout: None,
                shader_module: None,
            };

            let bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = (0..spec.binding_count)
                .map(|binding| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(binding)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();

            let desc_layout = unsafe {
                ctx.device
                    .create_descriptor_set_layout(
                        &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                        None,
                    )
                    .map_err(|e| format!("vkCreateDescriptorSetLayout failed: {}", e))?
            };
            guard.desc_layout = Some(desc_layout);

            let push_range = vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(spec.push_constant_size);
            let set_layouts = [desc_layout];
            let push_ranges = [push_range];

            let pipeline_layout = unsafe {
                ctx.device
                    .create_pipeline_layout(
                        &vk::PipelineLayoutCreateInfo::default()
                            .set_layouts(&set_layouts)
                            .push_constant_ranges(&push_ranges),
                        None,
                    )
                    .map_err(|e| format!("vkCreatePipelineLayout failed: {}", e))?
            };
            guard.pipeline_layout = Some(pipeline_layout);

            let shader_module = ctx.create_shader_module(spec.spirv)?;
            guard.shader_module = Some(shader_module);

            let stage_info = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(shader_module)
                .name(c"main");
            let pipe_info = vk::ComputePipelineCreateInfo::default()
                .stage(stage_info)
                .layout(pipeline_layout);

            let pipeline = unsafe {
                ctx.device
                    .create_compute_pipelines(pipeline_cache, &[pipe_info], None)
                    .map_err(|(_, e)| format!("vkCreateComputePipelines failed: {:?}", e))?[0]
            };

            // Shader module is no longer needed once the compute pipeline is compiled.
            if let Some(module) = guard.shader_module.take() {
                unsafe {
                    ctx.device.destroy_shader_module(module, None);
                }
            }
            let pipeline_layout = guard.pipeline_layout.take().unwrap();
            let desc_layout = guard.desc_layout.take().unwrap();

            Ok(Self {
                desc_layout,
                pipeline_layout,
                pipeline,
            })
        }

        fn destroy(self, device: &Device) {
            unsafe {
                device.destroy_pipeline(self.pipeline, None);
                device.destroy_pipeline_layout(self.pipeline_layout, None);
                device.destroy_descriptor_set_layout(self.desc_layout, None);
            }
        }
    }

    struct PooledBuffer {
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        capacity: vk::DeviceSize,
    }

    /// Handle to a persistent Vulkan VRAM buffer (`DEVICE_LOCAL` on discrete GPUs,
    /// coherent zero-copy memory on UMA/APUs). Release via `GpuComputeContext::destroy_persistent_f32`.
    pub struct VulkanRawBuffer {
        pub buffer: vk::Buffer,
        pub memory: vk::DeviceMemory,
        pub len: usize,
        pub byte_size: vk::DeviceSize,
        pub is_device_local: bool,
    }

    /// Reusable Vulkan buffer pool supporting both host-visible staging (`device_local = false`)
    /// and pure VRAM (`DEVICE_LOCAL`, `device_local = true`) for discrete GPUs.
    struct StagingBufferPool {
        free: Vec<PooledBuffer>,
        device_local: bool,
    }

    impl StagingBufferPool {
        fn new(device_local: bool) -> Self {
            Self {
                free: Vec::with_capacity(MAX_STAGING_POOL_BUFFERS),
                device_local,
            }
        }

        fn acquire(
            &mut self,
            ctx: &GpuComputeContext,
            required_size: vk::DeviceSize,
        ) -> Result<PooledBuffer, String> {
            // Best-fit reuse: pick the smallest pooled buffer that fits `required_size`.
            if let Some((idx, _)) = self
                .free
                .iter()
                .enumerate()
                .filter(|(_, b)| b.capacity >= required_size)
                .min_by_key(|(_, b)| b.capacity)
            {
                return Ok(self.free.swap_remove(idx));
            }

            // Evict the smallest idle buffer when capping pool residency.
            if self.free.len() >= MAX_STAGING_POOL_BUFFERS {
                if let Some((min_idx, _)) =
                    self.free.iter().enumerate().min_by_key(|(_, b)| b.capacity)
                {
                    let evicted = self.free.swap_remove(min_idx);
                    unsafe {
                        ctx.device.destroy_buffer(evicted.buffer, None);
                        ctx.device.free_memory(evicted.memory, None);
                    }
                }
            }

            let usage = vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST;
            let (buffer, memory) = if self.device_local {
                ctx.create_buffer(required_size, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                    .or_else(|_| {
                        ctx.create_buffer(
                            required_size,
                            usage,
                            vk::MemoryPropertyFlags::HOST_VISIBLE
                                | vk::MemoryPropertyFlags::HOST_COHERENT,
                        )
                    })?
            } else {
                ctx.create_buffer(
                    required_size,
                    usage,
                    vk::MemoryPropertyFlags::HOST_VISIBLE
                        | vk::MemoryPropertyFlags::HOST_COHERENT
                        | vk::MemoryPropertyFlags::HOST_CACHED,
                )
                .or_else(|_| {
                    ctx.create_buffer(
                        required_size,
                        usage,
                        vk::MemoryPropertyFlags::HOST_VISIBLE
                            | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )
                })?
            };
            Ok(PooledBuffer {
                buffer,
                memory,
                capacity: required_size,
            })
        }

        fn release_all(&mut self, buffers: &mut Vec<PooledBuffer>) {
            self.free.append(buffers);
        }

        fn destroy_all(&mut self, device: &Device) {
            unsafe {
                for buf in self.free.drain(..) {
                    device.destroy_buffer(buf.buffer, None);
                    device.free_memory(buf.memory, None);
                }
            }
        }
    }

    /// Scoped lease guard returning acquired staging buffers to `StagingBufferPool` on exit.
    struct StagingLeaseGuard<'a> {
        pool: &'a mut StagingBufferPool,
        leased: Vec<PooledBuffer>,
    }

    impl Drop for StagingLeaseGuard<'_> {
        fn drop(&mut self) {
            self.pool.release_all(&mut self.leased);
        }
    }

    struct GpuRuntimeState {
        pipeline_cache: vk::PipelineCache,
        pipelines: HashMap<ComputeKernel, VulkanComputePipeline>,
        staging_pool: StagingBufferPool,
        device_pool: StagingBufferPool,
        cmd_pool: vk::CommandPool,
        cmd_buf: vk::CommandBuffer,
        desc_pool: vk::DescriptorPool,
        fence: vk::Fence,
        pending_ops: u32,
    }

    impl GpuRuntimeState {
        fn init(device: &Device, queue_family_index: u32) -> Result<Self, String> {
            let pipeline_cache = unsafe {
                device
                    .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
                    .map_err(|e| format!("vkCreatePipelineCache failed: {}", e))?
            };

            let cmd_pool = unsafe {
                device
                    .create_command_pool(
                        &vk::CommandPoolCreateInfo::default()
                            .queue_family_index(queue_family_index),
                        None,
                    )
                    .map_err(|e| {
                        device.destroy_pipeline_cache(pipeline_cache, None);
                        format!("vkCreateCommandPool failed: {}", e)
                    })?
            };

            let cmd_buf = match unsafe {
                device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(cmd_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
            } {
                Ok(bufs) => bufs[0],
                Err(e) => {
                    unsafe {
                        device.destroy_command_pool(cmd_pool, None);
                        device.destroy_pipeline_cache(pipeline_cache, None);
                    }
                    return Err(format!("vkAllocateCommandBuffers failed: {}", e));
                }
            };

            let pool_size = vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(MAX_KERNEL_BINDINGS * MAX_PERSISTENT_BATCH_OPS);
            let pool_sizes = [pool_size];
            let desc_pool = match unsafe {
                device.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(MAX_PERSISTENT_BATCH_OPS)
                        .pool_sizes(&pool_sizes),
                    None,
                )
            } {
                Ok(pool) => pool,
                Err(e) => {
                    unsafe {
                        device.destroy_command_pool(cmd_pool, None);
                        device.destroy_pipeline_cache(pipeline_cache, None);
                    }
                    return Err(format!("vkCreateDescriptorPool failed: {}", e));
                }
            };

            let fence = match unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            {
                Ok(f) => f,
                Err(e) => {
                    unsafe {
                        device.destroy_descriptor_pool(desc_pool, None);
                        device.destroy_command_pool(cmd_pool, None);
                        device.destroy_pipeline_cache(pipeline_cache, None);
                    }
                    return Err(format!("vkCreateFence failed: {}", e));
                }
            };

            Ok(Self {
                pipeline_cache,
                pipelines: HashMap::with_capacity(8),
                staging_pool: StagingBufferPool::new(false),
                device_pool: StagingBufferPool::new(true),
                cmd_pool,
                cmd_buf,
                desc_pool,
                fence,
                pending_ops: 0,
            })
        }

        fn destroy(&mut self, device: &Device) {
            unsafe {
                self.device_pool.destroy_all(device);
                self.staging_pool.destroy_all(device);
                for (_, pipe) in self.pipelines.drain() {
                    pipe.destroy(device);
                }
                if self.pipeline_cache != vk::PipelineCache::null() {
                    device.destroy_pipeline_cache(self.pipeline_cache, None);
                    self.pipeline_cache = vk::PipelineCache::null();
                }
                if self.fence != vk::Fence::null() {
                    device.destroy_fence(self.fence, None);
                    self.fence = vk::Fence::null();
                }
                if self.desc_pool != vk::DescriptorPool::null() {
                    device.destroy_descriptor_pool(self.desc_pool, None);
                    self.desc_pool = vk::DescriptorPool::null();
                }
                if self.cmd_pool != vk::CommandPool::null() {
                    device.destroy_command_pool(self.cmd_pool, None);
                    self.cmd_pool = vk::CommandPool::null();
                }
            }
        }
    }

    enum BufferSlot<'a> {
        /// Read-only device input buffer. Any tail beyond `data.len()` up to `size` is zeroed.
        ReadOnly {
            data: &'a [u8],
            size: vk::DeviceSize,
        },
        /// In-place read-write buffer copied before execution and overwritten on completion.
        InOut(&'a mut [u8]),
        /// Output buffer filled with GPU results on completion.
        WriteOnly(&'a mut [u8]),
    }

    impl BufferSlot<'_> {
        fn byte_len(&self) -> Result<vk::DeviceSize, String> {
            let bytes = match self {
                Self::ReadOnly { size, .. } => return Ok(*size),
                Self::InOut(slice) => slice.len(),
                Self::WriteOnly(slice) => slice.len(),
            };
            vk::DeviceSize::try_from(bytes)
                .map_err(|_| format!("Buffer size {} exceeds vk::DeviceSize", bytes))
        }
    }

    fn checked_buffer_size<T>(len: usize) -> Result<vk::DeviceSize, String> {
        let elem_size = std::mem::size_of::<T>();
        let total = len.checked_mul(elem_size).ok_or_else(|| {
            format!(
                "Vulkan buffer byte size overflow for len={} and elem_size={}",
                len, elem_size
            )
        })?;
        vk::DeviceSize::try_from(total)
            .map_err(|_| format!("Buffer size {} exceeds vk::DeviceSize", total))
    }

    fn checked_u32(val: usize, label: &str) -> Result<u32, String> {
        u32::try_from(val)
            .map_err(|_| format!("{} ({}) exceeds u32 GPU dispatch limit", label, val))
    }

    /// Minimal zero-dependency Vulkan Compute Context with cached pipelines and staging pool.
    pub struct GpuComputeContext {
        pub entry: Entry,
        pub instance: Instance,
        pub physical_device: vk::PhysicalDevice,
        pub device: Device,
        pub compute_queue: vk::Queue,
        pub queue_family_index: u32,
        is_discrete: bool,
        runtime: Mutex<GpuRuntimeState>,
    }

    impl GpuComputeContext {
        fn create_vulkan_instance() -> Result<(Entry, InstanceGuard), String> {
            let entry =
                unsafe { Entry::load().map_err(|e| format!("Vulkan loader error: {}", e))? };
            let app_info =
                vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 1, 0));
            let instance =
                crate::gpu::universal::vulkan_introspect::create_portable_vulkan_instance(
                    &entry, &app_info,
                )?;
            Ok((entry, InstanceGuard(Some(instance))))
        }

        /// Probes host for available Vulkan devices.
        pub fn probe_devices() -> Result<Vec<DiscoveredGpu>, String> {
            let (_entry, instance_guard) = Self::create_vulkan_instance()?;
            let instance = instance_guard.0.as_ref().unwrap();

            let pdevices = unsafe {
                instance
                    .enumerate_physical_devices()
                    .map_err(|e| format!("Failed to enumerate physical devices: {}", e))?
            };

            let mut list = Vec::with_capacity(pdevices.len());
            for pdev in pdevices {
                let props = unsafe { instance.get_physical_device_properties(pdev) };
                let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                    .to_string_lossy()
                    .into_owned();
                let is_discrete = props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
                list.push(DiscoveredGpu {
                    name,
                    is_discrete,
                    driver_version: props.driver_version,
                    api_version: props.api_version,
                });
            }

            Ok(list)
        }

        /// Initializes compute context targeting preferred GPU (preferring discrete if available).
        pub fn init_compute() -> Result<Self, String> {
            let (entry, mut instance_guard) = Self::create_vulkan_instance()?;
            let instance = instance_guard.0.as_ref().unwrap();

            let pdevices = unsafe {
                instance
                    .enumerate_physical_devices()
                    .map_err(|e| format!("Failed to enumerate physical devices: {}", e))?
            };

            if pdevices.is_empty() {
                return Err("No Vulkan physical devices found".into());
            }

            let find_compute_queue = |pdev: vk::PhysicalDevice| -> Option<u32> {
                let qprops = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
                qprops
                    .iter()
                    .position(|p| p.queue_flags.contains(vk::QueueFlags::COMPUTE))
                    .map(|idx| idx as u32)
            };

            let (selected_pdev, queue_family_index) = pdevices
                .iter()
                .copied()
                .filter_map(|pdev| {
                    let props = unsafe { instance.get_physical_device_properties(pdev) };
                    if props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU {
                        find_compute_queue(pdev).map(|q| (pdev, q))
                    } else {
                        None
                    }
                })
                .next()
                .or_else(|| {
                    pdevices
                        .iter()
                        .copied()
                        .find_map(|pdev| find_compute_queue(pdev).map(|q| (pdev, q)))
                })
                .ok_or_else(|| {
                    "No Vulkan physical device with a compute queue family found".to_string()
                })?;

            let priorities = [1.0f32];
            let queue_create_info = vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family_index)
                .queue_priorities(&priorities);
            let port_subset = c"VK_KHR_portability_subset";
            let has_portability_subset =
                unsafe { instance.enumerate_device_extension_properties(selected_pdev) }
                    .map(|exts| {
                        exts.iter().any(|ext| {
                            (unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) }) == port_subset
                        })
                    })
                    .unwrap_or(false);
            let dev_ext_ptrs = [port_subset.as_ptr()];
            let mut dev_create_info = vk::DeviceCreateInfo::default()
                .queue_create_infos(std::slice::from_ref(&queue_create_info));
            if has_portability_subset {
                dev_create_info = dev_create_info.enabled_extension_names(&dev_ext_ptrs);
            }

            let device = unsafe {
                instance
                    .create_device(selected_pdev, &dev_create_info, None)
                    .map_err(|e| format!("vkCreateDevice failed: {}", e))?
            };
            let mut device_guard = DeviceGuard(Some(device));
            let runtime =
                GpuRuntimeState::init(device_guard.0.as_ref().unwrap(), queue_family_index)?;
            let compute_queue = unsafe {
                device_guard
                    .0
                    .as_ref()
                    .unwrap()
                    .get_device_queue(queue_family_index, 0)
            };

            let dev_props = unsafe { instance.get_physical_device_properties(selected_pdev) };
            let is_discrete = dev_props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
            let device = device_guard.0.take().unwrap();
            let instance = instance_guard.0.take().unwrap();

            Ok(Self {
                entry,
                instance,
                physical_device: selected_pdev,
                device,
                compute_queue,
                queue_family_index,
                is_discrete,
                runtime: Mutex::new(runtime),
            })
        }

        /// Returns the number of compute pipelines currently cached on this context.
        pub fn cached_pipeline_count(&self) -> usize {
            self.runtime
                .lock()
                .map(|rt| rt.pipelines.len())
                .unwrap_or(0)
        }

        /// Creates a shader module from SPIR-V byte slice.
        pub fn create_shader_module(&self, spirv_bytes: &[u8]) -> Result<vk::ShaderModule, String> {
            if spirv_bytes.is_empty() || !spirv_bytes.len().is_multiple_of(4) {
                return Err(format!(
                    "SPIR-V byte length ({}) must be non-zero and a multiple of 4",
                    spirv_bytes.len()
                ));
            }
            let mut words = Vec::<u32>::with_capacity(spirv_bytes.len() / 4);
            for chunk in spirv_bytes.chunks_exact(4) {
                words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            let info = vk::ShaderModuleCreateInfo::default().code(&words);
            unsafe {
                self.device
                    .create_shader_module(&info, None)
                    .map_err(|e| format!("vkCreateShaderModule failed: {}", e))
            }
        }

        /// Finds a host or device memory type satisfying filter flags and properties.
        pub fn find_memory_type(
            &self,
            type_filter: u32,
            properties: vk::MemoryPropertyFlags,
        ) -> Result<u32, String> {
            let mem_props = unsafe {
                self.instance
                    .get_physical_device_memory_properties(self.physical_device)
            };
            for (i, mem_type) in mem_props.memory_types[..mem_props.memory_type_count as usize]
                .iter()
                .enumerate()
            {
                if (type_filter & (1 << i)) != 0
                    && (mem_type.property_flags & properties) == properties
                {
                    return Ok(i as u32);
                }
            }
            Err("Failed to find suitable memory type".into())
        }

        /// Allocates a GPU buffer with dedicated memory, cleaning up safely on partial failure.
        pub fn create_buffer(
            &self,
            size: vk::DeviceSize,
            usage: vk::BufferUsageFlags,
            properties: vk::MemoryPropertyFlags,
        ) -> Result<(vk::Buffer, vk::DeviceMemory), String> {
            let mut guard = PartialBufferGuard {
                device: &self.device,
                buffer: None,
                memory: None,
            };

            let buffer_info = vk::BufferCreateInfo::default()
                .size(size)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);

            let buffer = unsafe {
                self.device
                    .create_buffer(&buffer_info, None)
                    .map_err(|e| format!("vkCreateBuffer failed: {}", e))?
            };
            guard.buffer = Some(buffer);

            let mem_reqs = unsafe { self.device.get_buffer_memory_requirements(buffer) };
            let mem_type_index = self.find_memory_type(mem_reqs.memory_type_bits, properties)?;

            let alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(mem_reqs.size)
                .memory_type_index(mem_type_index);

            let memory = unsafe {
                self.device
                    .allocate_memory(&alloc_info, None)
                    .map_err(|e| format!("vkAllocateMemory failed: {}", e))?
            };
            guard.memory = Some(memory);

            unsafe {
                self.device
                    .bind_buffer_memory(buffer, memory, 0)
                    .map_err(|e| format!("vkBindBufferMemory failed: {}", e))?;
            }

            Ok((guard.buffer.take().unwrap(), guard.memory.take().unwrap()))
        }

        fn upload_slot(
            &self,
            memory: vk::DeviceMemory,
            size: vk::DeviceSize,
            slot: &BufferSlot<'_>,
        ) -> Result<(), String> {
            let (src, pad_to_size) = match slot {
                BufferSlot::ReadOnly { data, .. } => (*data, true),
                BufferSlot::InOut(slice) => (&**slice, false),
                BufferSlot::WriteOnly(_) => return Ok(()),
            };

            unsafe {
                let ptr = self
                    .device
                    .map_memory(memory, 0, size, vk::MemoryMapFlags::empty())
                    .map_err(|e| format!("vkMapMemory upload failed: {}", e))?
                    as *mut u8;

                let copy_len = src.len().min(size as usize);
                if copy_len > 0 {
                    std::ptr::copy_nonoverlapping(src.as_ptr(), ptr, copy_len);
                }
                if pad_to_size && copy_len < size as usize {
                    std::ptr::write_bytes(ptr.add(copy_len), 0, size as usize - copy_len);
                }

                self.device.unmap_memory(memory);
            }
            Ok(())
        }

        fn readback_slot(
            &self,
            memory: vk::DeviceMemory,
            size: vk::DeviceSize,
            slot: &mut BufferSlot<'_>,
        ) -> Result<(), String> {
            let dst = match slot {
                BufferSlot::InOut(slice) | BufferSlot::WriteOnly(slice) => slice,
                BufferSlot::ReadOnly { .. } => return Ok(()),
            };

            unsafe {
                let ptr = self
                    .device
                    .map_memory(memory, 0, size, vk::MemoryMapFlags::empty())
                    .map_err(|e| format!("vkMapMemory readback failed: {}", e))?
                    as *const u8;
                std::ptr::copy_nonoverlapping(ptr, dst.as_mut_ptr(), dst.len());
                self.device.unmap_memory(memory);
            }
            Ok(())
        }

        fn execute_kernel(
            &self,
            kernel: ComputeKernel,
            slots: &mut [BufferSlot<'_>],
            push_constants: &[u8],
            workgroups: [u32; 3],
        ) -> Result<(), String> {
            let spec = kernel.spec();
            if slots.len() != spec.binding_count as usize {
                return Err(format!(
                    "Kernel {:?} expects {} buffer bindings, got {}",
                    kernel,
                    spec.binding_count,
                    slots.len()
                ));
            }
            if push_constants.len() != spec.push_constant_size as usize {
                return Err(format!(
                    "Kernel {:?} expects {} push-constant bytes, got {}",
                    kernel,
                    spec.push_constant_size,
                    push_constants.len()
                ));
            }

            let mut slot_sizes = Vec::with_capacity(slots.len());
            for slot in slots.iter() {
                let size = slot.byte_len()?;
                if size == 0 {
                    return Err("Zero-byte Vulkan buffer dispatch is invalid".into());
                }
                slot_sizes.push(size);
            }

            let mut rt_guard = self
                .runtime
                .lock()
                .map_err(|_| "GPU runtime mutex poisoned".to_string())?;
            let rt = &mut *rt_guard;
            self.flush_persistent_locked(rt)?;

            let pipe = if let Some(&existing) = rt.pipelines.get(&kernel) {
                existing
            } else {
                let created = VulkanComputePipeline::build(self, rt.pipeline_cache, &spec)?;
                rt.pipelines.insert(kernel, created);
                created
            };

            let mut lease = StagingLeaseGuard {
                pool: &mut rt.staging_pool,
                leased: Vec::with_capacity(slots.len()),
            };
            let mut dev_lease = StagingLeaseGuard {
                pool: &mut rt.device_pool,
                leased: Vec::with_capacity(if self.is_discrete { slots.len() } else { 0 }),
            };
            for &size in &slot_sizes {
                lease.leased.push(lease.pool.acquire(self, size)?);
                if self.is_discrete {
                    dev_lease.leased.push(dev_lease.pool.acquire(self, size)?);
                }
            }

            for ((buf, &size), slot) in lease.leased.iter().zip(&slot_sizes).zip(slots.iter()) {
                self.upload_slot(buf.memory, size, slot)?;
            }

            unsafe {
                self.device
                    .reset_descriptor_pool(rt.desc_pool, vk::DescriptorPoolResetFlags::empty())
                    .map_err(|e| format!("vkResetDescriptorPool failed: {}", e))?;
            }

            let set_layouts = [pipe.desc_layout];
            let desc_alloc_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(rt.desc_pool)
                .set_layouts(&set_layouts);
            let desc_set = unsafe {
                self.device
                    .allocate_descriptor_sets(&desc_alloc_info)
                    .map_err(|e| format!("vkAllocateDescriptorSets failed: {}", e))?[0]
            };

            let active_buffers = if self.is_discrete {
                &dev_lease.leased
            } else {
                &lease.leased
            };
            let buf_infos: Vec<vk::DescriptorBufferInfo> = active_buffers
                .iter()
                .zip(&slot_sizes)
                .map(|(buf, &size)| {
                    vk::DescriptorBufferInfo::default()
                        .buffer(buf.buffer)
                        .offset(0)
                        .range(size)
                })
                .collect();

            let writes: Vec<vk::WriteDescriptorSet<'_>> = buf_infos
                .iter()
                .enumerate()
                .map(|(binding, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(desc_set)
                        .dst_binding(binding as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(std::slice::from_ref(info))
                })
                .collect();

            unsafe {
                self.device.update_descriptor_sets(&writes, &[]);

                self.device
                    .reset_command_pool(rt.cmd_pool, vk::CommandPoolResetFlags::empty())
                    .map_err(|e| format!("vkResetCommandPool failed: {}", e))?;

                self.device
                    .begin_command_buffer(
                        rt.cmd_buf,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .map_err(|e| format!("vkBeginCommandBuffer failed: {}", e))?;

                if self.is_discrete {
                    // Discrete GPU path: DMA H2D into DEVICE_LOCAL VRAM so non-coalesced
                    // stride-3/stride-8 shaders run inside GDDR6/HBM instead of over PCIe.
                    let h2d_barrier = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::HOST_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                    self.device.cmd_pipeline_barrier(
                        rt.cmd_buf,
                        vk::PipelineStageFlags::HOST,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[h2d_barrier],
                        &[],
                        &[],
                    );
                    for i in 0..slots.len() {
                        if !matches!(slots[i], BufferSlot::WriteOnly(_)) {
                            let region = vk::BufferCopy::default().size(slot_sizes[i]);
                            self.device.cmd_copy_buffer(
                                rt.cmd_buf,
                                lease.leased[i].buffer,
                                dev_lease.leased[i].buffer,
                                &[region],
                            );
                        }
                    }
                    let pre_compute = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(
                            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                        );
                    self.device.cmd_pipeline_barrier(
                        rt.cmd_buf,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[pre_compute],
                        &[],
                        &[],
                    );
                } else {
                    // UMA/APU zero-copy path: bind host-coherent memory directly.
                    let pre_barrier = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::HOST_WRITE)
                        .dst_access_mask(
                            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                        );
                    self.device.cmd_pipeline_barrier(
                        rt.cmd_buf,
                        vk::PipelineStageFlags::HOST,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[pre_barrier],
                        &[],
                        &[],
                    );
                }

                self.device.cmd_bind_pipeline(
                    rt.cmd_buf,
                    vk::PipelineBindPoint::COMPUTE,
                    pipe.pipeline,
                );
                self.device.cmd_bind_descriptor_sets(
                    rt.cmd_buf,
                    vk::PipelineBindPoint::COMPUTE,
                    pipe.pipeline_layout,
                    0,
                    &[desc_set],
                    &[],
                );
                self.device.cmd_push_constants(
                    rt.cmd_buf,
                    pipe.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_constants,
                );
                self.device
                    .cmd_dispatch(rt.cmd_buf, workgroups[0], workgroups[1], workgroups[2]);

                if self.is_discrete {
                    let post_compute = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                    self.device.cmd_pipeline_barrier(
                        rt.cmd_buf,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[post_compute],
                        &[],
                        &[],
                    );
                    for i in 0..slots.len() {
                        if !matches!(slots[i], BufferSlot::ReadOnly { .. }) {
                            let region = vk::BufferCopy::default().size(slot_sizes[i]);
                            self.device.cmd_copy_buffer(
                                rt.cmd_buf,
                                dev_lease.leased[i].buffer,
                                lease.leased[i].buffer,
                                &[region],
                            );
                        }
                    }
                    let d2h_barrier = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::HOST_READ);
                    self.device.cmd_pipeline_barrier(
                        rt.cmd_buf,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::HOST,
                        vk::DependencyFlags::empty(),
                        &[d2h_barrier],
                        &[],
                        &[],
                    );
                } else {
                    let post_barrier = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::HOST_READ);
                    self.device.cmd_pipeline_barrier(
                        rt.cmd_buf,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::HOST,
                        vk::DependencyFlags::empty(),
                        &[post_barrier],
                        &[],
                        &[],
                    );
                }
                self.device
                    .end_command_buffer(rt.cmd_buf)
                    .map_err(|e| format!("vkEndCommandBuffer failed: {}", e))?;

                self.device
                    .reset_fences(&[rt.fence])
                    .map_err(|e| format!("vkResetFences failed: {}", e))?;

                let cmd_bufs = [rt.cmd_buf];
                let submit_info = vk::SubmitInfo::default().command_buffers(&cmd_bufs);
                self.device
                    .queue_submit(self.compute_queue, &[submit_info], rt.fence)
                    .map_err(|e| format!("vkQueueSubmit failed: {}", e))?;

                if let Err(e) = self.device.wait_for_fences(&[rt.fence], true, u64::MAX) {
                    let _ = self.device.device_wait_idle();
                    return Err(format!("vkWaitForFences failed: {}", e));
                }
            }

            for ((buf, &size), slot) in lease.leased.iter().zip(&slot_sizes).zip(slots.iter_mut()) {
                self.readback_slot(buf.memory, size, slot)?;
            }

            Ok(())
        }

        /// Allocate a zero-initialized persistent Vulkan buffer (`DEVICE_LOCAL` on discrete GPUs,
        /// coherent host-visible memory on UMA/APUs) for repeated chained dispatches.
        pub fn alloc_persistent_f32(&self, len: usize) -> Result<VulkanRawBuffer, String> {
            let alloc_len = len.max(1);
            let byte_size = checked_buffer_size::<f32>(alloc_len)?;
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST;
            let (buffer, memory, is_device_local) = if self.is_discrete {
                match self.create_buffer(byte_size, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL) {
                    Ok((b, m)) => (b, m, true),
                    Err(_) => {
                        let (b, m) = self.create_buffer(
                            byte_size,
                            usage,
                            vk::MemoryPropertyFlags::HOST_VISIBLE
                                | vk::MemoryPropertyFlags::HOST_COHERENT,
                        )?;
                        (b, m, false)
                    }
                }
            } else {
                let (b, m) = self
                    .create_buffer(
                        byte_size,
                        usage,
                        vk::MemoryPropertyFlags::HOST_VISIBLE
                            | vk::MemoryPropertyFlags::HOST_COHERENT
                            | vk::MemoryPropertyFlags::HOST_CACHED,
                    )
                    .or_else(|_| {
                        self.create_buffer(
                            byte_size,
                            usage,
                            vk::MemoryPropertyFlags::HOST_VISIBLE
                                | vk::MemoryPropertyFlags::HOST_COHERENT,
                        )
                    })?;
                (b, m, false)
            };

            let raw = VulkanRawBuffer {
                buffer,
                memory,
                len,
                byte_size,
                is_device_local,
            };

            // Deterministic zero-initialization matching SmartCudaBuffer::alloc_zeros and host Vec.
            if is_device_local {
                let mut rt_guard = self
                    .runtime
                    .lock()
                    .map_err(|_| "GPU runtime mutex poisoned".to_string())?;
                let rt = &mut *rt_guard;
                let init_res = (|| -> Result<(), String> {
                    self.flush_persistent_locked(rt)?;
                    unsafe {
                        self.device
                            .reset_command_pool(rt.cmd_pool, vk::CommandPoolResetFlags::empty())
                            .map_err(|e| format!("vkResetCommandPool failed: {}", e))?;
                        self.device
                            .begin_command_buffer(
                                rt.cmd_buf,
                                &vk::CommandBufferBeginInfo::default()
                                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                            )
                            .map_err(|e| format!("vkBeginCommandBuffer failed: {}", e))?;
                        self.device
                            .cmd_fill_buffer(rt.cmd_buf, raw.buffer, 0, byte_size, 0);
                        let barrier = vk::MemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                            .dst_access_mask(
                                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                            );
                        self.device.cmd_pipeline_barrier(
                            rt.cmd_buf,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &[barrier],
                            &[],
                            &[],
                        );
                        self.device
                            .end_command_buffer(rt.cmd_buf)
                            .map_err(|e| format!("vkEndCommandBuffer failed: {}", e))?;
                        self.device
                            .reset_fences(&[rt.fence])
                            .map_err(|e| format!("vkResetFences failed: {}", e))?;
                        let cmd_bufs = [rt.cmd_buf];
                        let submit_info = vk::SubmitInfo::default().command_buffers(&cmd_bufs);
                        self.device
                            .queue_submit(self.compute_queue, &[submit_info], rt.fence)
                            .map_err(|e| format!("vkQueueSubmit failed: {}", e))?;
                        self.device
                            .wait_for_fences(&[rt.fence], true, u64::MAX)
                            .map_err(|e| {
                                let _ = self.device.device_wait_idle();
                                format!("vkWaitForFences failed: {}", e)
                            })
                    }
                })();
                if let Err(e) = init_res {
                    drop(rt_guard);
                    let mut owned = raw;
                    self.destroy_persistent_f32(&mut owned);
                    return Err(e);
                }
            } else {
                unsafe {
                    let ptr = self
                        .device
                        .map_memory(raw.memory, 0, byte_size, vk::MemoryMapFlags::empty())
                        .map_err(|e| format!("vkMapMemory zero-init failed: {}", e))?
                        as *mut u8;
                    std::ptr::write_bytes(ptr, 0, byte_size as usize);
                    self.device.unmap_memory(raw.memory);
                }
            }

            Ok(raw)
        }

        /// Upload host `f32` data into a persistent Vulkan buffer.
        pub fn upload_persistent_f32(
            &self,
            buf: &VulkanRawBuffer,
            data: &[f32],
        ) -> Result<(), String> {
            if data.len() > buf.len {
                return Err(format!(
                    "Vulkan persistent upload length {} exceeds buffer length {}",
                    data.len(),
                    buf.len
                ));
            }
            if data.is_empty() {
                return Ok(());
            }
            let copy_bytes = checked_buffer_size::<f32>(data.len())?;
            let src_bytes: &[u8] = bytemuck::cast_slice(data);
            if !buf.is_device_local {
                self.flush_persistent()?;
                unsafe {
                    let ptr = self
                        .device
                        .map_memory(buf.memory, 0, copy_bytes, vk::MemoryMapFlags::empty())
                        .map_err(|e| format!("vkMapMemory upload failed: {}", e))?
                        as *mut u8;
                    std::ptr::copy_nonoverlapping(src_bytes.as_ptr(), ptr, src_bytes.len());
                    self.device.unmap_memory(buf.memory);
                }
                return Ok(());
            }

            let mut rt_guard = self
                .runtime
                .lock()
                .map_err(|_| "GPU runtime mutex poisoned".to_string())?;
            let rt = &mut *rt_guard;
            self.flush_persistent_locked(rt)?;
            let mut staging = StagingLeaseGuard {
                pool: &mut rt.staging_pool,
                leased: Vec::with_capacity(1),
            };
            staging.leased.push(staging.pool.acquire(self, copy_bytes)?);
            let st_buf = &staging.leased[0];
            unsafe {
                let ptr = self
                    .device
                    .map_memory(st_buf.memory, 0, copy_bytes, vk::MemoryMapFlags::empty())
                    .map_err(|e| format!("vkMapMemory staging upload failed: {}", e))?
                    as *mut u8;
                std::ptr::copy_nonoverlapping(src_bytes.as_ptr(), ptr, src_bytes.len());
                self.device.unmap_memory(st_buf.memory);

                self.device
                    .reset_command_pool(rt.cmd_pool, vk::CommandPoolResetFlags::empty())
                    .map_err(|e| format!("vkResetCommandPool failed: {}", e))?;
                self.device
                    .begin_command_buffer(
                        rt.cmd_buf,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .map_err(|e| format!("vkBeginCommandBuffer failed: {}", e))?;
                let h2d = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::HOST_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                self.device.cmd_pipeline_barrier(
                    rt.cmd_buf,
                    vk::PipelineStageFlags::HOST,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[h2d],
                    &[],
                    &[],
                );
                let region = vk::BufferCopy::default().size(copy_bytes);
                self.device
                    .cmd_copy_buffer(rt.cmd_buf, st_buf.buffer, buf.buffer, &[region]);
                let post = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
                self.device.cmd_pipeline_barrier(
                    rt.cmd_buf,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[post],
                    &[],
                    &[],
                );
                self.device
                    .end_command_buffer(rt.cmd_buf)
                    .map_err(|e| format!("vkEndCommandBuffer failed: {}", e))?;
                self.device
                    .reset_fences(&[rt.fence])
                    .map_err(|e| format!("vkResetFences failed: {}", e))?;
                let cmd_bufs = [rt.cmd_buf];
                let submit_info = vk::SubmitInfo::default().command_buffers(&cmd_bufs);
                self.device
                    .queue_submit(self.compute_queue, &[submit_info], rt.fence)
                    .map_err(|e| format!("vkQueueSubmit failed: {}", e))?;
                self.device
                    .wait_for_fences(&[rt.fence], true, u64::MAX)
                    .map_err(|e| {
                        let _ = self.device.device_wait_idle();
                        format!("vkWaitForFences failed: {}", e)
                    })
            }
        }

        /// Download data from a persistent Vulkan buffer into host `out`.
        pub fn download_persistent_f32(
            &self,
            buf: &VulkanRawBuffer,
            out: &mut [f32],
        ) -> Result<(), String> {
            if out.len() > buf.len {
                return Err(format!(
                    "Vulkan persistent download length {} exceeds buffer length {}",
                    out.len(),
                    buf.len
                ));
            }
            if out.is_empty() {
                return Ok(());
            }
            let copy_bytes = checked_buffer_size::<f32>(out.len())?;
            let dst_bytes: &mut [u8] = bytemuck::cast_slice_mut(out);
            if !buf.is_device_local {
                self.flush_persistent()?;
                unsafe {
                    let ptr = self
                        .device
                        .map_memory(buf.memory, 0, copy_bytes, vk::MemoryMapFlags::empty())
                        .map_err(|e| format!("vkMapMemory download failed: {}", e))?
                        as *const u8;
                    std::ptr::copy_nonoverlapping(ptr, dst_bytes.as_mut_ptr(), dst_bytes.len());
                    self.device.unmap_memory(buf.memory);
                }
                return Ok(());
            }

            let mut rt_guard = self
                .runtime
                .lock()
                .map_err(|_| "GPU runtime mutex poisoned".to_string())?;
            let rt = &mut *rt_guard;
            self.flush_persistent_locked(rt)?;
            let mut staging = StagingLeaseGuard {
                pool: &mut rt.staging_pool,
                leased: Vec::with_capacity(1),
            };
            staging.leased.push(staging.pool.acquire(self, copy_bytes)?);
            let st_buf = &staging.leased[0];
            unsafe {
                self.device
                    .reset_command_pool(rt.cmd_pool, vk::CommandPoolResetFlags::empty())
                    .map_err(|e| format!("vkResetCommandPool failed: {}", e))?;
                self.device
                    .begin_command_buffer(
                        rt.cmd_buf,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .map_err(|e| format!("vkBeginCommandBuffer failed: {}", e))?;
                let pre = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                self.device.cmd_pipeline_barrier(
                    rt.cmd_buf,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[pre],
                    &[],
                    &[],
                );
                let region = vk::BufferCopy::default().size(copy_bytes);
                self.device
                    .cmd_copy_buffer(rt.cmd_buf, buf.buffer, st_buf.buffer, &[region]);
                let d2h = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ);
                self.device.cmd_pipeline_barrier(
                    rt.cmd_buf,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[d2h],
                    &[],
                    &[],
                );
                self.device
                    .end_command_buffer(rt.cmd_buf)
                    .map_err(|e| format!("vkEndCommandBuffer failed: {}", e))?;
                self.device
                    .reset_fences(&[rt.fence])
                    .map_err(|e| format!("vkResetFences failed: {}", e))?;
                let cmd_bufs = [rt.cmd_buf];
                let submit_info = vk::SubmitInfo::default().command_buffers(&cmd_bufs);
                self.device
                    .queue_submit(self.compute_queue, &[submit_info], rt.fence)
                    .map_err(|e| format!("vkQueueSubmit failed: {}", e))?;
                self.device
                    .wait_for_fences(&[rt.fence], true, u64::MAX)
                    .map_err(|e| {
                        let _ = self.device.device_wait_idle();
                        format!("vkWaitForFences failed: {}", e)
                    })?;

                let ptr = self
                    .device
                    .map_memory(st_buf.memory, 0, copy_bytes, vk::MemoryMapFlags::empty())
                    .map_err(|e| format!("vkMapMemory staging download failed: {}", e))?
                    as *const u8;
                std::ptr::copy_nonoverlapping(ptr, dst_bytes.as_mut_ptr(), dst_bytes.len());
                self.device.unmap_memory(st_buf.memory);
            }
            Ok(())
        }

        fn flush_persistent_locked(&self, rt: &mut GpuRuntimeState) -> Result<(), String> {
            if rt.pending_ops == 0 {
                return Ok(());
            }
            rt.pending_ops = 0;
            unsafe {
                self.device
                    .end_command_buffer(rt.cmd_buf)
                    .map_err(|e| format!("vkEndCommandBuffer failed: {}", e))?;
                self.device
                    .reset_fences(&[rt.fence])
                    .map_err(|e| format!("vkResetFences failed: {}", e))?;
                let cmd_bufs = [rt.cmd_buf];
                let submit_info = vk::SubmitInfo::default().command_buffers(&cmd_bufs);
                self.device
                    .queue_submit(self.compute_queue, &[submit_info], rt.fence)
                    .map_err(|e| format!("vkQueueSubmit failed: {}", e))?;
                self.device
                    .wait_for_fences(&[rt.fence], true, u64::MAX)
                    .map_err(|e| {
                        let _ = self.device.device_wait_idle();
                        format!("vkWaitForFences failed: {}", e)
                    })
            }
        }

        /// Submit and wait on any deferred persistent compute dispatches recorded with `synchronize = false`.
        pub fn flush_persistent(&self) -> Result<(), String> {
            let mut rt_guard = self
                .runtime
                .lock()
                .map_err(|_| "GPU runtime mutex poisoned".to_string())?;
            self.flush_persistent_locked(&mut rt_guard)
        }

        /// Destroy a persistent Vulkan buffer (flushes pending dispatches first; idempotent).
        pub fn destroy_persistent_f32(&self, buf: &mut VulkanRawBuffer) {
            if buf.buffer != vk::Buffer::null() || buf.memory != vk::DeviceMemory::null() {
                let _ = self.flush_persistent();
            }
            unsafe {
                if buf.buffer != vk::Buffer::null() {
                    self.device.destroy_buffer(buf.buffer, None);
                    buf.buffer = vk::Buffer::null();
                }
                if buf.memory != vk::DeviceMemory::null() {
                    self.device.free_memory(buf.memory, None);
                    buf.memory = vk::DeviceMemory::null();
                }
            }
        }

        /// Dispatch a compute kernel directly over persistent Vulkan buffers with zero staging/DMA copies.
        /// Uses stack-allocated descriptor updates and batches consecutive `synchronize = false` calls
        /// into a single command buffer submitted on `synchronize = true`, `flush_persistent()`, or `download`.
        pub fn execute_kernel_persistent(
            &self,
            kernel: ComputeKernel,
            bufs: &[&VulkanRawBuffer],
            push_constants: &[u8],
            workgroups: [u32; 3],
            synchronize: bool,
        ) -> Result<(), String> {
            let spec = kernel.spec();
            if bufs.len() != spec.binding_count as usize
                || bufs.len() > MAX_KERNEL_BINDINGS as usize
            {
                return Err(format!(
                    "Kernel {:?} expects {} persistent bindings, got {}",
                    kernel,
                    spec.binding_count,
                    bufs.len()
                ));
            }
            if push_constants.len() != spec.push_constant_size as usize {
                return Err(format!(
                    "Kernel {:?} expects {} push-constant bytes, got {}",
                    kernel,
                    spec.push_constant_size,
                    push_constants.len()
                ));
            }

            let mut rt_guard = self
                .runtime
                .lock()
                .map_err(|_| "GPU runtime mutex poisoned".to_string())?;
            let rt = &mut *rt_guard;

            if rt.pending_ops >= MAX_PERSISTENT_BATCH_OPS {
                self.flush_persistent_locked(rt)?;
            }

            let pipe = if let Some(&existing) = rt.pipelines.get(&kernel) {
                existing
            } else {
                let created = VulkanComputePipeline::build(self, rt.pipeline_cache, &spec)?;
                rt.pipelines.insert(kernel, created);
                created
            };

            unsafe {
                if rt.pending_ops == 0 {
                    self.device
                        .reset_descriptor_pool(rt.desc_pool, vk::DescriptorPoolResetFlags::empty())
                        .map_err(|e| format!("vkResetDescriptorPool failed: {}", e))?;
                    self.device
                        .reset_command_pool(rt.cmd_pool, vk::CommandPoolResetFlags::empty())
                        .map_err(|e| format!("vkResetCommandPool failed: {}", e))?;
                    self.device
                        .begin_command_buffer(
                            rt.cmd_buf,
                            &vk::CommandBufferBeginInfo::default()
                                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                        )
                        .map_err(|e| format!("vkBeginCommandBuffer failed: {}", e))?;
                }

                let set_layouts = [pipe.desc_layout];
                let desc_alloc_info = vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(rt.desc_pool)
                    .set_layouts(&set_layouts);
                let desc_set = self
                    .device
                    .allocate_descriptor_sets(&desc_alloc_info)
                    .map_err(|e| format!("vkAllocateDescriptorSets failed: {}", e))?[0];

                let n = bufs.len();
                let mut buf_infos =
                    [vk::DescriptorBufferInfo::default(); MAX_KERNEL_BINDINGS as usize];
                for (i, b) in bufs.iter().enumerate() {
                    buf_infos[i] = vk::DescriptorBufferInfo::default()
                        .buffer(b.buffer)
                        .offset(0)
                        .range(b.byte_size);
                }
                let mut writes = [vk::WriteDescriptorSet::default(); MAX_KERNEL_BINDINGS as usize];
                for (binding, info) in buf_infos.iter().take(n).enumerate() {
                    writes[binding] = vk::WriteDescriptorSet::default()
                        .dst_set(desc_set)
                        .dst_binding(binding as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(std::slice::from_ref(info));
                }
                self.device.update_descriptor_sets(&writes[..n], &[]);

                let pre_barrier = vk::MemoryBarrier::default()
                    .src_access_mask(
                        vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
                    )
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
                self.device.cmd_pipeline_barrier(
                    rt.cmd_buf,
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[pre_barrier],
                    &[],
                    &[],
                );

                self.device.cmd_bind_pipeline(
                    rt.cmd_buf,
                    vk::PipelineBindPoint::COMPUTE,
                    pipe.pipeline,
                );
                self.device.cmd_bind_descriptor_sets(
                    rt.cmd_buf,
                    vk::PipelineBindPoint::COMPUTE,
                    pipe.pipeline_layout,
                    0,
                    &[desc_set],
                    &[],
                );
                self.device.cmd_push_constants(
                    rt.cmd_buf,
                    pipe.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_constants,
                );
                self.device
                    .cmd_dispatch(rt.cmd_buf, workgroups[0], workgroups[1], workgroups[2]);
                rt.pending_ops += 1;
            }

            if synchronize {
                self.flush_persistent_locked(rt)
            } else {
                Ok(())
            }
        }

        /// Dispatches 3D PGA motor rigid transformations over homogeneous `[N, 4]` points into `out_xyzw` without allocations.
        pub fn dispatch_pga_transform_homogeneous_into(
            &self,
            points_xyzw: &[[f32; 4]],
            motor: &PgaMotor,
            out_xyzw: &mut [[f32; 4]],
        ) -> Result<(), String> {
            let n = points_xyzw.len();
            if out_xyzw.len() != n {
                return Err(format!(
                    "PGA output length mismatch (expected {}, got {})",
                    n,
                    out_xyzw.len()
                ));
            }
            if n == 0 {
                return Ok(());
            }

            let n_u32 = checked_u32(n, "points_xyzw.len()")?;
            let size = checked_buffer_size::<[f32; 4]>(n)?;
            let unit_motor = motor.normalized();
            let pc = PgaTransformPushConstants::new(n_u32, &unit_motor);
            let mut slots = [
                BufferSlot::ReadOnly {
                    data: bytemuck::cast_slice(points_xyzw),
                    size,
                },
                BufferSlot::WriteOnly(bytemuck::cast_slice_mut(out_xyzw)),
            ];

            self.execute_kernel(
                ComputeKernel::PgaTransform,
                &mut slots,
                bytemuck::bytes_of(&pc),
                [n_u32.div_ceil(WORKGROUP_SIZE_1D), 1, 1],
            )
        }

        /// Dispatches 3D PGA motor rigid transformations over an `[N, 3]` tensor batch in GPU VRAM.
        pub fn dispatch_pga_transform(
            &self,
            points: &[[f32; 3]],
            motor: &PgaMotor,
        ) -> Result<Vec<[f32; 3]>, String> {
            let n = points.len();
            if n == 0 {
                return Ok(Vec::new());
            }

            let in_data: Vec<[f32; 4]> = points.iter().map(|p| [p[0], p[1], p[2], 1.0]).collect();
            let mut out_data = vec![[0.0f32; 4]; n];
            self.dispatch_pga_transform_homogeneous_into(&in_data, motor, &mut out_data)?;
            Ok(out_data.into_iter().map(|p| [p[0], p[1], p[2]]).collect())
        }

        /// Dispatches dense residual vector addition (`out = a + b`) into pre-allocated `out` slice.
        pub fn dispatch_vec_add_into(
            &self,
            a: &[f32],
            b: &[f32],
            out: &mut [f32],
        ) -> Result<(), String> {
            if a.len() != b.len() || out.len() != a.len() {
                return Err(format!(
                    "Vectors a, b, and out must have identical length (got {}, {}, {})",
                    a.len(),
                    b.len(),
                    out.len()
                ));
            }
            let n = a.len();
            if n == 0 {
                return Ok(());
            }

            let n_u32 = checked_u32(n, "a.len()")?;
            let size = checked_buffer_size::<f32>(n)?;
            out.copy_from_slice(b);
            let pc = VecAddPushConstants::new(n_u32);
            let mut slots = [
                BufferSlot::ReadOnly {
                    data: bytemuck::cast_slice(a),
                    size,
                },
                BufferSlot::InOut(bytemuck::cast_slice_mut(out)),
            ];

            self.execute_kernel(
                ComputeKernel::VecAdd,
                &mut slots,
                bytemuck::bytes_of(&pc),
                [n_u32.div_ceil(WORKGROUP_SIZE_1D), 1, 1],
            )
        }

        /// Dispatches dense residual vector addition (`a + b`) on GPU.
        pub fn dispatch_vec_add(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>, String> {
            let mut out = vec![0.0f32; b.len()];
            self.dispatch_vec_add_into(a, b, &mut out)?;
            Ok(out)
        }

        /// Dispatches a batch `Cl(3, 0)` multivector operation (`op_code` `0..=12`) into `results`.
        /// Unary ops (`8..=12`: Hodge Dual, Reversion, Involution, Conjugation, Undual) ignore `b`.
        /// Binary ops (`0..=7`: GP, Wedge, LeftContract, Hestenes, Meet, Commutator, Anticommutator, Sandwich) require `b.len() == a.len()`.
        pub fn dispatch_cl3_batch_into(
            &self,
            a: &[[f32; 8]],
            b: &[[f32; 8]],
            op_code: u32,
            results: &mut [[f32; 8]],
        ) -> Result<(), String> {
            if op_code > 12 {
                return Err(format!(
                    "Invalid Cl(3, 0) batch op_code {} (expected 0..=12)",
                    op_code
                ));
            }
            let n = a.len();
            if results.len() != n {
                return Err(format!(
                    "Cl(3, 0) output length mismatch (expected {}, got {})",
                    n,
                    results.len()
                ));
            }
            if n == 0 {
                return Ok(());
            }

            let is_unary = (8..=12).contains(&op_code);
            if !is_unary && b.len() != n {
                return Err(format!(
                    "Binary Cl(3, 0) operator op_code {} requires b.len() == a.len() (got {} vs {})",
                    op_code,
                    b.len(),
                    n
                ));
            }

            let n_u32 = checked_u32(n, "a.len()")?;
            let size = checked_buffer_size::<[f32; 8]>(n)?;
            let b_slice = if b.is_empty() {
                &[]
            } else {
                &b[..b.len().min(n)]
            };
            let pc = GaCl3BatchPushConstants::new(n_u32, op_code);

            let mut slots = [
                BufferSlot::ReadOnly {
                    data: bytemuck::cast_slice(a),
                    size,
                },
                BufferSlot::ReadOnly {
                    data: bytemuck::cast_slice(b_slice),
                    size,
                },
                BufferSlot::WriteOnly(bytemuck::cast_slice_mut(results)),
            ];

            self.execute_kernel(
                ComputeKernel::Cl3Batch,
                &mut slots,
                bytemuck::bytes_of(&pc),
                [n_u32.div_ceil(WORKGROUP_SIZE_1D), 1, 1],
            )
        }

        /// Dispatches a batch `Cl(3, 0)` multivector operation (`op_code` `0..=12`) in GPU VRAM.
        /// Unary ops (`8..=12`: Hodge Dual, Reversion, Involution, Conjugation, Undual) ignore `b`.
        /// Binary ops (`0..=7`: GP, Wedge, LeftContract, Hestenes, Meet, Commutator, Anticommutator, Sandwich) require `b.len() == a.len()`.
        pub fn dispatch_cl3_batch(
            &self,
            a: &[[f32; 8]],
            b: &[[f32; 8]],
            op_code: u32,
        ) -> Result<Vec<[f32; 8]>, String> {
            let mut results = vec![[0.0f32; 8]; a.len()];
            self.dispatch_cl3_batch_into(a, b, op_code, &mut results)?;
            Ok(results)
        }

        /// Dispatches Poincare/Hyperbolic batch operations into pre-allocated `results` slice.
        pub fn dispatch_poincare_batch_into(
            &self,
            u: &[[f32; 3]],
            v: &[[f32; 3]],
            op_code: u32,
            sphere_center: [f32; 3],
            sphere_radius: f32,
            results: &mut [[f32; 3]],
        ) -> Result<(), String> {
            if op_code > 5 {
                return Err(format!(
                    "Invalid Poincare batch op_code {} (expected 0..=5)",
                    op_code
                ));
            }
            let n = u.len();
            if results.len() != n {
                return Err(format!(
                    "Poincare output length mismatch (expected {}, got {})",
                    n,
                    results.len()
                ));
            }
            if n == 0 {
                return Ok(());
            }

            let is_binary = op_code == 0 || op_code == 1 || op_code == 5;
            if is_binary && v.len() != n {
                return Err(format!(
                    "Binary Poincare operator op_code {} requires v.len() == u.len() (got {} vs {})",
                    op_code,
                    v.len(),
                    n
                ));
            }

            let n_u32 = checked_u32(n, "u.len()")?;
            let size = checked_buffer_size::<[f32; 3]>(n)?;
            let v_slice = if v.is_empty() {
                &[]
            } else {
                &v[..v.len().min(n)]
            };
            let pc = PoincareBatchPushConstants::new(n_u32, op_code, sphere_center, sphere_radius);

            let mut slots = [
                BufferSlot::ReadOnly {
                    data: bytemuck::cast_slice(u),
                    size,
                },
                BufferSlot::ReadOnly {
                    data: bytemuck::cast_slice(v_slice),
                    size,
                },
                BufferSlot::WriteOnly(bytemuck::cast_slice_mut(results)),
            ];

            self.execute_kernel(
                ComputeKernel::PoincareBatch,
                &mut slots,
                bytemuck::bytes_of(&pc),
                [n_u32.div_ceil(WORKGROUP_SIZE_1D), 1, 1],
            )
        }

        /// Dispatches Poincare/Hyperbolic batch operations (`0=Mobius Add`, `1=Geodesic Distance`,
        /// `2=Spherical Inversion`, `3=Poincare to Klein`, `4=Klein to Poincare`, `5=Einstein Midpoint`).
        /// Always returns `Vec<[f32; 3]>`; for distance (`op_code == 1`), result is in `[0]`.
        pub fn dispatch_poincare_batch(
            &self,
            u: &[[f32; 3]],
            v: &[[f32; 3]],
            op_code: u32,
            sphere_center: [f32; 3],
            sphere_radius: f32,
        ) -> Result<Vec<[f32; 3]>, String> {
            let mut results = vec![[0.0f32; 3]; u.len()];
            self.dispatch_poincare_batch_into(
                u,
                v,
                op_code,
                sphere_center,
                sphere_radius,
                &mut results,
            )?;
            Ok(results)
        }

        /// Dispatches Poincare geodesic distance batch on GPU, returning a flat `Vec<f32>`.
        pub fn dispatch_poincare_distance(
            &self,
            u: &[[f32; 3]],
            v: &[[f32; 3]],
        ) -> Result<Vec<f32>, String> {
            let pts = self.dispatch_poincare_batch(u, v, 1, [0.0; 3], 1.0)?;
            Ok(pts.into_iter().map(|p| p[0]).collect())
        }

        /// Dispatches 3D Conformal Geometric Algebra (CGA) transformations over homogeneous `[N, 4]` points into `out_xyzw`.
        pub fn dispatch_cga_transform_homogeneous_into(
            &self,
            points_xyzw: &[[f32; 4]],
            pc: &CgaTransformPushConstants,
            out_xyzw: &mut [[f32; 4]],
        ) -> Result<(), String> {
            if pc.op_type > 2 {
                return Err(format!(
                    "Invalid CGA transform op_type {} (expected 0..=2)",
                    pc.op_type
                ));
            }
            let n = points_xyzw.len();
            if out_xyzw.len() != n {
                return Err(format!(
                    "CGA output length mismatch (expected {}, got {})",
                    n,
                    out_xyzw.len()
                ));
            }
            if n == 0 {
                return Ok(());
            }

            let n_u32 = checked_u32(n, "points_xyzw.len()")?;
            let size = checked_buffer_size::<[f32; 4]>(n)?;
            let mut bound_pc = *pc;
            bound_pc.num_points = n_u32;

            let mut slots = [
                BufferSlot::ReadOnly {
                    data: bytemuck::cast_slice(points_xyzw),
                    size,
                },
                BufferSlot::WriteOnly(bytemuck::cast_slice_mut(out_xyzw)),
            ];

            self.execute_kernel(
                ComputeKernel::CgaTransform,
                &mut slots,
                bytemuck::bytes_of(&bound_pc),
                [n_u32.div_ceil(WORKGROUP_SIZE_1D), 1, 1],
            )
        }

        /// Dispatches 3D Conformal Geometric Algebra (CGA) transformations
        /// (`0=Spherical Inversion`, `1=Dilation`, `2=Translation`) in GPU VRAM.
        pub fn dispatch_cga_transform(
            &self,
            points: &[[f32; 3]],
            pc: &CgaTransformPushConstants,
        ) -> Result<Vec<[f32; 3]>, String> {
            let n = points.len();
            if n == 0 {
                return Ok(Vec::new());
            }

            let in_data: Vec<[f32; 4]> = points.iter().map(|p| [p[0], p[1], p[2], 1.0]).collect();
            let mut out_data = vec![[0.0f32; 4]; n];
            self.dispatch_cga_transform_homogeneous_into(&in_data, pc, &mut out_data)?;
            Ok(out_data.into_iter().map(|p| [p[0], p[1], p[2]]).collect())
        }

        /// Dispatches Rotary Position Embedding (RoPE) / Planar Spinor Bank in-place in GPU VRAM.
        /// Supports both NeoX layout (split-half) and LLaMA layout (interleaved).
        pub fn dispatch_rope(
            &self,
            v: &mut [f32],
            pos: u32,
            n_heads: u32,
            head_dim: u32,
            rope_theta: f32,
            is_neox: bool,
        ) -> Result<(), String> {
            let total_elements = (n_heads as usize)
                .checked_mul(head_dim as usize)
                .ok_or_else(|| "RoPE element count overflow".to_string())?;
            if v.len() != total_elements {
                return Err(format!(
                    "RoPE vector length mismatch: expected {} (n_heads * head_dim), got {}",
                    total_elements,
                    v.len()
                ));
            }
            if !head_dim.is_multiple_of(2) {
                return Err(format!(
                    "head_dim ({}) must be even for 2D spinor rotations",
                    head_dim
                ));
            }
            if total_elements == 0 {
                return Ok(());
            }

            let _ = checked_buffer_size::<f32>(total_elements)?;
            let total_pairs = n_heads
                .checked_mul(head_dim / 2)
                .ok_or_else(|| "RoPE pair count overflow".to_string())?;
            let pc = RopePushConstants::new(pos, n_heads, head_dim, rope_theta, is_neox);
            let mut slots = [BufferSlot::InOut(bytemuck::cast_slice_mut(v))];

            self.execute_kernel(
                ComputeKernel::Rope,
                &mut slots,
                bytemuck::bytes_of(&pc),
                [total_pairs.div_ceil(WORKGROUP_SIZE_1D), 1, 1],
            )
        }

        /// Dispatches Root Mean Square Normalization (RMSNorm) into pre-allocated `out` slice on GPU.
        pub fn dispatch_rmsnorm_into(
            &self,
            x: &[f32],
            gamma: &[f32],
            eps: f32,
            out: &mut [f32],
        ) -> Result<(), String> {
            if x.len() != gamma.len() || out.len() != x.len() {
                return Err(format!(
                    "Vectors x, gamma, and out must have identical dimension (got {}, {}, {})",
                    x.len(),
                    gamma.len(),
                    out.len()
                ));
            }
            let n = x.len();
            if n == 0 {
                return Ok(());
            }

            let d_model = checked_u32(n, "x.len()")?;
            let size = checked_buffer_size::<f32>(n)?;
            let pc = RmsNormPushConstants::new(d_model, eps, 0);

            let mut slots = [
                BufferSlot::ReadOnly {
                    data: bytemuck::cast_slice(x),
                    size,
                },
                BufferSlot::ReadOnly {
                    data: bytemuck::cast_slice(gamma),
                    size,
                },
                BufferSlot::WriteOnly(bytemuck::cast_slice_mut(out)),
            ];

            // Single-workgroup subgroup reduction inside rmsnorm.slang (numthreads = 256).
            self.execute_kernel(
                ComputeKernel::RmsNorm,
                &mut slots,
                bytemuck::bytes_of(&pc),
                [1, 1, 1],
            )
        }

        /// Dispatches Root Mean Square Normalization (RMSNorm) with subgroup parallel reduction on GPU.
        pub fn dispatch_rmsnorm(
            &self,
            x: &[f32],
            gamma: &[f32],
            eps: f32,
        ) -> Result<Vec<f32>, String> {
            let mut out = vec![0.0f32; x.len()];
            self.dispatch_rmsnorm_into(x, gamma, eps, &mut out)?;
            Ok(out)
        }

        /// Dispatches SiLU-Mul / SwiGLU activation fusion (`out = silu(gate) * up`) into pre-allocated `out`.
        pub fn dispatch_silu_mul_into(
            &self,
            gate: &[f32],
            up: &[f32],
            out: &mut [f32],
        ) -> Result<(), String> {
            if gate.len() != up.len() || out.len() != gate.len() {
                return Err(format!(
                    "Gate, Up, and Out vector lengths must match (got {}, {}, {})",
                    gate.len(),
                    up.len(),
                    out.len()
                ));
            }
            let n = gate.len();
            if n == 0 {
                return Ok(());
            }

            let n_u32 = checked_u32(n, "gate.len()")?;
            let size = checked_buffer_size::<f32>(n)?;
            let pc = SiluMulPushConstants::new(n_u32);

            let mut slots = [
                BufferSlot::ReadOnly {
                    data: bytemuck::cast_slice(gate),
                    size,
                },
                BufferSlot::ReadOnly {
                    data: bytemuck::cast_slice(up),
                    size,
                },
                BufferSlot::WriteOnly(bytemuck::cast_slice_mut(out)),
            ];

            self.execute_kernel(
                ComputeKernel::SiluMul,
                &mut slots,
                bytemuck::bytes_of(&pc),
                [n_u32.div_ceil(WORKGROUP_SIZE_1D), 1, 1],
            )
        }

        /// Dispatches SiLU-Mul / SwiGLU activation fusion (`act = silu(gate) * up`) on GPU.
        pub fn dispatch_silu_mul(&self, gate: &[f32], up: &[f32]) -> Result<Vec<f32>, String> {
            let mut out = vec![0.0f32; gate.len()];
            self.dispatch_silu_mul_into(gate, up, &mut out)?;
            Ok(out)
        }

        /// Dispatches batch `Cl(2, 0)` planar multivector operators (`0..=4`) into `out`.
        pub fn dispatch_cl2_batch_into(
            &self,
            a: &[[f32; 4]],
            b: &[[f32; 4]],
            op_code: u32,
            out: &mut [[f32; 4]],
        ) -> Result<(), String> {
            let n_u32 = crate::gpu::common::validate_cl2_batch(a, b, op_code, out)?;
            if n_u32 == 0 {
                return Ok(());
            }
            let size = checked_buffer_size::<[f32; 4]>(a.len())?;
            let b_slice = if b.is_empty() {
                &[]
            } else {
                &b[..b.len().min(a.len())]
            };
            let pc = Cl2BatchPushConstants::new(n_u32, op_code);
            let mut slots = [
                BufferSlot::ReadOnly {
                    data: bytemuck::cast_slice(a),
                    size,
                },
                BufferSlot::ReadOnly {
                    data: bytemuck::cast_slice(b_slice),
                    size,
                },
                BufferSlot::WriteOnly(bytemuck::cast_slice_mut(out)),
            ];
            self.execute_kernel(
                ComputeKernel::Cl2Batch,
                &mut slots,
                bytemuck::bytes_of(&pc),
                [n_u32.div_ceil(WORKGROUP_SIZE_1D), 1, 1],
            )
        }

        /// Dispatches batch Quaternion / DualQuaternion ops (`0=rotate, 1=mul, 2=dual_quat`) into `out`.
        pub fn dispatch_quat_batch_into(
            &self,
            a: &[[f32; 4]],
            b_flat: &[f32],
            op_code: u32,
            out: &mut [[f32; 4]],
        ) -> Result<(), String> {
            let n_u32 = crate::gpu::common::validate_quat_batch(a, b_flat, op_code, out)?;
            if n_u32 == 0 {
                return Ok(());
            }
            let a_size = checked_buffer_size::<[f32; 4]>(a.len())?;
            let b_size = checked_buffer_size::<f32>(b_flat.len())?;
            let pc = QuatBatchPushConstants::new(n_u32, op_code);
            let mut slots = [
                BufferSlot::ReadOnly {
                    data: bytemuck::cast_slice(a),
                    size: a_size,
                },
                BufferSlot::ReadOnly {
                    data: bytemuck::cast_slice(b_flat),
                    size: b_size,
                },
                BufferSlot::WriteOnly(bytemuck::cast_slice_mut(out)),
            ];
            self.execute_kernel(
                ComputeKernel::QuatBatch,
                &mut slots,
                bytemuck::bytes_of(&pc),
                [n_u32.div_ceil(WORKGROUP_SIZE_1D), 1, 1],
            )
        }

        /// Dispatches batch Spacetime Algebra `Cl(1, 3)` ops (`0=interval_sq, 1=bilinear_covariants`) into `out`.
        pub fn dispatch_sta_batch_into(
            &self,
            input: &[[f32; 8]],
            op_code: u32,
            out: &mut [[f32; 8]],
        ) -> Result<(), String> {
            let n_u32 = crate::gpu::common::validate_sta_batch(input, op_code, out)?;
            if n_u32 == 0 {
                return Ok(());
            }
            let size = checked_buffer_size::<[f32; 8]>(input.len())?;
            let pc = StaBatchPushConstants::new(n_u32, op_code);
            let mut slots = [
                BufferSlot::ReadOnly {
                    data: bytemuck::cast_slice(input),
                    size,
                },
                BufferSlot::WriteOnly(bytemuck::cast_slice_mut(out)),
            ];
            self.execute_kernel(
                ComputeKernel::StaBatch,
                &mut slots,
                bytemuck::bytes_of(&pc),
                [n_u32.div_ceil(WORKGROUP_SIZE_1D), 1, 1],
            )
        }

        /// Dispatches batch E8/D8 lattice projection and 8-pt FWHT (`0=E8, 1=D8, 2=FWHT8`) into `out`.
        pub fn dispatch_quant_lattice_batch_into(
            &self,
            input: &[[f32; 8]],
            op_code: u32,
            out: &mut [[f32; 8]],
        ) -> Result<(), String> {
            let n_u32 = crate::gpu::common::validate_quant_lattice_batch(input, op_code, out)?;
            if n_u32 == 0 {
                return Ok(());
            }
            let size = checked_buffer_size::<[f32; 8]>(input.len())?;
            let pc = QuantLatticeBatchPushConstants::new(n_u32, op_code);
            let mut slots = [
                BufferSlot::ReadOnly {
                    data: bytemuck::cast_slice(input),
                    size,
                },
                BufferSlot::WriteOnly(bytemuck::cast_slice_mut(out)),
            ];
            self.execute_kernel(
                ComputeKernel::QuantLatticeBatch,
                &mut slots,
                bytemuck::bytes_of(&pc),
                [n_u32.div_ceil(WORKGROUP_SIZE_1D), 1, 1],
            )
        }

        /// Dispatches NaN-masked 2D curvature / pullback / spectral conditioning (`0..=2`).
        #[allow(clippy::too_many_arguments)]
        pub fn dispatch_manifold_grid_batch_into(
            &self,
            input: &[f32],
            rows: usize,
            cols: usize,
            dim: usize,
            op_code: u32,
            dr: f32,
            dc: f32,
            out: &mut [[f32; 4]],
        ) -> Result<(), String> {
            let (r_u32, c_u32, d_u32, n_u32) = crate::gpu::common::validate_manifold_grid_batch(
                input, rows, cols, dim, op_code, dr, dc, out,
            )?;
            if n_u32 == 0 {
                return Ok(());
            }
            let in_size = checked_buffer_size::<f32>(input.len())?;
            let pc = ManifoldGridBatchPushConstants::new(r_u32, c_u32, d_u32, op_code, dr, dc);
            let mut slots = [
                BufferSlot::ReadOnly {
                    data: bytemuck::cast_slice(input),
                    size: in_size,
                },
                BufferSlot::WriteOnly(bytemuck::cast_slice_mut(out)),
            ];
            self.execute_kernel(
                ComputeKernel::ManifoldGridBatch,
                &mut slots,
                bytemuck::bytes_of(&pc),
                [n_u32.div_ceil(WORKGROUP_SIZE_1D), 1, 1],
            )
        }

        /// Dispatches Fisher-Rao Gaussian/Cauchy pairs or pairwise Euclidean distances (`0..=2`).
        #[allow(clippy::too_many_arguments)]
        pub fn dispatch_stat_latent_batch_into(
            &self,
            a: &[f32],
            b: &[f32],
            n_a: usize,
            n_b: usize,
            dim: usize,
            op_code: u32,
            out: &mut [f32],
        ) -> Result<(), String> {
            let (na_u32, nb_u32, d_u32, n_out_u32) =
                crate::gpu::common::validate_stat_latent_batch(a, b, n_a, n_b, dim, op_code, out)?;
            if n_out_u32 == 0 {
                return Ok(());
            }
            let a_size = checked_buffer_size::<f32>(a.len())?;
            let b_size = checked_buffer_size::<f32>(b.len())?;
            let pc = StatLatentBatchPushConstants::new(na_u32, nb_u32, d_u32, op_code);
            let mut slots = [
                BufferSlot::ReadOnly {
                    data: bytemuck::cast_slice(a),
                    size: a_size,
                },
                BufferSlot::ReadOnly {
                    data: bytemuck::cast_slice(b),
                    size: b_size,
                },
                BufferSlot::WriteOnly(bytemuck::cast_slice_mut(out)),
            ];
            self.execute_kernel(
                ComputeKernel::StatLatentBatch,
                &mut slots,
                bytemuck::bytes_of(&pc),
                [n_out_u32.div_ceil(WORKGROUP_SIZE_1D), 1, 1],
            )
        }

        /// Dispatches deployable spectral fields, Procrustes apply, or isometry partials (`0..=3`).
        #[allow(clippy::too_many_arguments)]
        pub fn dispatch_spectral_align_batch_into(
            &self,
            a: &[f32],
            b: &[f32],
            n_a: usize,
            n_b: usize,
            param0: usize,
            param1: usize,
            alpha: f32,
            op_code: u32,
            interp_mode: u32,
            flags: u32,
            out: &mut [f32],
        ) -> Result<(), String> {
            let work_items = crate::gpu::common::validate_spectral_align_batch(
                a,
                b,
                n_a,
                n_b,
                param0,
                param1,
                alpha,
                op_code,
                interp_mode,
                flags,
                out,
            )?;
            if work_items == 0 {
                return Ok(());
            }
            let a_size = checked_buffer_size::<f32>(a.len())?;
            let b_size = checked_buffer_size::<f32>(b.len())?;
            let pc = SpectralAlignBatchPushConstants::new(
                n_a as u32,
                n_b as u32,
                param0 as u32,
                param1 as u32,
                alpha,
                op_code,
                interp_mode,
                flags,
            );
            let mut slots = [
                BufferSlot::ReadOnly {
                    data: bytemuck::cast_slice(a),
                    size: a_size,
                },
                BufferSlot::ReadOnly {
                    data: bytemuck::cast_slice(b),
                    size: b_size,
                },
                BufferSlot::WriteOnly(bytemuck::cast_slice_mut(out)),
            ];
            self.execute_kernel(
                ComputeKernel::SpectralAlignBatch,
                &mut slots,
                bytemuck::bytes_of(&pc),
                [work_items.div_ceil(WORKGROUP_SIZE_1D), 1, 1],
            )
        }
    }

    impl Drop for GpuComputeContext {
        fn drop(&mut self) {
            unsafe {
                let _ = self.device.device_wait_idle();
                let rt = self.runtime.get_mut().unwrap_or_else(|e| e.into_inner());
                rt.pending_ops = 0;
                rt.destroy(&self.device);
                self.device.destroy_device(None);
                self.instance.destroy_instance(None);
            }
        }
    }
}
