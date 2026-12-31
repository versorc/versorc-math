// ============================================================================
// VERSORC-MATH: SLANG AOT (VULKAN SPIR-V & CUDA PTX) COMPUTE SHADERS
// License: Apache-2.0
//
// Precompiled SPIR-V 1.3+ (Vulkan 1.1 target) and PTX (SM 7.5+ / NVRTC fallback)
// bytecode generated from unified Slang sources in `shaders/slang/*.slang`.
// ============================================================================

pub const ROPE_SPV: &[u8] = include_bytes!("../../shaders/rope.spv");
pub const SILU_MUL_SPV: &[u8] = include_bytes!("../../shaders/silu_mul.spv");
pub const RMSNORM_SPV: &[u8] = include_bytes!("../../shaders/rmsnorm.spv");
pub const VEC_ADD_SPV: &[u8] = include_bytes!("../../shaders/vec_add.spv");
pub const PGA_TRANSFORM_SPV: &[u8] = include_bytes!("../../shaders/pga_transform.spv");
pub const CGA_TRANSFORM_SPV: &[u8] = include_bytes!("../../shaders/cga_transform.spv");
pub const GA_CL3_BATCH_SPV: &[u8] = include_bytes!("../../shaders/ga_cl3_batch.spv");
pub const POINCARE_MOBIUS_BATCH_SPV: &[u8] =
    include_bytes!("../../shaders/poincare_mobius_batch.spv");
pub const CL2_BATCH_SPV: &[u8] = include_bytes!("../../shaders/cl2_batch.spv");
pub const QUAT_BATCH_SPV: &[u8] = include_bytes!("../../shaders/quat_batch.spv");
pub const STA_BATCH_SPV: &[u8] = include_bytes!("../../shaders/sta_batch.spv");
pub const QUANT_LATTICE_BATCH_SPV: &[u8] = include_bytes!("../../shaders/quant_lattice_batch.spv");
pub const MANIFOLD_GRID_BATCH_SPV: &[u8] = include_bytes!("../../shaders/manifold_grid_batch.spv");
pub const STAT_LATENT_BATCH_SPV: &[u8] = include_bytes!("../../shaders/stat_latent_batch.spv");
pub const SPECTRAL_ALIGN_BATCH_SPV: &[u8] =
    include_bytes!("../../shaders/spectral_align_batch.spv");

pub const SLANG_CUDA_PRELUDE_CUH: &str = include_str!("../../shaders/ptx/slang_cuda_prelude.cuh");

pub const ROPE_PTX: &str = include_str!("../../shaders/ptx/rope.ptx");
pub const SILU_MUL_PTX: &str = include_str!("../../shaders/ptx/silu_mul.ptx");
pub const RMSNORM_PTX: &str = include_str!("../../shaders/ptx/rmsnorm.ptx");
pub const VEC_ADD_PTX: &str = include_str!("../../shaders/ptx/vec_add.ptx");
pub const PGA_TRANSFORM_PTX: &str = include_str!("../../shaders/ptx/pga_transform.ptx");
pub const CGA_TRANSFORM_PTX: &str = include_str!("../../shaders/ptx/cga_transform.ptx");
pub const GA_CL3_BATCH_PTX: &str = include_str!("../../shaders/ptx/ga_cl3_batch.ptx");
pub const POINCARE_MOBIUS_BATCH_PTX: &str =
    include_str!("../../shaders/ptx/poincare_mobius_batch.ptx");
pub const CL2_BATCH_PTX: &str = include_str!("../../shaders/ptx/cl2_batch.ptx");
pub const QUAT_BATCH_PTX: &str = include_str!("../../shaders/ptx/quat_batch.ptx");
pub const STA_BATCH_PTX: &str = include_str!("../../shaders/ptx/sta_batch.ptx");
pub const QUANT_LATTICE_BATCH_PTX: &str = include_str!("../../shaders/ptx/quant_lattice_batch.ptx");
pub const MANIFOLD_GRID_BATCH_PTX: &str = include_str!("../../shaders/ptx/manifold_grid_batch.ptx");
pub const STAT_LATENT_BATCH_PTX: &str = include_str!("../../shaders/ptx/stat_latent_batch.ptx");
pub const SPECTRAL_ALIGN_BATCH_PTX: &str =
    include_str!("../../shaders/ptx/spectral_align_batch.ptx");

pub const ROPE_CUDA_CU: &str = include_str!("../../shaders/ptx/rope.kernel.cu");
pub const SILU_MUL_CUDA_CU: &str = include_str!("../../shaders/ptx/silu_mul.kernel.cu");
pub const RMSNORM_CUDA_CU: &str = include_str!("../../shaders/ptx/rmsnorm.kernel.cu");
pub const VEC_ADD_CUDA_CU: &str = include_str!("../../shaders/ptx/vec_add.kernel.cu");
pub const PGA_TRANSFORM_CUDA_CU: &str = include_str!("../../shaders/ptx/pga_transform.kernel.cu");
pub const CGA_TRANSFORM_CUDA_CU: &str = include_str!("../../shaders/ptx/cga_transform.kernel.cu");
pub const GA_CL3_BATCH_CUDA_CU: &str = include_str!("../../shaders/ptx/ga_cl3_batch.kernel.cu");
pub const POINCARE_MOBIUS_BATCH_CUDA_CU: &str =
    include_str!("../../shaders/ptx/poincare_mobius_batch.kernel.cu");
pub const CL2_BATCH_CUDA_CU: &str = include_str!("../../shaders/ptx/cl2_batch.kernel.cu");
pub const QUAT_BATCH_CUDA_CU: &str = include_str!("../../shaders/ptx/quat_batch.kernel.cu");
pub const STA_BATCH_CUDA_CU: &str = include_str!("../../shaders/ptx/sta_batch.kernel.cu");
pub const QUANT_LATTICE_BATCH_CUDA_CU: &str =
    include_str!("../../shaders/ptx/quant_lattice_batch.kernel.cu");
pub const MANIFOLD_GRID_BATCH_CUDA_CU: &str =
    include_str!("../../shaders/ptx/manifold_grid_batch.kernel.cu");
pub const STAT_LATENT_BATCH_CUDA_CU: &str =
    include_str!("../../shaders/ptx/stat_latent_batch.kernel.cu");
pub const SPECTRAL_ALIGN_BATCH_CUDA_CU: &str =
    include_str!("../../shaders/ptx/spectral_align_batch.kernel.cu");

/// Push constant payload for Planar Spinor Bank (RoPE) compute shader.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct RopePushConstants {
    pub pos: u32,
    pub n_heads: u32,
    pub head_dim: u32,
    pub rope_theta: f32,
    pub is_neox: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

impl RopePushConstants {
    pub fn new(pos: u32, n_heads: u32, head_dim: u32, rope_theta: f32, is_neox: bool) -> Self {
        Self {
            pos,
            n_heads,
            head_dim,
            rope_theta,
            is_neox: if is_neox { 1 } else { 0 },
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        }
    }
}

/// Push constant payload for SwiGLU / SiLU-Mul fused activation compute shader.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct SiluMulPushConstants {
    pub num_elements: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

impl SiluMulPushConstants {
    pub fn new(num_elements: u32) -> Self {
        Self {
            num_elements,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        }
    }
}

/// Push constant payload for RMSNorm compute shader.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct RmsNormPushConstants {
    pub d_model: u32,
    pub eps: f32,
    pub gamma_offset_f32: u32,
    pub _pad1: u32,
}

impl RmsNormPushConstants {
    pub fn new(d_model: u32, eps: f32, gamma_offset_f32: u32) -> Self {
        Self {
            d_model,
            eps,
            gamma_offset_f32,
            _pad1: 0,
        }
    }
}

/// Push constant payload for Vector Addition (Residual Stream Accumulation) compute shader.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct VecAddPushConstants {
    pub num_elements: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

impl VecAddPushConstants {
    pub fn new(num_elements: u32) -> Self {
        Self {
            num_elements,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        }
    }
}

/// Push constant payload for 3D Projective Geometric Algebra (PGA) rigid tensor transform on GPU.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct PgaTransformPushConstants {
    pub num_points: u32,
    pub motor_s: f32,
    pub motor_b23: f32,
    pub motor_b31: f32,
    pub motor_b12: f32,
    pub motor_d01: f32,
    pub motor_d02: f32,
    pub motor_d03: f32,
    pub motor_e0123: f32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

impl PgaTransformPushConstants {
    pub fn new(num_points: u32, motor: &crate::pga::PgaMotor) -> Self {
        Self {
            num_points,
            motor_s: motor.s,
            motor_b23: motor.b23,
            motor_b31: motor.b31,
            motor_b12: motor.b12,
            motor_d01: motor.d01,
            motor_d02: motor.d02,
            motor_d03: motor.d03,
            motor_e0123: motor.e0123,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        }
    }
}

/// Push constant payload for 3D Conformal Geometric Algebra (CGA) spherical inversion on GPU.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct CgaTransformPushConstants {
    pub num_points: u32,
    pub op_type: u32,
    pub sphere_cx: f32,
    pub sphere_cy: f32,
    pub sphere_cz: f32,
    pub sphere_radius: f32,
    pub param_lambda: f32,
    pub param_dy: f32,
    pub param_dz: f32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

impl CgaTransformPushConstants {
    pub fn spherical_inversion(num_points: u32, center: [f32; 3], radius: f32) -> Self {
        Self {
            num_points,
            op_type: 0,
            sphere_cx: center[0],
            sphere_cy: center[1],
            sphere_cz: center[2],
            sphere_radius: radius,
            param_lambda: 0.0,
            param_dy: 0.0,
            param_dz: 0.0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        }
    }

    pub fn dilation(num_points: u32, factor: f32) -> Self {
        Self {
            num_points,
            op_type: 1,
            sphere_cx: 0.0,
            sphere_cy: 0.0,
            sphere_cz: 0.0,
            sphere_radius: 0.0,
            param_lambda: factor,
            param_dy: 0.0,
            param_dz: 0.0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        }
    }

    pub fn translation(num_points: u32, shift: [f32; 3]) -> Self {
        Self {
            num_points,
            op_type: 2,
            sphere_cx: 0.0,
            sphere_cy: 0.0,
            sphere_cz: 0.0,
            sphere_radius: 0.0,
            param_lambda: shift[0],
            param_dy: shift[1],
            param_dz: shift[2],
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        }
    }
}

/// Push constant payload for unified Cl(3, 0) multivector batch operations on GPU.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct GaCl3BatchPushConstants {
    pub num_elements: u32,
    pub op_code: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

impl GaCl3BatchPushConstants {
    pub fn new(num_elements: u32, op_code: u32) -> Self {
        Self {
            num_elements,
            op_code,
            _pad0: 0,
            _pad1: 0,
        }
    }
}

/// Push constant payload for Poincare hyperbolic and conformal batch operations on GPU.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct PoincareBatchPushConstants {
    pub num_elements: u32,
    pub op_code: u32,
    pub sphere_cx: f32,
    pub sphere_cy: f32,
    pub sphere_cz: f32,
    pub sphere_radius: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

impl PoincareBatchPushConstants {
    pub fn new(
        num_elements: u32,
        op_code: u32,
        sphere_center: [f32; 3],
        sphere_radius: f32,
    ) -> Self {
        Self {
            num_elements,
            op_code,
            sphere_cx: sphere_center[0],
            sphere_cy: sphere_center[1],
            sphere_cz: sphere_center[2],
            sphere_radius,
            _pad0: 0,
            _pad1: 0,
        }
    }
}

/// Push constant payload for Cl(2, 0) planar multivector batch operations (`0..=4`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Cl2BatchPushConstants {
    pub num_elements: u32,
    pub op_code: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

impl Cl2BatchPushConstants {
    pub fn new(num_elements: u32, op_code: u32) -> Self {
        Self {
            num_elements,
            op_code,
            _pad0: 0,
            _pad1: 0,
        }
    }
}

/// Push constant payload for Quaternion / DualQuaternion batch operations (`0..=2`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct QuatBatchPushConstants {
    pub num_elements: u32,
    pub op_code: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

impl QuatBatchPushConstants {
    pub fn new(num_elements: u32, op_code: u32) -> Self {
        Self {
            num_elements,
            op_code,
            _pad0: 0,
            _pad1: 0,
        }
    }
}

/// Push constant payload for Spacetime Algebra Cl(1, 3) batch operations (`0..=1`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct StaBatchPushConstants {
    pub num_elements: u32,
    pub op_code: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

impl StaBatchPushConstants {
    pub fn new(num_elements: u32, op_code: u32) -> Self {
        Self {
            num_elements,
            op_code,
            _pad0: 0,
            _pad1: 0,
        }
    }
}

/// Push constant payload for E8/D8 lattice projection and 8-pt FWHT batch operations (`0..=2`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct QuantLatticeBatchPushConstants {
    pub num_elements: u32,
    pub op_code: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

impl QuantLatticeBatchPushConstants {
    pub fn new(num_elements: u32, op_code: u32) -> Self {
        Self {
            num_elements,
            op_code,
            _pad0: 0,
            _pad1: 0,
        }
    }
}

/// Push constant payload for 2D NaN-masked discrete curvature & pullback metric kernels (`0..=2`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct ManifoldGridBatchPushConstants {
    pub rows: u32,
    pub cols: u32,
    pub dim: u32,
    pub op_code: u32,
    pub dr: f32,
    pub dc: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

impl ManifoldGridBatchPushConstants {
    pub fn new(rows: u32, cols: u32, dim: u32, op_code: u32, dr: f32, dc: f32) -> Self {
        Self {
            rows,
            cols,
            dim,
            op_code,
            dr,
            dc,
            _pad0: 0,
            _pad1: 0,
        }
    }
}

/// Push constant payload for statistical-manifold Fisher-Rao & pairwise L2 batch kernels (`0..=2`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct StatLatentBatchPushConstants {
    pub n_a: u32,
    pub n_b: u32,
    pub dim: u32,
    pub op_code: u32,
}

impl StatLatentBatchPushConstants {
    pub fn new(n_a: u32, n_b: u32, dim: u32, op_code: u32) -> Self {
        Self {
            n_a,
            n_b,
            dim,
            op_code,
        }
    }
}

/// Push constant payload for deployable spectral fields, Procrustes apply, and
/// isometry-error partial reduction kernels (`0..=3`, 32 bytes exact).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "bytemuck", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct SpectralAlignBatchPushConstants {
    pub n_a: u32,
    pub n_b: u32,
    pub param0: u32,
    pub param1: u32,
    pub alpha: f32,
    pub op_code: u32,
    pub interp_mode: u32,
    pub flags: u32,
}

impl SpectralAlignBatchPushConstants {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_a: u32,
        n_b: u32,
        param0: u32,
        param1: u32,
        alpha: f32,
        op_code: u32,
        interp_mode: u32,
        flags: u32,
    ) -> Self {
        Self {
            n_a,
            n_b,
            param0,
            param1,
            alpha,
            op_code,
            interp_mode,
            flags,
        }
    }
}

#[cfg(feature = "cuda")]
mod cuda_device_repr_impls {
    use super::*;
    use cudarc::driver::DeviceRepr;

    macro_rules! impl_device_repr {
        ($($ty:ty),+ $(,)?) => {
            $(
                unsafe impl DeviceRepr for $ty {}
            )+
        };
    }

    impl_device_repr!(
        RopePushConstants,
        SiluMulPushConstants,
        RmsNormPushConstants,
        VecAddPushConstants,
        PgaTransformPushConstants,
        CgaTransformPushConstants,
        GaCl3BatchPushConstants,
        PoincareBatchPushConstants,
        Cl2BatchPushConstants,
        QuatBatchPushConstants,
        StaBatchPushConstants,
        QuantLatticeBatchPushConstants,
        ManifoldGridBatchPushConstants,
        StatLatentBatchPushConstants,
        SpectralAlignBatchPushConstants,
    );
}
