// ============================================================================
// VERSORC-MATH: UNIVERSAL GPU DEVICE DISCOVERY, SMART MEMORY & CUDA/VULKAN RUNTIME
// License: Apache-2.0
//
// Strictly additive universal GPU layer: CPU SIMD (`*_auto`, `sp2`, `Cl3Rotor`)
// remains intact and acts as automatic fallback when no GPU backend is active.
// ============================================================================

use std::fmt;

/// Physical compute execution backend selected or discovered on the host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComputeBackendKind {
    Cuda,
    Vulkan,
    CpuFallback,
}

impl fmt::Display for ComputeBackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cuda => write!(f, "CUDA"),
            Self::Vulkan => write!(f, "Vulkan"),
            Self::CpuFallback => write!(f, "CPU-SIMD"),
        }
    }
}

/// Physical memory hierarchy & transfer strategy selected for the active device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceMemoryTier {
    /// Coherent shared system/device memory (integrated/UMA architectures).
    UnifiedMemory,
    /// Vulkan discrete device-local VRAM with PCIe Resizable BAR zero-copy host mapping.
    DiscreteReBar,
    /// Vulkan discrete device-local VRAM transferred via DMA staging buffers.
    DiscreteStaged,
    /// CUDA unified/managed virtual memory (`cuMemAllocManaged`).
    CudaUnifiedManaged,
    /// CUDA discrete VRAM/HBM paired with page-locked pinned host buffers for async DMA.
    CudaDiscretePinned,
    /// Pure host memory used by CPU SIMD (`AVX2`/`FMA`/`NEON` + Rayon) paths.
    HostCpuSimd,
}

impl fmt::Display for DeviceMemoryTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnifiedMemory => write!(f, "Unified Coherent Memory (UMA)"),
            Self::DiscreteReBar => write!(f, "Discrete VRAM/HBM (PCIe ReBAR Zero-Copy)"),
            Self::DiscreteStaged => write!(f, "Discrete VRAM/HBM (DMA Staged)"),
            Self::CudaUnifiedManaged => write!(f, "CUDA Unified/Managed Memory"),
            Self::CudaDiscretePinned => write!(f, "CUDA Discrete VRAM/HBM (Pinned Async DMA)"),
            Self::HostCpuSimd => write!(f, "Host CPU SIMD Memory"),
        }
    }
}

/// Detailed hardware & memory introspection descriptor across Vulkan, CUDA, and CPU fallback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComputeDeviceCapabilities {
    pub backend: ComputeBackendKind,
    pub device_index: usize,
    pub device_name: String,
    pub is_discrete: bool,
    pub supports_float64: bool,
    pub total_vram_bytes: u64,
    pub memory_tier: DeviceMemoryTier,
    pub supports_rebar: bool,
    pub supports_unified_memory: bool,
    pub supports_pinned_async: bool,
    pub api_version: String,
}

impl ComputeDeviceCapabilities {
    /// Default host CPU capability descriptor used when no GPU backend is active.
    pub fn host_cpu() -> Self {
        Self {
            backend: ComputeBackendKind::CpuFallback,
            device_index: 0,
            device_name: format!("CPU SIMD ({})", std::env::consts::ARCH),
            is_discrete: false,
            supports_float64: true,
            total_vram_bytes: 0,
            memory_tier: DeviceMemoryTier::HostCpuSimd,
            supports_rebar: false,
            supports_unified_memory: true,
            supports_pinned_async: false,
            api_version: "CPU".to_string(),
        }
    }
}

/// Safe non-panicking probe discovering all available CUDA and Vulkan compute devices.
///
/// Missing GPU drivers (`libcuda.so` / `libvulkan.so`) never panic or error out:
/// drivers that are absent are simply skipped.
pub fn probe_compute_devices() -> Vec<ComputeDeviceCapabilities> {
    #[allow(unused_mut)]
    let mut out = Vec::new();

    #[cfg(feature = "cuda")]
    if let Ok(mut cuda_devs) = cuda::probe_devices() {
        out.append(&mut cuda_devs);
    }

    #[cfg(feature = "vulkan")]
    if let Ok(mut vk_devs) = vulkan_introspect::probe_capabilities() {
        out.append(&mut vk_devs);
    }

    out
}

#[cfg(feature = "vulkan")]
pub mod vulkan_introspect {
    use super::{ComputeBackendKind, ComputeDeviceCapabilities, DeviceMemoryTier};
    use ash::{vk, Entry};
    use std::ffi::CStr;

    pub(crate) fn inspect_physical_device(
        instance: &ash::Instance,
        pdev: vk::PhysicalDevice,
        device_index: usize,
    ) -> ComputeDeviceCapabilities {
        let props = unsafe { instance.get_physical_device_properties(pdev) };
        let features = unsafe { instance.get_physical_device_features(pdev) };
        let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };

        let device_name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let is_discrete = props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
        let supports_float64 = features.shader_float64 == vk::TRUE;

        let mut total_vram_bytes = 0u64;
        for heap in mem_props.memory_heaps[..mem_props.memory_heap_count as usize].iter() {
            if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                total_vram_bytes += heap.size;
            }
        }

        let mut supports_rebar = false;
        for mem_type in mem_props.memory_types[..mem_props.memory_type_count as usize].iter() {
            let flags = mem_type.property_flags;
            if flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                && flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
                && flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT)
            {
                supports_rebar = true;
                break;
            }
        }

        let is_unified = !is_discrete;
        let memory_tier = if is_unified {
            DeviceMemoryTier::UnifiedMemory
        } else if supports_rebar {
            DeviceMemoryTier::DiscreteReBar
        } else {
            DeviceMemoryTier::DiscreteStaged
        };

        let api_version = format!(
            "{}.{}.{}",
            vk::api_version_major(props.api_version),
            vk::api_version_minor(props.api_version),
            vk::api_version_patch(props.api_version),
        );

        ComputeDeviceCapabilities {
            backend: ComputeBackendKind::Vulkan,
            device_index,
            device_name,
            is_discrete,
            supports_float64,
            total_vram_bytes,
            memory_tier,
            supports_rebar,
            supports_unified_memory: is_unified,
            supports_pinned_async: supports_rebar || is_unified,
            api_version,
        }
    }

    pub(crate) fn create_portable_vulkan_instance(
        entry: &Entry,
        app_info: &vk::ApplicationInfo<'_>,
    ) -> Result<ash::Instance, String> {
        let port_enum = c"VK_KHR_portability_enumeration";
        let has_portability = unsafe { entry.enumerate_instance_extension_properties(None) }
            .map(|exts| {
                exts.iter().any(|ext| {
                    (unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) }) == port_enum
                })
            })
            .unwrap_or(false);

        let ext_ptrs = [port_enum.as_ptr()];
        let mut create_info = vk::InstanceCreateInfo::default().application_info(app_info);
        if has_portability {
            create_info = create_info
                .flags(vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR)
                .enabled_extension_names(&ext_ptrs);
        }

        unsafe {
            entry
                .create_instance(&create_info, None)
                .map_err(|e| format!("vkCreateInstance failed: {}", e))
        }
    }

    pub fn probe_capabilities() -> Result<Vec<ComputeDeviceCapabilities>, String> {
        let entry =
            unsafe { Entry::load().map_err(|e| format!("Vulkan loader unavailable: {}", e))? };
        let app_info = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 1, 0));
        let instance = create_portable_vulkan_instance(&entry, &app_info)?;

        let res = (|| -> Result<Vec<ComputeDeviceCapabilities>, String> {
            let pdevices = unsafe {
                instance
                    .enumerate_physical_devices()
                    .map_err(|e| format!("vkEnumeratePhysicalDevices failed: {}", e))?
            };
            let mut devs = Vec::new();
            for (idx, pdev) in pdevices.into_iter().enumerate() {
                let qf_props =
                    unsafe { instance.get_physical_device_queue_family_properties(pdev) };
                if qf_props
                    .iter()
                    .any(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
                {
                    devs.push(inspect_physical_device(&instance, pdev, idx));
                }
            }
            Ok(devs)
        })();

        unsafe {
            instance.destroy_instance(None);
        }
        res
    }
}

#[cfg(feature = "cuda")]
pub mod cuda {
    use super::{ComputeBackendKind, ComputeDeviceCapabilities, DeviceMemoryTier};
    use crate::gpu::common::{
        validate_cga_transform, validate_cl3_batch, validate_pga_lengths, validate_poincare_batch,
        validate_rmsnorm, validate_rope, validate_silu_mul, validate_vec_add, WORKGROUP_SIZE_1D,
    };
    use crate::gpu::shaders::{
        CgaTransformPushConstants, Cl2BatchPushConstants, GaCl3BatchPushConstants,
        ManifoldGridBatchPushConstants, PgaTransformPushConstants, PoincareBatchPushConstants,
        QuantLatticeBatchPushConstants, QuatBatchPushConstants, RmsNormPushConstants,
        RopePushConstants, SiluMulPushConstants, SpectralAlignBatchPushConstants,
        StaBatchPushConstants, StatLatentBatchPushConstants, VecAddPushConstants,
        CGA_TRANSFORM_CUDA_CU, CGA_TRANSFORM_PTX, CL2_BATCH_CUDA_CU, CL2_BATCH_PTX,
        GA_CL3_BATCH_CUDA_CU, GA_CL3_BATCH_PTX, MANIFOLD_GRID_BATCH_CUDA_CU,
        MANIFOLD_GRID_BATCH_PTX, PGA_TRANSFORM_CUDA_CU, PGA_TRANSFORM_PTX,
        POINCARE_MOBIUS_BATCH_CUDA_CU, POINCARE_MOBIUS_BATCH_PTX, QUANT_LATTICE_BATCH_CUDA_CU,
        QUANT_LATTICE_BATCH_PTX, QUAT_BATCH_CUDA_CU, QUAT_BATCH_PTX, RMSNORM_CUDA_CU, RMSNORM_PTX,
        ROPE_CUDA_CU, ROPE_PTX, SILU_MUL_CUDA_CU, SILU_MUL_PTX, SLANG_CUDA_PRELUDE_CUH,
        SPECTRAL_ALIGN_BATCH_CUDA_CU, SPECTRAL_ALIGN_BATCH_PTX, STAT_LATENT_BATCH_CUDA_CU,
        STAT_LATENT_BATCH_PTX, STA_BATCH_CUDA_CU, STA_BATCH_PTX, VEC_ADD_CUDA_CU, VEC_ADD_PTX,
    };
    use crate::pga::PgaMotor;
    pub use cudarc::cublas::sys::cublasOperation_t;
    pub use cudarc::cublas::{CudaBlas, Gemm, GemmConfig};
    use cudarc::driver::{
        sys, CudaContext, CudaModule, CudaStream, LaunchArgs, LaunchConfig, PinnedHostSlice,
        UnifiedSlice,
    };
    pub use cudarc::driver::{CudaFunction, CudaSlice, DeviceRepr, PushKernelArg, ValidAsZeroBits};
    use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions, Ptx};
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    /// Safe non-panicking check confirming CUDA Driver library (`libcuda`/`nvcuda`) exists.
    pub fn is_cuda_driver_available() -> bool {
        unsafe { cudarc::driver::sys::is_culib_present() }
    }

    /// Safe non-panicking check confirming cuBLAS library (`libcublas`) exists.
    pub fn is_cublas_available() -> bool {
        unsafe { cudarc::cublas::sys::is_culib_present() }
    }

    /// Safe non-panicking check confirming NVRTC runtime compiler library exists.
    pub fn is_nvrtc_available() -> bool {
        unsafe { cudarc::nvrtc::sys::is_culib_present() }
    }

    /// Slang-compiled compute kernels embedded as AOT PTX + RTC CUDA fallback sources.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum SlangKernelId {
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

    struct SlangCudaKernelSpec {
        cache_key: &'static str,
        rtc_cache_key: &'static str,
        ptx_src: &'static str,
        cu_body_src: &'static str,
        entry_fn: &'static str,
    }

    impl SlangKernelId {
        fn spec(self) -> SlangCudaKernelSpec {
            match self {
                Self::PgaTransform => SlangCudaKernelSpec {
                    cache_key: "slang_pga_transform",
                    rtc_cache_key: "slang_rtc_pga_transform",
                    ptx_src: PGA_TRANSFORM_PTX,
                    cu_body_src: PGA_TRANSFORM_CUDA_CU,
                    entry_fn: "versorc_pga_transform",
                },
                Self::VecAdd => SlangCudaKernelSpec {
                    cache_key: "slang_vec_add",
                    rtc_cache_key: "slang_rtc_vec_add",
                    ptx_src: VEC_ADD_PTX,
                    cu_body_src: VEC_ADD_CUDA_CU,
                    entry_fn: "versorc_vec_add",
                },
                Self::Cl3Batch => SlangCudaKernelSpec {
                    cache_key: "slang_ga_cl3_batch",
                    rtc_cache_key: "slang_rtc_ga_cl3_batch",
                    ptx_src: GA_CL3_BATCH_PTX,
                    cu_body_src: GA_CL3_BATCH_CUDA_CU,
                    entry_fn: "versorc_ga_cl3_batch",
                },
                Self::PoincareBatch => SlangCudaKernelSpec {
                    cache_key: "slang_poincare_mobius_batch",
                    rtc_cache_key: "slang_rtc_poincare_mobius_batch",
                    ptx_src: POINCARE_MOBIUS_BATCH_PTX,
                    cu_body_src: POINCARE_MOBIUS_BATCH_CUDA_CU,
                    entry_fn: "versorc_poincare_mobius_batch",
                },
                Self::CgaTransform => SlangCudaKernelSpec {
                    cache_key: "slang_cga_transform",
                    rtc_cache_key: "slang_rtc_cga_transform",
                    ptx_src: CGA_TRANSFORM_PTX,
                    cu_body_src: CGA_TRANSFORM_CUDA_CU,
                    entry_fn: "versorc_cga_transform",
                },
                Self::Rope => SlangCudaKernelSpec {
                    cache_key: "slang_rope",
                    rtc_cache_key: "slang_rtc_rope",
                    ptx_src: ROPE_PTX,
                    cu_body_src: ROPE_CUDA_CU,
                    entry_fn: "versorc_rope",
                },
                Self::RmsNorm => SlangCudaKernelSpec {
                    cache_key: "slang_rmsnorm",
                    rtc_cache_key: "slang_rtc_rmsnorm",
                    ptx_src: RMSNORM_PTX,
                    cu_body_src: RMSNORM_CUDA_CU,
                    entry_fn: "versorc_rmsnorm",
                },
                Self::SiluMul => SlangCudaKernelSpec {
                    cache_key: "slang_silu_mul",
                    rtc_cache_key: "slang_rtc_silu_mul",
                    ptx_src: SILU_MUL_PTX,
                    cu_body_src: SILU_MUL_CUDA_CU,
                    entry_fn: "versorc_silu_mul",
                },
                Self::Cl2Batch => SlangCudaKernelSpec {
                    cache_key: "slang_cl2_batch",
                    rtc_cache_key: "slang_rtc_cl2_batch",
                    ptx_src: CL2_BATCH_PTX,
                    cu_body_src: CL2_BATCH_CUDA_CU,
                    entry_fn: "versorc_cl2_batch",
                },
                Self::QuatBatch => SlangCudaKernelSpec {
                    cache_key: "slang_quat_batch",
                    rtc_cache_key: "slang_rtc_quat_batch",
                    ptx_src: QUAT_BATCH_PTX,
                    cu_body_src: QUAT_BATCH_CUDA_CU,
                    entry_fn: "versorc_quat_batch",
                },
                Self::StaBatch => SlangCudaKernelSpec {
                    cache_key: "slang_sta_batch",
                    rtc_cache_key: "slang_rtc_sta_batch",
                    ptx_src: STA_BATCH_PTX,
                    cu_body_src: STA_BATCH_CUDA_CU,
                    entry_fn: "versorc_sta_batch",
                },
                Self::QuantLatticeBatch => SlangCudaKernelSpec {
                    cache_key: "slang_quant_lattice_batch",
                    rtc_cache_key: "slang_rtc_quant_lattice_batch",
                    ptx_src: QUANT_LATTICE_BATCH_PTX,
                    cu_body_src: QUANT_LATTICE_BATCH_CUDA_CU,
                    entry_fn: "versorc_quant_lattice_batch",
                },
                Self::ManifoldGridBatch => SlangCudaKernelSpec {
                    cache_key: "slang_manifold_grid_batch",
                    rtc_cache_key: "slang_rtc_manifold_grid_batch",
                    ptx_src: MANIFOLD_GRID_BATCH_PTX,
                    cu_body_src: MANIFOLD_GRID_BATCH_CUDA_CU,
                    entry_fn: "versorc_manifold_grid_batch",
                },
                Self::StatLatentBatch => SlangCudaKernelSpec {
                    cache_key: "slang_stat_latent_batch",
                    rtc_cache_key: "slang_rtc_stat_latent_batch",
                    ptx_src: STAT_LATENT_BATCH_PTX,
                    cu_body_src: STAT_LATENT_BATCH_CUDA_CU,
                    entry_fn: "versorc_stat_latent_batch",
                },
                Self::SpectralAlignBatch => SlangCudaKernelSpec {
                    cache_key: "slang_spectral_align_batch",
                    rtc_cache_key: "slang_rtc_spectral_align_batch",
                    ptx_src: SPECTRAL_ALIGN_BATCH_PTX,
                    cu_body_src: SPECTRAL_ALIGN_BATCH_CUDA_CU,
                    entry_fn: "versorc_spectral_align_batch",
                },
            }
        }
    }

    fn query_context_capabilities(
        ctx: &Arc<CudaContext>,
        ordinal: usize,
    ) -> Result<ComputeDeviceCapabilities, String> {
        let device_name = ctx
            .name()
            .map_err(|e| format!("CUDA device name query failed: {:?}", e))?;
        let (_, total_mem) = ctx
            .mem_get_info()
            .map_err(|e| format!("CUDA mem_get_info failed: {:?}", e))?;
        let integrated = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_INTEGRATED)
            .unwrap_or(0)
            != 0;
        let managed_mem = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY)
            .unwrap_or(0)
            != 0;
        let concurrent_managed = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS)
            .unwrap_or(0)
            != 0;
        let cc_major = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .unwrap_or(0);
        let cc_minor = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .unwrap_or(0);

        let is_discrete = !integrated;
        let use_unified_tier = integrated && managed_mem && concurrent_managed;
        let memory_tier = if use_unified_tier {
            DeviceMemoryTier::CudaUnifiedManaged
        } else {
            DeviceMemoryTier::CudaDiscretePinned
        };

        Ok(ComputeDeviceCapabilities {
            backend: ComputeBackendKind::Cuda,
            device_index: ordinal,
            device_name,
            is_discrete,
            supports_float64: cc_major >= 2,
            total_vram_bytes: total_mem as u64,
            memory_tier,
            supports_rebar: false,
            supports_unified_memory: managed_mem,
            supports_pinned_async: true,
            api_version: format!("CUDA SM {}.{}", cc_major, cc_minor),
        })
    }

    /// Discovers all CUDA devices safely (returns empty `Vec` if `libcuda` is absent).
    pub fn probe_devices() -> Result<Vec<ComputeDeviceCapabilities>, String> {
        if !is_cuda_driver_available() {
            return Ok(Vec::new());
        }
        let count = CudaContext::device_count()
            .map_err(|e| format!("CUDA cuDeviceGetCount failed: {:?}", e))?;
        let mut devs = Vec::new();
        for ordinal in 0..(count.max(0) as usize) {
            if let Ok(ctx) = CudaContext::new(ordinal) {
                if let Ok(caps) = query_context_capabilities(&ctx, ordinal) {
                    devs.push(caps);
                }
            }
        }
        Ok(devs)
    }

    /// Grid/block launch dimensions matching standard 3D compute dispatch semantics.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct CudaLaunchDims {
        pub grid_dim: (u32, u32, u32),
        pub block_dim: (u32, u32, u32),
        pub shared_mem_bytes: u32,
    }

    impl CudaLaunchDims {
        pub fn linear(num_elements: u32, threads_per_block: u32) -> Self {
            let block = threads_per_block.max(1);
            let grid = num_elements.max(1).div_ceil(block);
            Self {
                grid_dim: (grid, 1, 1),
                block_dim: (block, 1, 1),
                shared_mem_bytes: 0,
            }
        }

        pub fn grid_2d(nx: u32, ny: u32, block_x: u32, block_y: u32) -> Self {
            let bx = block_x.max(1);
            let by = block_y.max(1);
            Self {
                grid_dim: (nx.max(1).div_ceil(bx), ny.max(1).div_ceil(by), 1),
                block_dim: (bx, by, 1),
                shared_mem_bytes: 0,
            }
        }
    }

    /// Smart device buffer automatically choosing page-locked pinned DMA or unified managed memory.
    pub enum SmartCudaBuffer<T: DeviceRepr + ValidAsZeroBits> {
        /// Unified coherent managed memory accessible directly by CPU and GPU.
        Unified(UnifiedSlice<T>),
        /// Resident device VRAM allocation paired with portable page-locked host buffer for fast DMA.
        DevicePinned {
            device: CudaSlice<T>,
            pinned: PinnedHostSlice<T>,
        },
    }

    impl<T: DeviceRepr + ValidAsZeroBits> SmartCudaBuffer<T> {
        pub fn len(&self) -> usize {
            match self {
                Self::Unified(u) => u.len(),
                Self::DevicePinned { device, .. } => device.len(),
            }
        }

        pub fn is_empty(&self) -> bool {
            self.len() == 0
        }

        pub fn is_unified(&self) -> bool {
            matches!(self, Self::Unified(_))
        }

        /// Upload host slice to GPU using coherent write or async pinned DMA transfer.
        pub fn upload(&mut self, stream: &Arc<CudaStream>, data: &[T]) -> Result<(), String>
        where
            T: Copy,
        {
            let cap = self.len();
            if data.len() > cap {
                return Err(format!(
                    "SmartCudaBuffer upload length {} exceeds capacity {}",
                    data.len(),
                    cap
                ));
            }
            if data.is_empty() {
                return Ok(());
            }
            match self {
                Self::Unified(u) => {
                    let dst = u
                        .as_mut_slice()
                        .map_err(|e| format!("Unified upload lock failed: {:?}", e))?;
                    dst[..data.len()].copy_from_slice(data);
                    Ok(())
                }
                Self::DevicePinned { device, pinned } => {
                    let host_buf = pinned
                        .as_mut_slice()
                        .map_err(|e| format!("Pinned host upload lock failed: {:?}", e))?;
                    host_buf[..data.len()].copy_from_slice(data);
                    if data.len() == cap {
                        stream
                            .memcpy_htod(pinned, device)
                            .map_err(|e| format!("CUDA pinned memcpy_htod failed: {:?}", e))?;
                    } else {
                        let mut view = device.slice_mut(0..data.len());
                        stream
                            .memcpy_htod(data, &mut view)
                            .map_err(|e| format!("CUDA slice memcpy_htod failed: {:?}", e))?;
                    }
                    // cudarc skips per-buffer event recording in single-stream contexts;
                    // synchronize so pinned memory is safe to reuse or drop immediately.
                    stream
                        .synchronize()
                        .map_err(|e| format!("CUDA upload synchronize failed: {:?}", e))?;
                    Ok(())
                }
            }
        }

        /// Download device results back to host slice after synchronizing stream if needed.
        pub fn download(&mut self, stream: &Arc<CudaStream>, out: &mut [T]) -> Result<(), String>
        where
            T: Copy,
        {
            let cap = self.len();
            if out.len() > cap {
                return Err(format!(
                    "SmartCudaBuffer download length {} exceeds capacity {}",
                    out.len(),
                    cap
                ));
            }
            if out.is_empty() {
                return Ok(());
            }
            match self {
                Self::Unified(u) => {
                    stream
                        .synchronize()
                        .map_err(|e| format!("CUDA stream synchronize failed: {:?}", e))?;
                    let src = u
                        .as_slice()
                        .map_err(|e| format!("Unified readback lock failed: {:?}", e))?;
                    out.copy_from_slice(&src[..out.len()]);
                    Ok(())
                }
                Self::DevicePinned { device, pinned } => {
                    if out.len() == cap {
                        stream
                            .memcpy_dtoh(device, pinned)
                            .map_err(|e| format!("CUDA pinned memcpy_dtoh failed: {:?}", e))?;
                        // cudarc skips event recording in single-stream mode, so explicitly
                        // synchronize the stream before reading back from pinned host memory.
                        stream
                            .synchronize()
                            .map_err(|e| format!("CUDA download synchronize failed: {:?}", e))?;
                        let src = pinned
                            .as_slice()
                            .map_err(|e| format!("Pinned host readback sync failed: {:?}", e))?;
                        out.copy_from_slice(&src[..out.len()]);
                    } else {
                        let view = device.slice(0..out.len());
                        stream
                            .memcpy_dtoh(&view, out)
                            .map_err(|e| format!("CUDA slice memcpy_dtoh failed: {:?}", e))?;
                        stream
                            .synchronize()
                            .map_err(|e| format!("CUDA stream synchronize failed: {:?}", e))?;
                    }
                    Ok(())
                }
            }
        }
        /// Return the raw CUDA device pointer (`CUdeviceptr`) after synchronizing `stream`.
        pub fn raw_device_ptr(&self, stream: &Arc<CudaStream>) -> Result<u64, String> {
            use cudarc::driver::DevicePtr;
            stream
                .synchronize()
                .map_err(|e| format!("CUDA synchronize failed: {:?}", e))?;
            let ptr = match self {
                Self::Unified(u) => {
                    let (p, _sync) = u.device_ptr(stream);
                    p
                }
                Self::DevicePinned { device, .. } => {
                    let (p, _sync) = device.device_ptr(stream);
                    p
                }
            };
            Ok(ptr)
        }
    }

    /// Cached CUDA runtime managing device context, stream, PTX module registry, and smart memory.
    pub struct CudaComputeRuntime {
        pub context: Arc<CudaContext>,
        pub stream: Arc<CudaStream>,
        pub capabilities: ComputeDeviceCapabilities,
        modules: Mutex<HashMap<&'static str, Arc<CudaModule>>>,
    }

    impl CudaComputeRuntime {
        /// Initialize CUDA runtime on `ordinal` cleanly without panicking if driver is absent.
        pub fn init(ordinal: usize) -> Result<Self, String> {
            if !is_cuda_driver_available() {
                return Err("CUDA driver library (libcuda/nvcuda) not found on host".to_string());
            }
            let context = CudaContext::new(ordinal)
                .map_err(|e| format!("Failed initializing CUDA device {}: {:?}", ordinal, e))?;
            let capabilities = query_context_capabilities(&context, ordinal)?;
            let stream = context.default_stream();
            Ok(Self {
                context,
                stream,
                capabilities,
                modules: Mutex::new(HashMap::new()),
            })
        }

        /// Query `(free_bytes, total_bytes)` on the active CUDA device context.
        pub fn mem_get_info(&self) -> Result<(usize, usize), String> {
            self.context
                .mem_get_info()
                .map_err(|e| format!("CUDA mem_get_info failed: {:?}", e))
        }

        /// Allocate smart device buffer following detected device memory tier.
        pub fn alloc_smart<T: DeviceRepr + ValidAsZeroBits>(
            &self,
            len: usize,
        ) -> Result<SmartCudaBuffer<T>, String> {
            if self.capabilities.memory_tier == DeviceMemoryTier::CudaUnifiedManaged {
                let unified = unsafe { self.context.alloc_unified::<T>(len, true) }
                    .map_err(|e| format!("CUDA alloc_unified failed: {:?}", e))?;
                Ok(SmartCudaBuffer::Unified(unified))
            } else {
                let device = self
                    .stream
                    .alloc_zeros::<T>(len)
                    .map_err(|e| format!("CUDA device alloc_zeros failed: {:?}", e))?;
                let pinned = unsafe {
                    self.context
                        .alloc_pinned_with_flags::<T>(len, sys::CU_MEMHOSTALLOC_PORTABLE)
                }
                .map_err(|e| format!("CUDA pinned host allocation failed: {:?}", e))?;
                Ok(SmartCudaBuffer::DevicePinned { device, pinned })
            }
        }

        /// Allocate an explicit device-resident VRAM buffer (`CudaSlice<T>`) with zero host copy.
        pub fn alloc_device_zeros<T: DeviceRepr + ValidAsZeroBits>(
            &self,
            len: usize,
        ) -> Result<CudaSlice<T>, String> {
            self.stream
                .alloc_zeros::<T>(len)
                .map_err(|e| format!("CUDA alloc_zeros failed: {:?}", e))
        }

        /// Allocate an explicit coherent CUDA unified/managed buffer (`UnifiedSlice<T>`).
        pub fn alloc_unified_zero_copy<T: DeviceRepr + ValidAsZeroBits>(
            &self,
            len: usize,
        ) -> Result<UnifiedSlice<T>, String> {
            unsafe { self.context.alloc_unified::<T>(len, true) }
                .map_err(|e| format!("CUDA alloc_unified failed: {:?}", e))
        }

        /// Create a stream-bound cuBLAS handle for hardware-accelerated FP64/FP32 matrix ops.
        pub fn create_blas(&self) -> Result<CudaBlas, String> {
            if !is_cublas_available() {
                return Err("cuBLAS shared library (libcublas) not found on host".to_string());
            }
            CudaBlas::new(self.stream.clone())
                .map_err(|e| format!("cuBLAS handle creation failed: {:?}", e))
        }

        /// Load (or fetch cached) PTX module under `cache_key`.
        pub fn load_ptx_module(
            &self,
            cache_key: &'static str,
            ptx_src: &str,
        ) -> Result<Arc<CudaModule>, String> {
            let mut guard = self
                .modules
                .lock()
                .map_err(|_| "CUDA module cache mutex poisoned".to_string())?;
            if let Some(existing) = guard.get(cache_key) {
                return Ok(existing.clone());
            }
            let module = self
                .context
                .load_module(Ptx::from_src(ptx_src))
                .map_err(|e| format!("CUDA PTX load failed for '{}': {:?}", cache_key, e))?;
            guard.insert(cache_key, module.clone());
            Ok(module)
        }

        /// Load kernel function from a cached or freshly loaded PTX module.
        pub fn load_ptx_function(
            &self,
            cache_key: &'static str,
            ptx_src: &str,
            entry_fn: &str,
        ) -> Result<CudaFunction, String> {
            let module = self.load_ptx_module(cache_key, ptx_src)?;
            module.load_function(entry_fn).map_err(|e| {
                format!(
                    "CUDA entry function '{}' not found in '{}': {:?}",
                    entry_fn, cache_key, e
                )
            })
        }

        /// Compile any Slang CUDA kernel body (reusing `SLANG_CUDA_PRELUDE_CUH`) via NVRTC
        /// targeting this device's compute capability, with module caching under `rtc_cache_key`.
        pub fn compile_slang_external_rtc_function(
            &self,
            rtc_cache_key: &'static str,
            cu_body_src: &str,
            entry_fn: &str,
        ) -> Result<CudaFunction, String> {
            if !is_nvrtc_available() {
                return Err(
                    "NVRTC shared library (libnvrtc) not found for PTX fallback".to_string()
                );
            }
            {
                let guard = self
                    .modules
                    .lock()
                    .map_err(|_| "CUDA module cache mutex poisoned".to_string())?;
                if let Some(existing) = guard.get(rtc_cache_key) {
                    return existing.load_function(entry_fn).map_err(|e| {
                        format!(
                            "CUDA NVRTC entry '{}' not found in '{}': {:?}",
                            entry_fn, rtc_cache_key, e
                        )
                    });
                }
            }

            let cc_major = self
                .context
                .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
                .unwrap_or(7);
            let cc_minor = self
                .context
                .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
                .unwrap_or(5);
            let src = format!("{}\n{}", SLANG_CUDA_PRELUDE_CUH, cu_body_src);
            let opts = CompileOptions {
                options: vec![
                    "-DSLANG_CUDA_STRUCTURED_BUFFER_NO_COUNT".to_string(),
                    format!("--gpu-architecture=compute_{}{}", cc_major, cc_minor),
                ],
                name: Some(format!("{}.cu", rtc_cache_key)),
                ..Default::default()
            };
            let ptx = compile_ptx_with_opts(src, opts).map_err(|e| {
                format!(
                    "Slang NVRTC compilation failed for '{}': {}",
                    rtc_cache_key, e
                )
            })?;
            let module = self.context.load_module(ptx).map_err(|e| {
                format!(
                    "CUDA module load failed after NVRTC for '{}': {:?}",
                    rtc_cache_key, e
                )
            })?;
            let mut guard = self
                .modules
                .lock()
                .map_err(|_| "CUDA module cache mutex poisoned".to_string())?;
            guard.insert(rtc_cache_key, module.clone());
            module.load_function(entry_fn).map_err(|e| {
                format!(
                    "CUDA entry '{}' not found after NVRTC compile: {:?}",
                    entry_fn, e
                )
            })
        }

        /// Load an external Slang AOT PTX kernel, transparently falling back to NVRTC
        /// (reusing Slang's shared CUDA prelude) if the driver rejects the PTX ISA version.
        pub fn load_slang_external_kernel(
            &self,
            cache_key: &'static str,
            rtc_cache_key: &'static str,
            ptx_src: &str,
            cu_body_src: &str,
            entry_fn: &str,
        ) -> Result<CudaFunction, String> {
            if let Ok(func) = self.load_ptx_function(cache_key, ptx_src, entry_fn) {
                return Ok(func);
            }
            self.compile_slang_external_rtc_function(rtc_cache_key, cu_body_src, entry_fn)
        }

        /// Explicitly compile a built-in Slang CUDA kernel via NVRTC.
        pub fn compile_slang_rtc_kernel(
            &self,
            kernel: SlangKernelId,
        ) -> Result<CudaFunction, String> {
            let spec = kernel.spec();
            self.compile_slang_external_rtc_function(
                spec.rtc_cache_key,
                spec.cu_body_src,
                spec.entry_fn,
            )
        }

        /// Load an embedded Slang AOT PTX kernel, transparently falling back to NVRTC
        /// targeting the host's native SM if the driver rejects the embedded PTX ISA version.
        pub fn load_slang_kernel(&self, kernel: SlangKernelId) -> Result<CudaFunction, String> {
            let spec = kernel.spec();
            self.load_slang_external_kernel(
                spec.cache_key,
                spec.rtc_cache_key,
                spec.ptx_src,
                spec.cu_body_src,
                spec.entry_fn,
            )
        }

        /// Allocate and upload a transient device VRAM buffer from a host slice.
        pub fn clone_to_device<T: DeviceRepr>(&self, data: &[T]) -> Result<CudaSlice<T>, String> {
            self.stream
                .clone_htod(data)
                .map_err(|e| format!("CUDA clone_htod failed: {:?}", e))
        }

        /// Read back a device `CudaSlice<T>` into `out` and synchronize the stream.
        pub fn copy_from_device<T: DeviceRepr>(
            &self,
            src: &CudaSlice<T>,
            out: &mut [T],
        ) -> Result<(), String> {
            self.stream
                .memcpy_dtoh(src, out)
                .map_err(|e| format!("CUDA memcpy_dtoh failed: {:?}", e))?;
            self.stream
                .synchronize()
                .map_err(|e| format!("CUDA readback synchronize failed: {:?}", e))
        }

        /// Return a `cudarc` `LaunchArgs` builder bound to this runtime's stream and `func`.
        pub fn launch_builder<'a>(&'a self, func: &'a CudaFunction) -> LaunchArgs<'a> {
            self.stream.launch_builder(func)
        }

        /// Launch a configured `LaunchArgs` builder and optionally synchronize the stream.
        pub fn finish_launch(
            &self,
            mut builder: LaunchArgs<'_>,
            dims: CudaLaunchDims,
            synchronize: bool,
        ) -> Result<(), String> {
            let cfg = LaunchConfig {
                grid_dim: dims.grid_dim,
                block_dim: dims.block_dim,
                shared_mem_bytes: dims.shared_mem_bytes,
            };
            unsafe { builder.launch(cfg) }
                .map_err(|e| format!("CUDA kernel launch failed: {:?}", e))?;
            if synchronize {
                self.stream
                    .synchronize()
                    .map_err(|e| format!("CUDA synchronize failed: {:?}", e))?;
            }
            Ok(())
        }

        /// Launch a loaded CUDA kernel with an argument builder closure and wait or stay async.
        pub fn launch_with<'a, F>(
            &'a self,
            func: &'a CudaFunction,
            dims: CudaLaunchDims,
            synchronize: bool,
            bind_args: F,
        ) -> Result<(), String>
        where
            F: FnOnce(&mut LaunchArgs<'a>),
        {
            let mut builder = self.stream.launch_builder(func);
            bind_args(&mut builder);
            self.finish_launch(builder, dims, synchronize)
        }

        /// Helper pushing one read-only `SmartCudaBuffer` argument into a kernel launch builder.
        pub fn push_smart_ref<'a, T: DeviceRepr + ValidAsZeroBits>(
            builder: &mut LaunchArgs<'a>,
            buf: &'a SmartCudaBuffer<T>,
        ) {
            match buf {
                SmartCudaBuffer::Unified(u) => {
                    builder.arg(u);
                }
                SmartCudaBuffer::DevicePinned { device, .. } => {
                    builder.arg(device);
                }
            }
        }

        /// Helper pushing one mutable `SmartCudaBuffer` argument into a kernel launch builder.
        pub fn push_smart_arg<'a, T: DeviceRepr + ValidAsZeroBits>(
            builder: &mut LaunchArgs<'a>,
            buf: &'a mut SmartCudaBuffer<T>,
        ) {
            match buf {
                SmartCudaBuffer::Unified(u) => {
                    builder.arg(u);
                }
                SmartCudaBuffer::DevicePinned { device, .. } => {
                    builder.arg(device);
                }
            }
        }

        /// Zero-copy device dispatch for `vec_add` (`y += x`) on persistent `SmartCudaBuffer`s.
        pub fn dispatch_vec_add_device(
            &self,
            x: &SmartCudaBuffer<f32>,
            y: &mut SmartCudaBuffer<f32>,
            num_elements: u32,
            synchronize: bool,
        ) -> Result<(), String> {
            let len = num_elements as usize;
            if x.len() < len || y.len() < len {
                return Err(format!(
                    "SmartCudaBuffer length smaller than num_elements={} (x={}, y={})",
                    len,
                    x.len(),
                    y.len()
                ));
            }
            if num_elements == 0 {
                return Ok(());
            }
            let func = self.load_slang_kernel(SlangKernelId::VecAdd)?;
            let pc = VecAddPushConstants::new(num_elements);
            self.launch_with(
                &func,
                CudaLaunchDims::linear(num_elements, WORKGROUP_SIZE_1D),
                synchronize,
                |args| {
                    args.arg(&pc);
                    Self::push_smart_ref(args, x);
                    Self::push_smart_arg(args, y);
                },
            )
        }

        /// Zero-copy device dispatch for `silu_mul` (`out = silu(gate) * up`) on persistent `SmartCudaBuffer`s.
        pub fn dispatch_silu_mul_device(
            &self,
            gate: &SmartCudaBuffer<f32>,
            up: &SmartCudaBuffer<f32>,
            out: &mut SmartCudaBuffer<f32>,
            num_elements: u32,
            synchronize: bool,
        ) -> Result<(), String> {
            let len = num_elements as usize;
            if gate.len() < len || up.len() < len || out.len() < len {
                return Err(format!(
                    "SmartCudaBuffer length smaller than num_elements={} (gate={}, up={}, out={})",
                    len,
                    gate.len(),
                    up.len(),
                    out.len()
                ));
            }
            if num_elements == 0 {
                return Ok(());
            }
            let func = self.load_slang_kernel(SlangKernelId::SiluMul)?;
            let pc = SiluMulPushConstants::new(num_elements);
            self.launch_with(
                &func,
                CudaLaunchDims::linear(num_elements, WORKGROUP_SIZE_1D),
                synchronize,
                |args| {
                    args.arg(&pc);
                    Self::push_smart_ref(args, gate);
                    Self::push_smart_ref(args, up);
                    Self::push_smart_arg(args, out);
                },
            )
        }

        /// Explicitly synchronize the CUDA compute stream.
        pub fn synchronize(&self) -> Result<(), String> {
            self.stream
                .synchronize()
                .map_err(|e| format!("CUDA synchronize failed: {:?}", e))
        }

        /// Zero-copy device dispatch for `rmsnorm` on persistent `SmartCudaBuffer`s.
        pub fn dispatch_rmsnorm_device(
            &self,
            x: &SmartCudaBuffer<f32>,
            gamma: &SmartCudaBuffer<f32>,
            out: &mut SmartCudaBuffer<f32>,
            d_model: u32,
            eps: f32,
            synchronize: bool,
        ) -> Result<(), String> {
            let len = d_model as usize;
            if x.len() < len || gamma.len() < len || out.len() < len {
                return Err(format!(
                    "SmartCudaBuffer length smaller than d_model={} (x={}, gamma={}, out={})",
                    len,
                    x.len(),
                    gamma.len(),
                    out.len()
                ));
            }
            if d_model == 0 {
                return Ok(());
            }
            let func = self.load_slang_kernel(SlangKernelId::RmsNorm)?;
            let pc = RmsNormPushConstants::new(d_model, eps, 0);
            let dims = CudaLaunchDims {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            self.launch_with(&func, dims, synchronize, |args| {
                args.arg(&pc);
                Self::push_smart_ref(args, x);
                Self::push_smart_ref(args, gamma);
                Self::push_smart_arg(args, out);
            })
        }

        /// Zero-copy device dispatch for `cl3_batch` (`op_code` `0..=12`) on persistent `SmartCudaBuffer`s.
        pub fn dispatch_cl3_batch_device(
            &self,
            a: &SmartCudaBuffer<f32>,
            b: &SmartCudaBuffer<f32>,
            op_code: u32,
            out: &mut SmartCudaBuffer<f32>,
            num_elements: u32,
            synchronize: bool,
        ) -> Result<(), String> {
            if op_code > 12 {
                return Err(format!(
                    "Invalid Cl(3, 0) batch op_code {} (expected 0..=12)",
                    op_code
                ));
            }
            let need = (num_elements as usize)
                .checked_mul(8)
                .ok_or_else(|| "Cl3 device buffer element count overflow".to_string())?;
            let is_unary = (8..=12).contains(&op_code);
            if a.len() < need || out.len() < need || (!is_unary && b.len() < need) {
                return Err(format!(
                    "SmartCudaBuffer length smaller than required {} floats (a={}, b={}, out={})",
                    need,
                    a.len(),
                    b.len(),
                    out.len()
                ));
            }
            if num_elements == 0 {
                return Ok(());
            }
            let func = self.load_slang_kernel(SlangKernelId::Cl3Batch)?;
            let pc = GaCl3BatchPushConstants::new(num_elements, op_code);
            self.launch_with(
                &func,
                CudaLaunchDims::linear(num_elements, WORKGROUP_SIZE_1D),
                synchronize,
                |args| {
                    args.arg(&pc);
                    Self::push_smart_ref(args, a);
                    Self::push_smart_ref(args, b);
                    Self::push_smart_arg(args, out);
                },
            )
        }

        /// Zero-copy device dispatch for in-place `rope` on a persistent `SmartCudaBuffer`.
        #[allow(clippy::too_many_arguments)]
        pub fn dispatch_rope_device(
            &self,
            q: &mut SmartCudaBuffer<f32>,
            pos: u32,
            n_heads: u32,
            head_dim: u32,
            rope_theta: f32,
            is_neox: bool,
            synchronize: bool,
        ) -> Result<(), String> {
            let need = (n_heads as usize)
                .checked_mul(head_dim as usize)
                .ok_or_else(|| "RoPE element count overflow".to_string())?;
            if q.len() < need {
                return Err(format!(
                    "SmartCudaBuffer length {} smaller than n_heads*head_dim={}",
                    q.len(),
                    need
                ));
            }
            if !head_dim.is_multiple_of(2) {
                return Err(format!(
                    "head_dim ({}) must be even for 2D spinor rotations",
                    head_dim
                ));
            }
            let total_pairs = n_heads
                .checked_mul(head_dim / 2)
                .ok_or_else(|| "RoPE pair count overflow".to_string())?;
            if total_pairs == 0 {
                return Ok(());
            }
            let func = self.load_slang_kernel(SlangKernelId::Rope)?;
            let pc = RopePushConstants::new(pos, n_heads, head_dim, rope_theta, is_neox);
            self.launch_with(
                &func,
                CudaLaunchDims::linear(total_pairs, WORKGROUP_SIZE_1D),
                synchronize,
                |args| {
                    args.arg(&pc);
                    Self::push_smart_arg(args, q);
                },
            )
        }

        /// Zero-copy device dispatch for `pga_transform` on homogeneous `[N*4]` (`xyzw`) buffers.
        pub fn dispatch_pga_transform_device(
            &self,
            points_xyzw: &SmartCudaBuffer<f32>,
            out_xyzw: &mut SmartCudaBuffer<f32>,
            motor: &PgaMotor,
            num_points: u32,
            synchronize: bool,
        ) -> Result<(), String> {
            let need = (num_points as usize)
                .checked_mul(4)
                .ok_or_else(|| "PGA element count overflow".to_string())?;
            if points_xyzw.len() < need || out_xyzw.len() < need {
                return Err(format!(
                    "SmartCudaBuffer length smaller than required {} floats (in={}, out={})",
                    need,
                    points_xyzw.len(),
                    out_xyzw.len()
                ));
            }
            if num_points == 0 {
                return Ok(());
            }
            let unit_motor = motor.normalized();
            let func = self.load_slang_kernel(SlangKernelId::PgaTransform)?;
            let pc = PgaTransformPushConstants::new(num_points, &unit_motor);
            self.launch_with(
                &func,
                CudaLaunchDims::linear(num_points, WORKGROUP_SIZE_1D),
                synchronize,
                |args| {
                    args.arg(&pc);
                    Self::push_smart_ref(args, points_xyzw);
                    Self::push_smart_arg(args, out_xyzw);
                },
            )
        }

        /// Zero-copy device dispatch for `cga_transform` on homogeneous `[N*4]` (`xyzw`) buffers.
        pub fn dispatch_cga_transform_device(
            &self,
            points_xyzw: &SmartCudaBuffer<f32>,
            out_xyzw: &mut SmartCudaBuffer<f32>,
            pc: &CgaTransformPushConstants,
            num_points: u32,
            synchronize: bool,
        ) -> Result<(), String> {
            if pc.op_type > 2 {
                return Err(format!(
                    "Invalid CGA op_type {} (expected 0=inversion, 1=dilation, 2=translation)",
                    pc.op_type
                ));
            }
            let need = (num_points as usize)
                .checked_mul(4)
                .ok_or_else(|| "CGA element count overflow".to_string())?;
            if points_xyzw.len() < need || out_xyzw.len() < need {
                return Err(format!(
                    "SmartCudaBuffer length smaller than required {} floats (in={}, out={})",
                    need,
                    points_xyzw.len(),
                    out_xyzw.len()
                ));
            }
            if num_points == 0 {
                return Ok(());
            }
            let mut bound_pc = *pc;
            bound_pc.num_points = num_points;
            let func = self.load_slang_kernel(SlangKernelId::CgaTransform)?;
            self.launch_with(
                &func,
                CudaLaunchDims::linear(num_points, WORKGROUP_SIZE_1D),
                synchronize,
                |args| {
                    args.arg(&bound_pc);
                    Self::push_smart_ref(args, points_xyzw);
                    Self::push_smart_arg(args, out_xyzw);
                },
            )
        }

        /// Zero-copy device dispatch for `cl2_batch` (`op_code` `0..=4`) on flat `[N*4]` buffers.
        pub fn dispatch_cl2_batch_device(
            &self,
            a: &SmartCudaBuffer<f32>,
            b: &SmartCudaBuffer<f32>,
            op_code: u32,
            out: &mut SmartCudaBuffer<f32>,
            num_elements: u32,
            synchronize: bool,
        ) -> Result<(), String> {
            if op_code > 4 {
                return Err(format!(
                    "Invalid Cl(2, 0) batch op_code {} (expected 0..=4)",
                    op_code
                ));
            }
            let need = (num_elements as usize)
                .checked_mul(4)
                .ok_or_else(|| "Cl2 device buffer element count overflow".to_string())?;
            let is_binary = op_code == 0 || op_code == 1;
            if a.len() < need || out.len() < need || (is_binary && b.len() < need) {
                return Err(format!(
                    "SmartCudaBuffer length smaller than required {} floats (a={}, b={}, out={})",
                    need,
                    a.len(),
                    b.len(),
                    out.len()
                ));
            }
            if num_elements == 0 {
                return Ok(());
            }
            let func = self.load_slang_kernel(SlangKernelId::Cl2Batch)?;
            let pc = Cl2BatchPushConstants::new(num_elements, op_code);
            self.launch_with(
                &func,
                CudaLaunchDims::linear(num_elements, WORKGROUP_SIZE_1D),
                synchronize,
                |args| {
                    args.arg(&pc);
                    Self::push_smart_ref(args, a);
                    Self::push_smart_ref(args, b);
                    Self::push_smart_arg(args, out);
                },
            )
        }

        /// Zero-copy device dispatch for `quat_batch` (`0=rotate, 1=mul, 2=dual_quat`).
        pub fn dispatch_quat_batch_device(
            &self,
            a: &SmartCudaBuffer<f32>,
            b: &SmartCudaBuffer<f32>,
            op_code: u32,
            out: &mut SmartCudaBuffer<f32>,
            num_elements: u32,
            synchronize: bool,
        ) -> Result<(), String> {
            if op_code > 2 {
                return Err(format!(
                    "Invalid Quaternion batch op_code {} (expected 0..=2)",
                    op_code
                ));
            }
            let need_a = (num_elements as usize)
                .checked_mul(4)
                .ok_or_else(|| "Quaternion element count overflow".to_string())?;
            let need_b = (num_elements as usize)
                .checked_mul(if op_code == 2 { 8 } else { 4 })
                .ok_or_else(|| "Quaternion b element count overflow".to_string())?;
            if a.len() < need_a || out.len() < need_a || b.len() < need_b {
                return Err(format!(
                    "SmartCudaBuffer length too small (a={} need {}, b={} need {}, out={} need {})",
                    a.len(),
                    need_a,
                    b.len(),
                    need_b,
                    out.len(),
                    need_a
                ));
            }
            if num_elements == 0 {
                return Ok(());
            }
            let func = self.load_slang_kernel(SlangKernelId::QuatBatch)?;
            let pc = QuatBatchPushConstants::new(num_elements, op_code);
            self.launch_with(
                &func,
                CudaLaunchDims::linear(num_elements, WORKGROUP_SIZE_1D),
                synchronize,
                |args| {
                    args.arg(&pc);
                    Self::push_smart_ref(args, a);
                    Self::push_smart_ref(args, b);
                    Self::push_smart_arg(args, out);
                },
            )
        }

        /// Zero-copy device dispatch for `poincare_batch` (`0..=5`) on flat `[N*3]` buffers.
        #[allow(clippy::too_many_arguments)]
        pub fn dispatch_poincare_batch_device(
            &self,
            u: &SmartCudaBuffer<f32>,
            v: &SmartCudaBuffer<f32>,
            op_code: u32,
            sphere_center: [f32; 3],
            sphere_radius: f32,
            out: &mut SmartCudaBuffer<f32>,
            num_elements: u32,
            synchronize: bool,
        ) -> Result<(), String> {
            if op_code > 5 {
                return Err(format!(
                    "Invalid Poincare batch op_code {} (expected 0..=5)",
                    op_code
                ));
            }
            let need = (num_elements as usize)
                .checked_mul(3)
                .ok_or_else(|| "Poincare element count overflow".to_string())?;
            let is_binary = op_code == 0 || op_code == 1 || op_code == 5;
            if u.len() < need || out.len() < need || (is_binary && v.len() < need) {
                return Err(format!(
                    "SmartCudaBuffer length smaller than required {} floats (u={}, v={}, out={})",
                    need,
                    u.len(),
                    v.len(),
                    out.len()
                ));
            }
            if num_elements == 0 {
                return Ok(());
            }
            let func = self.load_slang_kernel(SlangKernelId::PoincareBatch)?;
            let pc = PoincareBatchPushConstants::new(
                num_elements,
                op_code,
                sphere_center,
                sphere_radius,
            );
            self.launch_with(
                &func,
                CudaLaunchDims::linear(num_elements, WORKGROUP_SIZE_1D),
                synchronize,
                |args| {
                    args.arg(&pc);
                    Self::push_smart_ref(args, u);
                    Self::push_smart_ref(args, v);
                    Self::push_smart_arg(args, out);
                },
            )
        }

        /// Zero-copy device dispatch for `sta_batch` (`0=interval_sq, 1=bilinear_covariants`) on flat `[N*8]` buffers.
        pub fn dispatch_sta_batch_device(
            &self,
            input: &SmartCudaBuffer<f32>,
            op_code: u32,
            out: &mut SmartCudaBuffer<f32>,
            num_elements: u32,
            synchronize: bool,
        ) -> Result<(), String> {
            if op_code > 1 {
                return Err(format!(
                    "Invalid STA batch op_code {} (expected 0..=1)",
                    op_code
                ));
            }
            let need = (num_elements as usize)
                .checked_mul(8)
                .ok_or_else(|| "STA device buffer element count overflow".to_string())?;
            if input.len() < need || out.len() < need {
                return Err(format!(
                    "SmartCudaBuffer length smaller than required {} floats (in={}, out={})",
                    need,
                    input.len(),
                    out.len()
                ));
            }
            if num_elements == 0 {
                return Ok(());
            }
            let func = self.load_slang_kernel(SlangKernelId::StaBatch)?;
            let pc = StaBatchPushConstants::new(num_elements, op_code);
            self.launch_with(
                &func,
                CudaLaunchDims::linear(num_elements, WORKGROUP_SIZE_1D),
                synchronize,
                |args| {
                    args.arg(&pc);
                    Self::push_smart_ref(args, input);
                    Self::push_smart_arg(args, out);
                },
            )
        }

        /// Zero-copy device dispatch for `quant_lattice_batch` (`0=E8, 1=D8, 2=FWHT8`) on flat `[N*8]` buffers.
        pub fn dispatch_quant_lattice_batch_device(
            &self,
            input: &SmartCudaBuffer<f32>,
            op_code: u32,
            out: &mut SmartCudaBuffer<f32>,
            num_elements: u32,
            synchronize: bool,
        ) -> Result<(), String> {
            if op_code > 2 {
                return Err(format!(
                    "Invalid quant/lattice batch op_code {} (expected 0..=2)",
                    op_code
                ));
            }
            let need = (num_elements as usize)
                .checked_mul(8)
                .ok_or_else(|| "Quant/lattice device buffer element count overflow".to_string())?;
            if input.len() < need || out.len() < need {
                return Err(format!(
                    "SmartCudaBuffer length smaller than required {} floats (in={}, out={})",
                    need,
                    input.len(),
                    out.len()
                ));
            }
            if num_elements == 0 {
                return Ok(());
            }
            let func = self.load_slang_kernel(SlangKernelId::QuantLatticeBatch)?;
            let pc = QuantLatticeBatchPushConstants::new(num_elements, op_code);
            self.launch_with(
                &func,
                CudaLaunchDims::linear(num_elements, WORKGROUP_SIZE_1D),
                synchronize,
                |args| {
                    args.arg(&pc);
                    Self::push_smart_ref(args, input);
                    Self::push_smart_arg(args, out);
                },
            )
        }

        /// Dispatches 3D PGA motor rigid transformations over homogeneous `[N, 4]` points into `out_xyzw`.
        pub fn dispatch_pga_transform_homogeneous_into(
            &self,
            points_xyzw: &[[f32; 4]],
            motor: &PgaMotor,
            out_xyzw: &mut [[f32; 4]],
        ) -> Result<(), String> {
            let n_u32 = validate_pga_lengths(points_xyzw.len(), out_xyzw.len())?;
            if n_u32 == 0 {
                return Ok(());
            }
            let unit_motor = motor.normalized();
            let pc = PgaTransformPushConstants::new(n_u32, &unit_motor);
            let func = self.load_slang_kernel(SlangKernelId::PgaTransform)?;
            let in_dev =
                self.clone_to_device(bytemuck::cast_slice::<[f32; 4], f32>(points_xyzw))?;
            let mut out_dev = self.alloc_device_zeros::<f32>(points_xyzw.len() * 4)?;
            self.launch_with(
                &func,
                CudaLaunchDims::linear(n_u32, WORKGROUP_SIZE_1D),
                false,
                |args| {
                    args.arg(&pc);
                    args.arg(&in_dev);
                    args.arg(&mut out_dev);
                },
            )?;
            self.copy_from_device(
                &out_dev,
                bytemuck::cast_slice_mut::<[f32; 4], f32>(out_xyzw),
            )
        }

        /// Dispatches 3D PGA motor rigid transformations over `[N, 3]` points on CUDA GPU.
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

        /// Dispatches dense residual vector addition (`out = a + b`) into `out` on CUDA GPU.
        pub fn dispatch_vec_add_into(
            &self,
            a: &[f32],
            b: &[f32],
            out: &mut [f32],
        ) -> Result<(), String> {
            let n_u32 = validate_vec_add(a, b, out)?;
            if n_u32 == 0 {
                return Ok(());
            }
            let func = self.load_slang_kernel(SlangKernelId::VecAdd)?;
            let pc = VecAddPushConstants::new(n_u32);
            let a_dev = self.clone_to_device(a)?;
            let mut y_dev = self.clone_to_device(b)?;
            self.launch_with(
                &func,
                CudaLaunchDims::linear(n_u32, WORKGROUP_SIZE_1D),
                false,
                |args| {
                    args.arg(&pc);
                    args.arg(&a_dev);
                    args.arg(&mut y_dev);
                },
            )?;
            self.copy_from_device(&y_dev, out)
        }

        /// Dispatches dense residual vector addition (`a + b`) on CUDA GPU.
        pub fn dispatch_vec_add(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>, String> {
            let mut out = vec![0.0f32; b.len()];
            self.dispatch_vec_add_into(a, b, &mut out)?;
            Ok(out)
        }

        /// Dispatches a batch `Cl(3, 0)` multivector operation (`op_code` `0..=12`) into `results` on CUDA GPU.
        pub fn dispatch_cl3_batch_into(
            &self,
            a: &[[f32; 8]],
            b: &[[f32; 8]],
            op_code: u32,
            results: &mut [[f32; 8]],
        ) -> Result<(), String> {
            let n_u32 = validate_cl3_batch(a, b, op_code, results)?;
            if n_u32 == 0 {
                return Ok(());
            }
            let func = self.load_slang_kernel(SlangKernelId::Cl3Batch)?;
            let pc = GaCl3BatchPushConstants::new(n_u32, op_code);
            let a_dev = self.clone_to_device(bytemuck::cast_slice::<[f32; 8], f32>(a))?;
            let b_dev = if b.is_empty() {
                self.alloc_device_zeros::<f32>(1)?
            } else {
                let take = b.len().min(a.len());
                self.clone_to_device(bytemuck::cast_slice::<[f32; 8], f32>(&b[..take]))?
            };
            let mut out_dev = self.alloc_device_zeros::<f32>(a.len() * 8)?;
            self.launch_with(
                &func,
                CudaLaunchDims::linear(n_u32, WORKGROUP_SIZE_1D),
                false,
                |args| {
                    args.arg(&pc);
                    args.arg(&a_dev);
                    args.arg(&b_dev);
                    args.arg(&mut out_dev);
                },
            )?;
            self.copy_from_device(&out_dev, bytemuck::cast_slice_mut::<[f32; 8], f32>(results))
        }

        /// Dispatches a batch `Cl(3, 0)` multivector operation (`op_code` `0..=12`) on CUDA GPU.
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

        /// Dispatches Poincare/Hyperbolic batch operations (`0..=5`) into `results` on CUDA GPU.
        pub fn dispatch_poincare_batch_into(
            &self,
            u: &[[f32; 3]],
            v: &[[f32; 3]],
            op_code: u32,
            sphere_center: [f32; 3],
            sphere_radius: f32,
            results: &mut [[f32; 3]],
        ) -> Result<(), String> {
            let n_u32 = validate_poincare_batch(u, v, op_code, results)?;
            if n_u32 == 0 {
                return Ok(());
            }
            let func = self.load_slang_kernel(SlangKernelId::PoincareBatch)?;
            let pc = PoincareBatchPushConstants::new(n_u32, op_code, sphere_center, sphere_radius);
            let u_dev = self.clone_to_device(bytemuck::cast_slice::<[f32; 3], f32>(u))?;
            let v_dev = if v.is_empty() {
                self.alloc_device_zeros::<f32>(1)?
            } else {
                let take = v.len().min(u.len());
                self.clone_to_device(bytemuck::cast_slice::<[f32; 3], f32>(&v[..take]))?
            };
            let mut out_dev = self.alloc_device_zeros::<f32>(u.len() * 3)?;
            self.launch_with(
                &func,
                CudaLaunchDims::linear(n_u32, WORKGROUP_SIZE_1D),
                false,
                |args| {
                    args.arg(&pc);
                    args.arg(&u_dev);
                    args.arg(&v_dev);
                    args.arg(&mut out_dev);
                },
            )?;
            self.copy_from_device(&out_dev, bytemuck::cast_slice_mut::<[f32; 3], f32>(results))
        }

        /// Dispatches Poincare/Hyperbolic batch operations (`0..=5`) on CUDA GPU.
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

        /// Dispatches Poincare geodesic distance batch on CUDA GPU.
        pub fn dispatch_poincare_distance(
            &self,
            u: &[[f32; 3]],
            v: &[[f32; 3]],
        ) -> Result<Vec<f32>, String> {
            let pts = self.dispatch_poincare_batch(u, v, 1, [0.0; 3], 1.0)?;
            Ok(pts.into_iter().map(|p| p[0]).collect())
        }

        /// Dispatches 3D Conformal Geometric Algebra (CGA) transforms over `[N, 4]` points on CUDA GPU.
        pub fn dispatch_cga_transform_homogeneous_into(
            &self,
            points_xyzw: &[[f32; 4]],
            pc: &CgaTransformPushConstants,
            out_xyzw: &mut [[f32; 4]],
        ) -> Result<(), String> {
            let n_u32 = validate_cga_transform(points_xyzw.len(), pc.op_type, out_xyzw.len())?;
            if n_u32 == 0 {
                return Ok(());
            }
            let mut bound_pc = *pc;
            bound_pc.num_points = n_u32;
            let func = self.load_slang_kernel(SlangKernelId::CgaTransform)?;
            let in_dev =
                self.clone_to_device(bytemuck::cast_slice::<[f32; 4], f32>(points_xyzw))?;
            let mut out_dev = self.alloc_device_zeros::<f32>(points_xyzw.len() * 4)?;
            self.launch_with(
                &func,
                CudaLaunchDims::linear(n_u32, WORKGROUP_SIZE_1D),
                false,
                |args| {
                    args.arg(&bound_pc);
                    args.arg(&in_dev);
                    args.arg(&mut out_dev);
                },
            )?;
            self.copy_from_device(
                &out_dev,
                bytemuck::cast_slice_mut::<[f32; 4], f32>(out_xyzw),
            )
        }

        /// Dispatches 3D Conformal Geometric Algebra (CGA) transforms on CUDA GPU.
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

        /// Dispatches Rotary Position Embedding (RoPE) in-place on CUDA GPU.
        pub fn dispatch_rope(
            &self,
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
            let func = self.load_slang_kernel(SlangKernelId::Rope)?;
            let pc = RopePushConstants::new(pos, n_heads, head_dim, rope_theta, is_neox);
            let mut v_dev = self.clone_to_device(v)?;
            self.launch_with(
                &func,
                CudaLaunchDims::linear(total_pairs, WORKGROUP_SIZE_1D),
                false,
                |args| {
                    args.arg(&pc);
                    args.arg(&mut v_dev);
                },
            )?;
            self.copy_from_device(&v_dev, v)
        }

        /// Dispatches Root Mean Square Normalization (RMSNorm) into `out` on CUDA GPU.
        pub fn dispatch_rmsnorm_into(
            &self,
            x: &[f32],
            gamma: &[f32],
            eps: f32,
            out: &mut [f32],
        ) -> Result<(), String> {
            let d_model = validate_rmsnorm(x, gamma, out)?;
            if d_model == 0 {
                return Ok(());
            }
            let func = self.load_slang_kernel(SlangKernelId::RmsNorm)?;
            let pc = RmsNormPushConstants::new(d_model, eps, 0);
            let x_dev = self.clone_to_device(x)?;
            let g_dev = self.clone_to_device(gamma)?;
            let mut out_dev = self.alloc_device_zeros::<f32>(x.len())?;
            let dims = CudaLaunchDims {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            self.launch_with(&func, dims, false, |args| {
                args.arg(&pc);
                args.arg(&x_dev);
                args.arg(&g_dev);
                args.arg(&mut out_dev);
            })?;
            self.copy_from_device(&out_dev, out)
        }

        /// Dispatches Root Mean Square Normalization (RMSNorm) on CUDA GPU.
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

        /// Dispatches SiLU-Mul / SwiGLU activation fusion (`out = silu(gate) * up`) into `out` on CUDA GPU.
        pub fn dispatch_silu_mul_into(
            &self,
            gate: &[f32],
            up: &[f32],
            out: &mut [f32],
        ) -> Result<(), String> {
            let n_u32 = validate_silu_mul(gate, up, out)?;
            if n_u32 == 0 {
                return Ok(());
            }
            let func = self.load_slang_kernel(SlangKernelId::SiluMul)?;
            let pc = SiluMulPushConstants::new(n_u32);
            let gate_dev = self.clone_to_device(gate)?;
            let up_dev = self.clone_to_device(up)?;
            let mut out_dev = self.alloc_device_zeros::<f32>(gate.len())?;
            self.launch_with(
                &func,
                CudaLaunchDims::linear(n_u32, WORKGROUP_SIZE_1D),
                false,
                |args| {
                    args.arg(&pc);
                    args.arg(&gate_dev);
                    args.arg(&up_dev);
                    args.arg(&mut out_dev);
                },
            )?;
            self.copy_from_device(&out_dev, out)
        }

        /// Dispatches SiLU-Mul / SwiGLU activation fusion on CUDA GPU.
        pub fn dispatch_silu_mul(&self, gate: &[f32], up: &[f32]) -> Result<Vec<f32>, String> {
            let mut out = vec![0.0f32; gate.len()];
            self.dispatch_silu_mul_into(gate, up, &mut out)?;
            Ok(out)
        }

        /// Dispatches batch `Cl(2, 0)` planar multivector operators (`0..=4`) on CUDA GPU.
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
            let func = self.load_slang_kernel(SlangKernelId::Cl2Batch)?;
            let pc = Cl2BatchPushConstants::new(n_u32, op_code);
            let a_flat: &[f32] = bytemuck::cast_slice(a);
            let b_flat: Vec<f32> = if b.is_empty() {
                vec![0.0f32; a_flat.len()]
            } else {
                bytemuck::cast_slice::<[f32; 4], f32>(b).to_vec()
            };
            let a_dev = self.clone_to_device(a_flat)?;
            let b_dev = self.clone_to_device(&b_flat)?;
            let mut out_dev = self.alloc_device_zeros::<f32>(a_flat.len())?;
            self.launch_with(
                &func,
                CudaLaunchDims::linear(n_u32, WORKGROUP_SIZE_1D),
                false,
                |args| {
                    args.arg(&pc);
                    args.arg(&a_dev);
                    args.arg(&b_dev);
                    args.arg(&mut out_dev);
                },
            )?;
            self.copy_from_device(&out_dev, bytemuck::cast_slice_mut(out))
        }

        /// Dispatches batch Quaternion / DualQuaternion ops (`0=rotate, 1=mul, 2=dual_quat`) on CUDA GPU.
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
            let func = self.load_slang_kernel(SlangKernelId::QuatBatch)?;
            let pc = QuatBatchPushConstants::new(n_u32, op_code);
            let a_flat: &[f32] = bytemuck::cast_slice(a);
            let a_dev = self.clone_to_device(a_flat)?;
            let b_dev = self.clone_to_device(b_flat)?;
            let mut out_dev = self.alloc_device_zeros::<f32>(a_flat.len())?;
            self.launch_with(
                &func,
                CudaLaunchDims::linear(n_u32, WORKGROUP_SIZE_1D),
                false,
                |args| {
                    args.arg(&pc);
                    args.arg(&a_dev);
                    args.arg(&b_dev);
                    args.arg(&mut out_dev);
                },
            )?;
            self.copy_from_device(&out_dev, bytemuck::cast_slice_mut(out))
        }

        /// Dispatches batch Spacetime Algebra `Cl(1, 3)` ops (`0=interval_sq, 1=bilinear_covariants`) on CUDA GPU.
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
            let func = self.load_slang_kernel(SlangKernelId::StaBatch)?;
            let pc = StaBatchPushConstants::new(n_u32, op_code);
            let in_flat: &[f32] = bytemuck::cast_slice(input);
            let in_dev = self.clone_to_device(in_flat)?;
            let mut out_dev = self.alloc_device_zeros::<f32>(in_flat.len())?;
            self.launch_with(
                &func,
                CudaLaunchDims::linear(n_u32, WORKGROUP_SIZE_1D),
                false,
                |args| {
                    args.arg(&pc);
                    args.arg(&in_dev);
                    args.arg(&mut out_dev);
                },
            )?;
            self.copy_from_device(&out_dev, bytemuck::cast_slice_mut(out))
        }

        /// Dispatches batch E8/D8 lattice projection and 8-pt FWHT (`0=E8, 1=D8, 2=FWHT8`) on CUDA GPU.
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
            let func = self.load_slang_kernel(SlangKernelId::QuantLatticeBatch)?;
            let pc = QuantLatticeBatchPushConstants::new(n_u32, op_code);
            let in_flat: &[f32] = bytemuck::cast_slice(input);
            let in_dev = self.clone_to_device(in_flat)?;
            let mut out_dev = self.alloc_device_zeros::<f32>(in_flat.len())?;
            self.launch_with(
                &func,
                CudaLaunchDims::linear(n_u32, WORKGROUP_SIZE_1D),
                false,
                |args| {
                    args.arg(&pc);
                    args.arg(&in_dev);
                    args.arg(&mut out_dev);
                },
            )?;
            self.copy_from_device(&out_dev, bytemuck::cast_slice_mut(out))
        }

        /// Zero-copy device dispatch for `manifold_grid_batch` (`0=K/H, 1=pullback, 2=spectral`).
        #[allow(clippy::too_many_arguments)]
        pub fn dispatch_manifold_grid_batch_device(
            &self,
            input: &SmartCudaBuffer<f32>,
            rows: u32,
            cols: u32,
            dim: u32,
            op_code: u32,
            dr: f32,
            dc: f32,
            out: &mut SmartCudaBuffer<f32>,
            synchronize: bool,
        ) -> Result<(), String> {
            if op_code > 2 {
                return Err(format!(
                    "Invalid manifold_grid_batch op_code {} (expected 0..=2)",
                    op_code
                ));
            }
            if !dr.is_finite() || !dc.is_finite() || dr <= 0.0 || dc <= 0.0 {
                return Err("Grid spacing dr and dc must be finite and > 0".to_string());
            }
            let eff_dim = if op_code == 0 { 1usize } else { dim as usize };
            if eff_dim == 0 {
                return Err("Descriptor dim must be > 0".to_string());
            }
            let total = (rows as usize)
                .checked_mul(cols as usize)
                .ok_or_else(|| "Grid cell count overflow".to_string())?;
            let in_need = total
                .checked_mul(eff_dim)
                .ok_or_else(|| "Grid input count overflow".to_string())?;
            let out_need = total
                .checked_mul(4)
                .ok_or_else(|| "Grid output count overflow".to_string())?;
            if input.len() < in_need || out.len() < out_need {
                return Err(format!(
                    "SmartCudaBuffer too small (in={} < {}, out={} < {})",
                    input.len(),
                    in_need,
                    out.len(),
                    out_need
                ));
            }
            if total == 0 {
                return Ok(());
            }
            let n_u32 = u32::try_from(total).map_err(|_| "Grid cells exceed u32".to_string())?;
            let func = self.load_slang_kernel(SlangKernelId::ManifoldGridBatch)?;
            let pc =
                ManifoldGridBatchPushConstants::new(rows, cols, eff_dim as u32, op_code, dr, dc);
            self.launch_with(
                &func,
                CudaLaunchDims::linear(n_u32, WORKGROUP_SIZE_1D),
                synchronize,
                |args| {
                    args.arg(&pc);
                    Self::push_smart_ref(args, input);
                    Self::push_smart_arg(args, out);
                },
            )
        }

        /// Zero-copy device dispatch for `stat_latent_batch` (`0=gauss FR, 1=cauchy FR, 2=pairwise L2`).
        #[allow(clippy::too_many_arguments)]
        pub fn dispatch_stat_latent_batch_device(
            &self,
            a: &SmartCudaBuffer<f32>,
            b: &SmartCudaBuffer<f32>,
            n_a: u32,
            n_b: u32,
            dim: u32,
            op_code: u32,
            out: &mut SmartCudaBuffer<f32>,
            synchronize: bool,
        ) -> Result<(), String> {
            if op_code > 2 {
                return Err(format!(
                    "Invalid stat_latent_batch op_code {} (expected 0..=2)",
                    op_code
                ));
            }
            let (in_a_need, in_b_need, out_need, eff_dim) = if op_code == 2 {
                if dim == 0 {
                    return Err("dim must be > 0 for pairwise Euclidean distance".to_string());
                }
                let na = (n_a as usize)
                    .checked_mul(dim as usize)
                    .ok_or_else(|| "a size overflow".to_string())?;
                let nb = (n_b as usize)
                    .checked_mul(dim as usize)
                    .ok_or_else(|| "b size overflow".to_string())?;
                let no = (n_a as usize)
                    .checked_mul(n_b as usize)
                    .ok_or_else(|| "output size overflow".to_string())?;
                (na, nb, no, dim)
            } else {
                let na = (n_a as usize)
                    .checked_mul(2)
                    .ok_or_else(|| "pair input overflow".to_string())?;
                (na, na, n_a as usize, 2)
            };
            if a.len() < in_a_need || b.len() < in_b_need || out.len() < out_need {
                return Err(format!(
                    "SmartCudaBuffer too small (a={} < {}, b={} < {}, out={} < {})",
                    a.len(),
                    in_a_need,
                    b.len(),
                    in_b_need,
                    out.len(),
                    out_need
                ));
            }
            if out_need == 0 {
                return Ok(());
            }
            let n_out_u32 =
                u32::try_from(out_need).map_err(|_| "Output elements exceed u32".to_string())?;
            let func = self.load_slang_kernel(SlangKernelId::StatLatentBatch)?;
            let pc = StatLatentBatchPushConstants::new(n_a, n_b, eff_dim, op_code);
            self.launch_with(
                &func,
                CudaLaunchDims::linear(n_out_u32, WORKGROUP_SIZE_1D),
                synchronize,
                |args| {
                    args.arg(&pc);
                    Self::push_smart_ref(args, a);
                    Self::push_smart_ref(args, b);
                    Self::push_smart_arg(args, out);
                },
            )
        }

        /// Dispatches NaN-masked 2D curvature / pullback / spectral conditioning on CUDA GPU.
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
            let func = self.load_slang_kernel(SlangKernelId::ManifoldGridBatch)?;
            let pc = ManifoldGridBatchPushConstants::new(r_u32, c_u32, d_u32, op_code, dr, dc);
            let in_dev = self.clone_to_device(input)?;
            let mut out_dev = self.alloc_device_zeros::<f32>(out.len() * 4)?;
            self.launch_with(
                &func,
                CudaLaunchDims::linear(n_u32, WORKGROUP_SIZE_1D),
                false,
                |args| {
                    args.arg(&pc);
                    args.arg(&in_dev);
                    args.arg(&mut out_dev);
                },
            )?;
            self.copy_from_device(&out_dev, bytemuck::cast_slice_mut(out))
        }

        /// Dispatches Fisher-Rao Gaussian/Cauchy pairs or pairwise Euclidean distances on CUDA GPU.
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
            let func = self.load_slang_kernel(SlangKernelId::StatLatentBatch)?;
            let pc = StatLatentBatchPushConstants::new(na_u32, nb_u32, d_u32, op_code);
            let a_dev = self.clone_to_device(a)?;
            let b_dev = self.clone_to_device(b)?;
            let mut out_dev = self.alloc_device_zeros::<f32>(out.len())?;
            self.launch_with(
                &func,
                CudaLaunchDims::linear(n_out_u32, WORKGROUP_SIZE_1D),
                false,
                |args| {
                    args.arg(&pc);
                    args.arg(&a_dev);
                    args.arg(&b_dev);
                    args.arg(&mut out_dev);
                },
            )?;
            self.copy_from_device(&out_dev, out)
        }

        /// Zero-copy device dispatch for `spectral_align_batch` (`0..=3`).
        #[allow(clippy::too_many_arguments)]
        pub fn dispatch_spectral_align_batch_device(
            &self,
            a: &SmartCudaBuffer<f32>,
            b: &SmartCudaBuffer<f32>,
            n_a: u32,
            n_b: u32,
            param0: u32,
            param1: u32,
            alpha: f32,
            op_code: u32,
            interp_mode: u32,
            flags: u32,
            out: &mut SmartCudaBuffer<f32>,
            synchronize: bool,
        ) -> Result<(), String> {
            let work_items = match op_code {
                0 => {
                    if interp_mode > 1 || !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
                        return Err("Invalid walsh_deploy alpha or interp_mode".to_string());
                    }
                    let (rows, dim, k, blk) =
                        (n_a as usize, n_b as usize, param0 as usize, param1 as usize);
                    if blk < 2
                        || !blk.is_power_of_two()
                        || !dim.is_multiple_of(blk)
                        || k == 0
                        || k > dim
                    {
                        return Err("Invalid walsh_deploy block_size or top_k".to_string());
                    }
                    let rk = rows.checked_mul(k).ok_or("size overflow")?;
                    let need_a = k.checked_add(rk).ok_or("size overflow")?;
                    let need_b = rk
                        .checked_add(if (flags & 1) != 0 { dim } else { 0 })
                        .ok_or("size overflow")?;
                    let out_n = rows.checked_mul(dim).ok_or("size overflow")?;
                    if a.len() < need_a || b.len() < need_b || out.len() < out_n {
                        return Err("SmartCudaBuffer too small for walsh_deploy".to_string());
                    }
                    out_n
                }
                1 => {
                    if interp_mode > 1 || !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
                        return Err("Invalid dct2_deploy alpha or interp_mode".to_string());
                    }
                    let (rows, cols, mr, mc) =
                        (n_a as usize, n_b as usize, param0 as usize, param1 as usize);
                    if rows < 2 || cols < 2 || mr == 0 || mc == 0 || mr > rows || mc > cols {
                        return Err("Invalid dct2_deploy dimensions".to_string());
                    }
                    let modes = mr.checked_mul(mc).ok_or("size overflow")?;
                    let out_n = rows.checked_mul(cols).ok_or("size overflow")?;
                    if a.len() < modes || b.len() < modes || out.len() < out_n {
                        return Err("SmartCudaBuffer too small for dct2_deploy".to_string());
                    }
                    out_n
                }
                2 => {
                    let (ns, da, db) = (n_a as usize, n_b as usize, param0 as usize);
                    let na = ns.checked_mul(da).ok_or("size overflow")?;
                    let nb = da.checked_mul(db).ok_or("size overflow")?;
                    let out_n = ns.checked_mul(db).ok_or("size overflow")?;
                    if da == 0 || db == 0 || a.len() < na || b.len() < nb || out.len() < out_n {
                        return Err("SmartCudaBuffer too small for procrustes_apply".to_string());
                    }
                    out_n
                }
                3 => {
                    let len = n_a as usize;
                    let ng = len.div_ceil(64);
                    if a.len() < len || b.len() < len || out.len() < ng * 2 {
                        return Err("SmartCudaBuffer too small for isometry_partials".to_string());
                    }
                    len
                }
                _ => {
                    return Err(format!(
                        "Invalid spectral_align_batch op_code {} (expected 0..=3)",
                        op_code
                    ))
                }
            };
            if work_items == 0 {
                return Ok(());
            }
            let wi_u32 =
                u32::try_from(work_items).map_err(|_| "work_items exceed u32".to_string())?;
            let func = self.load_slang_kernel(SlangKernelId::SpectralAlignBatch)?;
            let pc = SpectralAlignBatchPushConstants::new(
                n_a,
                n_b,
                param0,
                param1,
                alpha,
                op_code,
                interp_mode,
                flags,
            );
            self.launch_with(
                &func,
                CudaLaunchDims::linear(wi_u32, WORKGROUP_SIZE_1D),
                synchronize,
                |args| {
                    args.arg(&pc);
                    Self::push_smart_ref(args, a);
                    Self::push_smart_ref(args, b);
                    Self::push_smart_arg(args, out);
                },
            )
        }

        /// Dispatches deployable spectral fields, Procrustes apply, or isometry partials on CUDA GPU.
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
            let func = self.load_slang_kernel(SlangKernelId::SpectralAlignBatch)?;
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
            let a_dev = self.clone_to_device(a)?;
            let b_dev = self.clone_to_device(b)?;
            let mut out_dev = self.alloc_device_zeros::<f32>(out.len())?;
            self.launch_with(
                &func,
                CudaLaunchDims::linear(work_items, WORKGROUP_SIZE_1D),
                false,
                |args| {
                    args.arg(&pc);
                    args.arg(&a_dev);
                    args.arg(&b_dev);
                    args.arg(&mut out_dev);
                },
            )?;
            self.copy_from_device(&out_dev, out)
        }
    }

    // (re-exports consolidated at top of cuda module)
}

/// Unified compute context abstracting CUDA, Vulkan, and safe CPU SIMD fallback.
pub enum UniversalComputeContext {
    #[cfg(feature = "cuda")]
    Cuda(cuda::CudaComputeRuntime),
    #[cfg(feature = "vulkan")]
    Vulkan(
        Box<crate::gpu::vulkan::GpuComputeContext>,
        ComputeDeviceCapabilities,
    ),
    CpuFallback(ComputeDeviceCapabilities),
}

impl UniversalComputeContext {
    /// Initialize best available GPU backend (CUDA first for headless servers, then Vulkan),
    /// gracefully returning `CpuFallback` when no GPU runtime is usable.
    pub fn init_auto() -> Self {
        #[cfg(feature = "cuda")]
        if let Ok(rt) = cuda::CudaComputeRuntime::init(0) {
            return Self::Cuda(rt);
        }

        #[cfg(feature = "vulkan")]
        if let Ok(ctx) = Self::init_vulkan() {
            return ctx;
        }

        Self::CpuFallback(ComputeDeviceCapabilities::host_cpu())
    }

    /// Initialize preferring Vulkan (integrated/discrete GPUs and MoltenVK) before CUDA fallback.
    pub fn init_prefer_vulkan() -> Self {
        #[cfg(feature = "vulkan")]
        if let Ok(ctx) = Self::init_vulkan() {
            return ctx;
        }

        #[cfg(feature = "cuda")]
        if let Ok(rt) = cuda::CudaComputeRuntime::init(0) {
            return Self::Cuda(rt);
        }

        Self::CpuFallback(ComputeDeviceCapabilities::host_cpu())
    }

    #[cfg(feature = "cuda")]
    pub fn init_cuda(ordinal: usize) -> Result<Self, String> {
        Ok(Self::Cuda(cuda::CudaComputeRuntime::init(ordinal)?))
    }

    #[cfg(feature = "vulkan")]
    pub fn init_vulkan() -> Result<Self, String> {
        let vk_ctx = crate::gpu::vulkan::GpuComputeContext::init_compute()?;
        let caps =
            vulkan_introspect::inspect_physical_device(&vk_ctx.instance, vk_ctx.physical_device, 0);
        Ok(Self::Vulkan(Box::new(vk_ctx), caps))
    }

    /// Explicitly select the deterministic host CPU SIMD fallback backend.
    pub fn init_cpu() -> Self {
        Self::CpuFallback(ComputeDeviceCapabilities::host_cpu())
    }

    pub fn backend(&self) -> ComputeBackendKind {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => ComputeBackendKind::Cuda,
            #[cfg(feature = "vulkan")]
            Self::Vulkan(_, _) => ComputeBackendKind::Vulkan,
            Self::CpuFallback(_) => ComputeBackendKind::CpuFallback,
        }
    }

    pub fn capabilities(&self) -> &ComputeDeviceCapabilities {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(rt) => &rt.capabilities,
            #[cfg(feature = "vulkan")]
            Self::Vulkan(_, caps) => caps,
            Self::CpuFallback(caps) => caps,
        }
    }

    pub fn is_gpu_active(&self) -> bool {
        !matches!(self, Self::CpuFallback(_))
    }

    /// Dispatches 3D PGA motor rigid transformations over homogeneous `[N, 4]` points.
    pub fn dispatch_pga_transform_homogeneous_into(
        &self,
        points_xyzw: &[[f32; 4]],
        motor: &crate::pga::PgaMotor,
        out_xyzw: &mut [[f32; 4]],
    ) -> Result<(), String> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(rt) => {
                rt.dispatch_pga_transform_homogeneous_into(points_xyzw, motor, out_xyzw)
            }
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk, _) => {
                vk.dispatch_pga_transform_homogeneous_into(points_xyzw, motor, out_xyzw)
            }
            Self::CpuFallback(_) => {
                crate::gpu::common::cpu_pga_transform_homogeneous_into(points_xyzw, motor, out_xyzw)
            }
        }
    }

    /// Dispatches 3D PGA motor rigid transformations over `[N, 3]` points across active backend.
    pub fn dispatch_pga_transform(
        &self,
        points: &[[f32; 3]],
        motor: &crate::pga::PgaMotor,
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

    /// Dispatches dense residual vector addition (`out = a + b`) across active backend.
    pub fn dispatch_vec_add_into(
        &self,
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(rt) => rt.dispatch_vec_add_into(a, b, out),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk, _) => vk.dispatch_vec_add_into(a, b, out),
            Self::CpuFallback(_) => crate::gpu::common::cpu_vec_add_into(a, b, out),
        }
    }

    /// Dispatches dense residual vector addition (`a + b`) across active backend.
    pub fn dispatch_vec_add(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; b.len()];
        self.dispatch_vec_add_into(a, b, &mut out)?;
        Ok(out)
    }

    /// Dispatches a batch `Cl(3, 0)` multivector operation (`0..=12`) into `results`.
    pub fn dispatch_cl3_batch_into(
        &self,
        a: &[[f32; 8]],
        b: &[[f32; 8]],
        op_code: u32,
        results: &mut [[f32; 8]],
    ) -> Result<(), String> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(rt) => rt.dispatch_cl3_batch_into(a, b, op_code, results),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk, _) => vk.dispatch_cl3_batch_into(a, b, op_code, results),
            Self::CpuFallback(_) => crate::gpu::common::cpu_cl3_batch_into(a, b, op_code, results),
        }
    }

    /// Dispatches a batch `Cl(3, 0)` multivector operation (`0..=12`) across active backend.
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

    /// Dispatches Poincare/Hyperbolic batch operations (`0..=5`) into `results`.
    pub fn dispatch_poincare_batch_into(
        &self,
        u: &[[f32; 3]],
        v: &[[f32; 3]],
        op_code: u32,
        sphere_center: [f32; 3],
        sphere_radius: f32,
        results: &mut [[f32; 3]],
    ) -> Result<(), String> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(rt) => rt.dispatch_poincare_batch_into(
                u,
                v,
                op_code,
                sphere_center,
                sphere_radius,
                results,
            ),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk, _) => vk.dispatch_poincare_batch_into(
                u,
                v,
                op_code,
                sphere_center,
                sphere_radius,
                results,
            ),
            Self::CpuFallback(_) => crate::gpu::common::cpu_poincare_batch_into(
                u,
                v,
                op_code,
                sphere_center,
                sphere_radius,
                results,
            ),
        }
    }

    /// Dispatches Poincare/Hyperbolic batch operations (`0..=5`) across active backend.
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

    /// Dispatches Poincare geodesic distance batch across active backend.
    pub fn dispatch_poincare_distance(
        &self,
        u: &[[f32; 3]],
        v: &[[f32; 3]],
    ) -> Result<Vec<f32>, String> {
        let pts = self.dispatch_poincare_batch(u, v, 1, [0.0; 3], 1.0)?;
        Ok(pts.into_iter().map(|p| p[0]).collect())
    }

    /// Dispatches 3D Conformal Geometric Algebra (CGA) transformations into `out_xyzw`.
    pub fn dispatch_cga_transform_homogeneous_into(
        &self,
        points_xyzw: &[[f32; 4]],
        pc: &crate::gpu::shaders::CgaTransformPushConstants,
        out_xyzw: &mut [[f32; 4]],
    ) -> Result<(), String> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(rt) => rt.dispatch_cga_transform_homogeneous_into(points_xyzw, pc, out_xyzw),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk, _) => {
                vk.dispatch_cga_transform_homogeneous_into(points_xyzw, pc, out_xyzw)
            }
            Self::CpuFallback(_) => {
                crate::gpu::common::cpu_cga_transform_homogeneous_into(points_xyzw, pc, out_xyzw)
            }
        }
    }

    /// Dispatches 3D Conformal Geometric Algebra (CGA) transformations across active backend.
    pub fn dispatch_cga_transform(
        &self,
        points: &[[f32; 3]],
        pc: &crate::gpu::shaders::CgaTransformPushConstants,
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

    /// Dispatches Rotary Position Embedding (RoPE) in-place across active backend.
    pub fn dispatch_rope(
        &self,
        v: &mut [f32],
        pos: u32,
        n_heads: u32,
        head_dim: u32,
        rope_theta: f32,
        is_neox: bool,
    ) -> Result<(), String> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(rt) => rt.dispatch_rope(v, pos, n_heads, head_dim, rope_theta, is_neox),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk, _) => vk.dispatch_rope(v, pos, n_heads, head_dim, rope_theta, is_neox),
            Self::CpuFallback(_) => {
                crate::gpu::common::cpu_rope(v, pos, n_heads, head_dim, rope_theta, is_neox)
            }
        }
    }

    /// Dispatches Root Mean Square Normalization (RMSNorm) into `out` across active backend.
    pub fn dispatch_rmsnorm_into(
        &self,
        x: &[f32],
        gamma: &[f32],
        eps: f32,
        out: &mut [f32],
    ) -> Result<(), String> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(rt) => rt.dispatch_rmsnorm_into(x, gamma, eps, out),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk, _) => vk.dispatch_rmsnorm_into(x, gamma, eps, out),
            Self::CpuFallback(_) => crate::gpu::common::cpu_rmsnorm_into(x, gamma, eps, out),
        }
    }

    /// Dispatches Root Mean Square Normalization (RMSNorm) across active backend.
    pub fn dispatch_rmsnorm(&self, x: &[f32], gamma: &[f32], eps: f32) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; x.len()];
        self.dispatch_rmsnorm_into(x, gamma, eps, &mut out)?;
        Ok(out)
    }

    /// Dispatches SiLU-Mul / SwiGLU activation fusion into `out` across active backend.
    pub fn dispatch_silu_mul_into(
        &self,
        gate: &[f32],
        up: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(rt) => rt.dispatch_silu_mul_into(gate, up, out),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk, _) => vk.dispatch_silu_mul_into(gate, up, out),
            Self::CpuFallback(_) => crate::gpu::common::cpu_silu_mul_into(gate, up, out),
        }
    }

    /// Dispatches SiLU-Mul / SwiGLU activation fusion across active backend.
    pub fn dispatch_silu_mul(&self, gate: &[f32], up: &[f32]) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; gate.len()];
        self.dispatch_silu_mul_into(gate, up, &mut out)?;
        Ok(out)
    }

    /// Dispatches batch `Cl(2, 0)` planar multivector operators (`0..=4`) across active backend.
    pub fn dispatch_cl2_batch_into(
        &self,
        a: &[[f32; 4]],
        b: &[[f32; 4]],
        op_code: u32,
        out: &mut [[f32; 4]],
    ) -> Result<(), String> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(rt) => rt.dispatch_cl2_batch_into(a, b, op_code, out),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk, _) => vk.dispatch_cl2_batch_into(a, b, op_code, out),
            Self::CpuFallback(_) => crate::gpu::common::cpu_cl2_batch_into(a, b, op_code, out),
        }
    }

    pub fn dispatch_cl2_batch(
        &self,
        a: &[[f32; 4]],
        b: &[[f32; 4]],
        op_code: u32,
    ) -> Result<Vec<[f32; 4]>, String> {
        let mut out = vec![[0.0f32; 4]; a.len()];
        self.dispatch_cl2_batch_into(a, b, op_code, &mut out)?;
        Ok(out)
    }

    /// Dispatches batch Quaternion / DualQuaternion ops (`0=rotate, 1=mul, 2=dual_quat`) across active backend.
    pub fn dispatch_quat_batch_into(
        &self,
        a: &[[f32; 4]],
        b_flat: &[f32],
        op_code: u32,
        out: &mut [[f32; 4]],
    ) -> Result<(), String> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(rt) => rt.dispatch_quat_batch_into(a, b_flat, op_code, out),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk, _) => vk.dispatch_quat_batch_into(a, b_flat, op_code, out),
            Self::CpuFallback(_) => {
                crate::gpu::common::cpu_quat_batch_into(a, b_flat, op_code, out)
            }
        }
    }

    pub fn dispatch_quat_batch(
        &self,
        a: &[[f32; 4]],
        b_flat: &[f32],
        op_code: u32,
    ) -> Result<Vec<[f32; 4]>, String> {
        let mut out = vec![[0.0f32; 4]; a.len()];
        self.dispatch_quat_batch_into(a, b_flat, op_code, &mut out)?;
        Ok(out)
    }

    /// Dispatches batch Spacetime Algebra `Cl(1, 3)` ops (`0=interval_sq, 1=bilinear_covariants`) across active backend.
    pub fn dispatch_sta_batch_into(
        &self,
        input: &[[f32; 8]],
        op_code: u32,
        out: &mut [[f32; 8]],
    ) -> Result<(), String> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(rt) => rt.dispatch_sta_batch_into(input, op_code, out),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk, _) => vk.dispatch_sta_batch_into(input, op_code, out),
            Self::CpuFallback(_) => crate::gpu::common::cpu_sta_batch_into(input, op_code, out),
        }
    }

    pub fn dispatch_sta_batch(
        &self,
        input: &[[f32; 8]],
        op_code: u32,
    ) -> Result<Vec<[f32; 8]>, String> {
        let mut out = vec![[0.0f32; 8]; input.len()];
        self.dispatch_sta_batch_into(input, op_code, &mut out)?;
        Ok(out)
    }

    /// Dispatches batch E8/D8 lattice projection and 8-pt FWHT (`0=E8, 1=D8, 2=FWHT8`) across active backend.
    pub fn dispatch_quant_lattice_batch_into(
        &self,
        input: &[[f32; 8]],
        op_code: u32,
        out: &mut [[f32; 8]],
    ) -> Result<(), String> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(rt) => rt.dispatch_quant_lattice_batch_into(input, op_code, out),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk, _) => vk.dispatch_quant_lattice_batch_into(input, op_code, out),
            Self::CpuFallback(_) => {
                crate::gpu::common::cpu_quant_lattice_batch_into(input, op_code, out)
            }
        }
    }

    pub fn dispatch_quant_lattice_batch(
        &self,
        input: &[[f32; 8]],
        op_code: u32,
    ) -> Result<Vec<[f32; 8]>, String> {
        let mut out = vec![[0.0f32; 8]; input.len()];
        self.dispatch_quant_lattice_batch_into(input, op_code, &mut out)?;
        Ok(out)
    }

    /// Dispatches NaN-masked 2D curvature (`0`), pullback metric (`1`), or spectral conditioning (`2`).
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
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(rt) => {
                rt.dispatch_manifold_grid_batch_into(input, rows, cols, dim, op_code, dr, dc, out)
            }
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk, _) => {
                vk.dispatch_manifold_grid_batch_into(input, rows, cols, dim, op_code, dr, dc, out)
            }
            Self::CpuFallback(_) => crate::gpu::common::cpu_manifold_grid_batch_into(
                input, rows, cols, dim, op_code, dr, dc, out,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_manifold_grid_batch(
        &self,
        input: &[f32],
        rows: usize,
        cols: usize,
        dim: usize,
        op_code: u32,
        dr: f32,
        dc: f32,
    ) -> Result<Vec<[f32; 4]>, String> {
        let n = rows
            .checked_mul(cols)
            .ok_or_else(|| "Grid cell count overflow".to_string())?;
        let mut out = vec![[0.0f32; 4]; n];
        self.dispatch_manifold_grid_batch_into(input, rows, cols, dim, op_code, dr, dc, &mut out)?;
        Ok(out)
    }

    /// Dispatches Fisher-Rao Gaussian (`0`), Fisher-Rao Cauchy (`1`), or pairwise Euclidean L2 (`2`).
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
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(rt) => rt.dispatch_stat_latent_batch_into(a, b, n_a, n_b, dim, op_code, out),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk, _) => {
                vk.dispatch_stat_latent_batch_into(a, b, n_a, n_b, dim, op_code, out)
            }
            Self::CpuFallback(_) => {
                crate::gpu::common::cpu_stat_latent_batch_into(a, b, n_a, n_b, dim, op_code, out)
            }
        }
    }

    pub fn dispatch_stat_latent_batch(
        &self,
        a: &[f32],
        b: &[f32],
        n_a: usize,
        n_b: usize,
        dim: usize,
        op_code: u32,
    ) -> Result<Vec<f32>, String> {
        let n_out = if op_code == 2 {
            n_a.checked_mul(n_b)
                .ok_or_else(|| "Pairwise output size overflow".to_string())?
        } else {
            n_a
        };
        let mut out = vec![0.0f32; n_out];
        self.dispatch_stat_latent_batch_into(a, b, n_a, n_b, dim, op_code, &mut out)?;
        Ok(out)
    }

    /// Dispatches deployable spectral fields (`0=walsh_deploy`, `1=dct2_deploy`),
    /// Procrustes apply (`2`), or per-workgroup isometry error partials (`3`).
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
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(rt) => rt.dispatch_spectral_align_batch_into(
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
            ),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk, _) => vk.dispatch_spectral_align_batch_into(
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
            ),
            Self::CpuFallback(_) => crate::gpu::common::cpu_spectral_align_batch_into(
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
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_spectral_align_batch(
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
    ) -> Result<Vec<f32>, String> {
        let n_out = match op_code {
            0 => n_a.checked_mul(n_b).ok_or("walsh_deploy size overflow")?,
            1 => n_a.checked_mul(n_b).ok_or("dct2_deploy size overflow")?,
            2 => n_a
                .checked_mul(param0)
                .ok_or("procrustes_apply size overflow")?,
            3 => n_a
                .div_ceil(64)
                .checked_mul(2)
                .ok_or("isometry_partials size overflow")?,
            _ => {
                return Err(format!(
                    "Invalid spectral_align_batch op_code {} (expected 0..=3)",
                    op_code
                ))
            }
        };
        let mut out = vec![0.0f32; n_out];
        self.dispatch_spectral_align_batch_into(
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
            &mut out,
        )?;
        Ok(out)
    }
}
