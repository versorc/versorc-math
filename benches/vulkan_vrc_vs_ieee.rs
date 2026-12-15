// ============================================================================
// VERSORC-MATH: VULKAN GPU BENCHMARK — VrcLine64 (Q2.30 INT32) vs FP32 vs FP64
// License: Apache-2.0
//
// Zero-PCIe-bias GPU compute benchmark using raw `ash` + `VK_QUERY_TYPE_TIMESTAMP`:
//   - Allocates DEVICE_LOCAL VRAM buffers (16M elements = 128-192 MB per buffer)
//   - Measures pure GPU execution time in nanoseconds via hardware timestamps
//   - Mode A (iters=1)   : VRAM memory-bandwidth bound (GB/s & ms)
//   - Mode B (iters=128) : ALU compute bound (exposes FP64 1:64 vs INT32 umulExtended vs FP32)
//   - Verifies output readback to prevent dead-code elimination
// ============================================================================

use ash::vk;
use std::ffi::CStr;

const VRC_Q230_SPV: &[u8] = include_bytes!("shaders/vrc_q230.spv");
const IEEE_F32_SPV: &[u8] = include_bytes!("shaders/ieee_f32_blade.spv");
const IEEE_F64_SPV: &[u8] = include_bytes!("shaders/ieee_f64_blade.spv");
const VRC_ROTOR3D_SPV: &[u8] = include_bytes!("shaders/vrc_rotor3d_q230.spv");
const IEEE_ROTOR3D_F32_SPV: &[u8] = include_bytes!("shaders/ieee_rotor3d_f32.spv");
const IEEE_ROTOR3D_F64_SPV: &[u8] = include_bytes!("shaders/ieee_rotor3d_f64.spv");

const N_ELEMS: u32 = 16_777_216; // 16M elements per dispatch (blade benchmark)
const N_ROTORS: u32 = 4_194_304; // 4M 3D rotors + vectors per dispatch (GA operator benchmark)
const LOCAL_SIZE_X: u32 = 256;
const WARMUP_RUNS: usize = 3;
const BENCH_RUNS: usize = 10;

#[repr(C)]
#[derive(Copy, Clone)]
struct PushParams {
    count: u32,
    iters: u32,
}

struct GpuBuf {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: vk::DeviceSize,
}

fn find_memory_type(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    flags: vk::MemoryPropertyFlags,
) -> Option<u32> {
    (0..mem_props.memory_type_count).find(|&i| {
        (type_bits & (1 << i)) != 0
            && mem_props.memory_types[i as usize]
                .property_flags
                .contains(flags)
    })
}

unsafe fn create_buffer(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    size: vk::DeviceSize,
    usage: vk::BufferUsageFlags,
    flags: vk::MemoryPropertyFlags,
) -> GpuBuf {
    let info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = device.create_buffer(&info, None).expect("create_buffer");
    let req = device.get_buffer_memory_requirements(buffer);
    let mem_type = find_memory_type(mem_props, req.memory_type_bits, flags)
        .expect("matching Vulkan memory type");
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type);
    let memory = device
        .allocate_memory(&alloc, None)
        .expect("allocate_memory");
    device
        .bind_buffer_memory(buffer, memory, 0)
        .expect("bind_buffer_memory");
    GpuBuf {
        buffer,
        memory,
        size,
    }
}

unsafe fn destroy_buffer(device: &ash::Device, buf: GpuBuf) {
    device.destroy_buffer(buf.buffer, None);
    device.free_memory(buf.memory, None);
}

unsafe fn upload_to_device_local(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    dst: &GpuBuf,
    bytes: &[u8],
) {
    let staging = create_buffer(
        device,
        mem_props,
        dst.size,
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    );
    let ptr = device
        .map_memory(staging.memory, 0, dst.size, vk::MemoryMapFlags::empty())
        .expect("map staging");
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr as *mut u8, bytes.len());
    device.unmap_memory(staging.memory);

    let alloc = vk::CommandBufferAllocateInfo::default()
        .command_pool(cmd_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    let cmd = device.allocate_command_buffers(&alloc).unwrap()[0];
    device
        .begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )
        .unwrap();
    let region = vk::BufferCopy::default().size(dst.size);
    device.cmd_copy_buffer(cmd, staging.buffer, dst.buffer, &[region]);
    device.end_command_buffer(cmd).unwrap();

    let cmds = [cmd];
    let submit = vk::SubmitInfo::default().command_buffers(&cmds);
    device
        .queue_submit(queue, &[submit], vk::Fence::null())
        .unwrap();
    device.queue_wait_idle(queue).unwrap();
    device.free_command_buffers(cmd_pool, &cmds);
    destroy_buffer(device, staging);
}

unsafe fn readback_first_bytes(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    src: &GpuBuf,
    n_bytes: usize,
) -> Vec<u8> {
    let staging = create_buffer(
        device,
        mem_props,
        n_bytes as vk::DeviceSize,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    );
    let alloc = vk::CommandBufferAllocateInfo::default()
        .command_pool(cmd_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    let cmd = device.allocate_command_buffers(&alloc).unwrap()[0];
    device
        .begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )
        .unwrap();
    let region = vk::BufferCopy::default().size(n_bytes as vk::DeviceSize);
    device.cmd_copy_buffer(cmd, src.buffer, staging.buffer, &[region]);
    device.end_command_buffer(cmd).unwrap();

    let cmds = [cmd];
    let submit = vk::SubmitInfo::default().command_buffers(&cmds);
    device
        .queue_submit(queue, &[submit], vk::Fence::null())
        .unwrap();
    device.queue_wait_idle(queue).unwrap();
    device.free_command_buffers(cmd_pool, &cmds);

    let ptr = device
        .map_memory(
            staging.memory,
            0,
            n_bytes as vk::DeviceSize,
            vk::MemoryMapFlags::empty(),
        )
        .unwrap();
    let mut out = vec![0u8; n_bytes];
    std::ptr::copy_nonoverlapping(ptr as *const u8, out.as_mut_ptr(), n_bytes);
    device.unmap_memory(staging.memory);
    destroy_buffer(device, staging);
    out
}

struct PipelineBundle {
    module: vk::ShaderModule,
    dset_layout: vk::DescriptorSetLayout,
    pipe_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    dpool: vk::DescriptorPool,
    dset: vk::DescriptorSet,
}

unsafe fn create_compute_pipeline(
    device: &ash::Device,
    spv_bytes: &[u8],
    buffers: &[&GpuBuf],
) -> PipelineBundle {
    let n_bufs = buffers.len() as u32;
    let spv_words: Vec<u32> = spv_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let sm_info = vk::ShaderModuleCreateInfo::default().code(&spv_words);
    let module = device.create_shader_module(&sm_info, None).unwrap();

    let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..n_bufs)
        .map(|i| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        })
        .collect();
    let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    let dset_layout = device
        .create_descriptor_set_layout(&dsl_info, None)
        .unwrap();

    let pc_range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(std::mem::size_of::<PushParams>() as u32);
    let dsls = [dset_layout];
    let pcs = [pc_range];
    let pl_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&dsls)
        .push_constant_ranges(&pcs);
    let pipe_layout = device.create_pipeline_layout(&pl_info, None).unwrap();

    let entry = c"main";
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(entry);
    let cp_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(pipe_layout);
    let pipeline = device
        .create_compute_pipelines(vk::PipelineCache::null(), &[cp_info], None)
        .unwrap()[0];

    let pool_sizes = [vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(n_bufs)];
    let dp_info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(1)
        .pool_sizes(&pool_sizes);
    let dpool = device.create_descriptor_pool(&dp_info, None).unwrap();
    let ds_alloc = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(dpool)
        .set_layouts(&dsls);
    let dset = device.allocate_descriptor_sets(&ds_alloc).unwrap()[0];

    let buf_infos: Vec<vk::DescriptorBufferInfo> = buffers
        .iter()
        .map(|b| {
            vk::DescriptorBufferInfo::default()
                .buffer(b.buffer)
                .offset(0)
                .range(b.size)
        })
        .collect();
    let writes: Vec<vk::WriteDescriptorSet> = (0..buffers.len())
        .map(|i| {
            vk::WriteDescriptorSet::default()
                .dst_set(dset)
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&buf_infos[i]))
        })
        .collect();
    device.update_descriptor_sets(&writes, &[]);

    PipelineBundle {
        module,
        dset_layout,
        pipe_layout,
        pipeline,
        dpool,
        dset,
    }
}

unsafe fn destroy_pipeline(device: &ash::Device, pb: PipelineBundle) {
    device.destroy_descriptor_pool(pb.dpool, None);
    device.destroy_pipeline(pb.pipeline, None);
    device.destroy_pipeline_layout(pb.pipe_layout, None);
    device.destroy_descriptor_set_layout(pb.dset_layout, None);
    device.destroy_shader_module(pb.module, None);
}

/// Runs a compute pipeline with hardware `VK_QUERY_TYPE_TIMESTAMP` and returns median GPU time in ms.
#[allow(clippy::too_many_arguments)]
unsafe fn time_dispatch_ms(
    device: &ash::Device,
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    qpool: vk::QueryPool,
    timestamp_period_ns: f64,
    pb: &PipelineBundle,
    count: u32,
    iters: u32,
) -> f64 {
    let groups = count.div_ceil(LOCAL_SIZE_X);
    let pc = PushParams { count, iters };
    let pc_bytes = std::slice::from_raw_parts(
        (&pc as *const PushParams) as *const u8,
        std::mem::size_of::<PushParams>(),
    );

    let alloc = vk::CommandBufferAllocateInfo::default()
        .command_pool(cmd_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    let cmd = device.allocate_command_buffers(&alloc).unwrap()[0];

    let mut samples_ms = Vec::with_capacity(BENCH_RUNS);
    for run in 0..(WARMUP_RUNS + BENCH_RUNS) {
        device
            .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
            .unwrap();
        device
            .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
            .unwrap();
        device.cmd_reset_query_pool(cmd, qpool, 0, 2);
        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pb.pipeline);
        device.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            pb.pipe_layout,
            0,
            &[pb.dset],
            &[],
        );
        device.cmd_push_constants(
            cmd,
            pb.pipe_layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            pc_bytes,
        );
        device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, qpool, 0);
        device.cmd_dispatch(cmd, groups, 1, 1);
        device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qpool, 1);
        device.end_command_buffer(cmd).unwrap();

        let cmds = [cmd];
        let submit = vk::SubmitInfo::default().command_buffers(&cmds);
        device
            .queue_submit(queue, &[submit], vk::Fence::null())
            .unwrap();
        device.queue_wait_idle(queue).unwrap();

        if run >= WARMUP_RUNS {
            let mut ts = [0u64; 2];
            device
                .get_query_pool_results(
                    qpool,
                    0,
                    &mut ts,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
                .unwrap();
            let ns = (ts[1].saturating_sub(ts[0])) as f64 * timestamp_period_ns;
            samples_ms.push(ns * 1e-6);
        }
    }

    device.free_command_buffers(cmd_pool, &[cmd]);
    samples_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples_ms[samples_ms.len() / 2]
}

fn main() {
    unsafe {
        let entry = ash::Entry::load().expect("load libvulkan");
        let app_info = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
        let inst_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = entry.create_instance(&inst_info, None).expect("vkInstance");

        let pdevs = instance.enumerate_physical_devices().unwrap();
        assert!(!pdevs.is_empty(), "No Vulkan physical devices found");
        // Prefer discrete GPU when available
        let pdev = pdevs
            .iter()
            .copied()
            .find(|&pd| {
                instance.get_physical_device_properties(pd).device_type
                    == vk::PhysicalDeviceType::DISCRETE_GPU
            })
            .unwrap_or(pdevs[0]);

        let props = instance.get_physical_device_properties(pdev);
        let feats = instance.get_physical_device_features(pdev);
        let dev_name = CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy();
        let ts_period = props.limits.timestamp_period as f64;
        let has_fp64 = feats.shader_float64 == vk::TRUE;

        println!("=== VULKAN GPU BENCHMARK (ZERO-PCIE-BIAS HARDWARE TIMESTAMPS) ===");
        println!(
            "Device: {} | FP64: {} | timestampPeriod: {} ns | N = {} elements",
            dev_name, has_fp64, ts_period, N_ELEMS
        );

        let qfams = instance.get_physical_device_queue_family_properties(pdev);
        let qfam_idx = qfams
            .iter()
            .enumerate()
            .find(|(_, q)| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .map(|(i, _)| i as u32)
            .expect("compute queue family");

        let prio = [1.0f32];
        let q_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(qfam_idx)
            .queue_priorities(&prio)];
        let enabled_feats = vk::PhysicalDeviceFeatures::default().shader_float64(has_fp64);
        let dev_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&q_info)
            .enabled_features(&enabled_feats);
        let device = instance.create_device(pdev, &dev_info, None).unwrap();
        let queue = device.get_device_queue(qfam_idx, 0);
        let mem_props = instance.get_physical_device_memory_properties(pdev);

        let cp_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(qfam_idx)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let cmd_pool = device.create_command_pool(&cp_info, None).unwrap();

        let qp_info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(2);
        let qpool = device.create_query_pool(&qp_info, None).unwrap();

        let n = N_ELEMS as usize;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC;
        let dev_local = vk::MemoryPropertyFlags::DEVICE_LOCAL;

        // ---------------- 1. VrcLine64 Q2.30 (8 B/elem: u32 payload + u32 meta) ----------------
        let sz_u32 = (n * 4) as vk::DeviceSize;
        let a_pay = create_buffer(&device, &mem_props, sz_u32, usage, dev_local);
        let b_pay = create_buffer(&device, &mem_props, sz_u32, usage, dev_local);
        let c_pay = create_buffer(&device, &mem_props, sz_u32, usage, dev_local);
        let a_meta = create_buffer(&device, &mem_props, sz_u32, usage, dev_local);
        let b_meta = create_buffer(&device, &mem_props, sz_u32, usage, dev_local);
        let c_meta = create_buffer(&device, &mem_props, sz_u32, usage, dev_local);

        let pay_init = vec![1u32 << 30; n];
        let meta_a_init = vec![0x0000_0300u32; n]; // scale=0, blade=e12, flags=0
        let meta_b_init = vec![0x0000_0300u32; n]; // e12 * e12 = -1 (0x80)
        upload_to_device_local(
            &device,
            &mem_props,
            queue,
            cmd_pool,
            &a_pay,
            std::slice::from_raw_parts(pay_init.as_ptr() as *const u8, n * 4),
        );
        upload_to_device_local(
            &device,
            &mem_props,
            queue,
            cmd_pool,
            &b_pay,
            std::slice::from_raw_parts(pay_init.as_ptr() as *const u8, n * 4),
        );
        upload_to_device_local(
            &device,
            &mem_props,
            queue,
            cmd_pool,
            &a_meta,
            std::slice::from_raw_parts(meta_a_init.as_ptr() as *const u8, n * 4),
        );
        upload_to_device_local(
            &device,
            &mem_props,
            queue,
            cmd_pool,
            &b_meta,
            std::slice::from_raw_parts(meta_b_init.as_ptr() as *const u8, n * 4),
        );
        drop(pay_init);
        drop(meta_a_init);
        drop(meta_b_init);

        let pb_vrc = create_compute_pipeline(
            &device,
            VRC_Q230_SPV,
            &[&a_pay, &b_pay, &c_pay, &a_meta, &b_meta, &c_meta],
        );
        let vrc_bw_ms = time_dispatch_ms(
            &device, queue, cmd_pool, qpool, ts_period, &pb_vrc, N_ELEMS, 1,
        );
        let vrc_cmp_ms = time_dispatch_ms(
            &device, queue, cmd_pool, qpool, ts_period, &pb_vrc, N_ELEMS, 128,
        );
        let check_pay = readback_first_bytes(&device, &mem_props, queue, cmd_pool, &c_pay, 4);
        let check_meta = readback_first_bytes(&device, &mem_props, queue, cmd_pool, &c_meta, 4);
        let got_pay = u32::from_le_bytes(check_pay.try_into().unwrap());
        let got_meta = u32::from_le_bytes(check_meta.try_into().unwrap());
        assert_eq!(got_pay, 1u32 << 30, "VrcLine64 GPU Q2.30 readback mismatch");
        // e12 * e12^128 = +e12 (blade 0x03)
        assert_eq!(
            (got_meta >> 8) & 0xFF,
            0x03,
            "VrcLine64 GPU blade parity mismatch"
        );

        destroy_pipeline(&device, pb_vrc);
        destroy_buffer(&device, a_pay);
        destroy_buffer(&device, b_pay);
        destroy_buffer(&device, c_pay);
        destroy_buffer(&device, a_meta);
        destroy_buffer(&device, b_meta);
        destroy_buffer(&device, c_meta);

        // ---------------- 2. IEEE 754 FP32 + blade (8 B/elem: f32 + u32 blade) ----------------
        let a_f32 = create_buffer(&device, &mem_props, sz_u32, usage, dev_local);
        let b_f32 = create_buffer(&device, &mem_props, sz_u32, usage, dev_local);
        let c_f32 = create_buffer(&device, &mem_props, sz_u32, usage, dev_local);
        let a_bl = create_buffer(&device, &mem_props, sz_u32, usage, dev_local);
        let b_bl = create_buffer(&device, &mem_props, sz_u32, usage, dev_local);
        let c_bl = create_buffer(&device, &mem_props, sz_u32, usage, dev_local);

        let f32_init = vec![1.0f32; n];
        let bl_init = vec![0x03u32; n];
        upload_to_device_local(
            &device,
            &mem_props,
            queue,
            cmd_pool,
            &a_f32,
            std::slice::from_raw_parts(f32_init.as_ptr() as *const u8, n * 4),
        );
        upload_to_device_local(
            &device,
            &mem_props,
            queue,
            cmd_pool,
            &b_f32,
            std::slice::from_raw_parts(f32_init.as_ptr() as *const u8, n * 4),
        );
        upload_to_device_local(
            &device,
            &mem_props,
            queue,
            cmd_pool,
            &a_bl,
            std::slice::from_raw_parts(bl_init.as_ptr() as *const u8, n * 4),
        );
        upload_to_device_local(
            &device,
            &mem_props,
            queue,
            cmd_pool,
            &b_bl,
            std::slice::from_raw_parts(bl_init.as_ptr() as *const u8, n * 4),
        );
        drop(f32_init);

        let pb_f32 = create_compute_pipeline(
            &device,
            IEEE_F32_SPV,
            &[&a_f32, &b_f32, &c_f32, &a_bl, &b_bl, &c_bl],
        );
        let f32_bw_ms = time_dispatch_ms(
            &device, queue, cmd_pool, qpool, ts_period, &pb_f32, N_ELEMS, 1,
        );
        let f32_cmp_ms = time_dispatch_ms(
            &device, queue, cmd_pool, qpool, ts_period, &pb_f32, N_ELEMS, 128,
        );
        let chk_f32 = readback_first_bytes(&device, &mem_props, queue, cmd_pool, &c_f32, 4);
        assert_eq!(f32::from_le_bytes(chk_f32.try_into().unwrap()), 1.0);

        destroy_pipeline(&device, pb_f32);
        destroy_buffer(&device, a_f32);
        destroy_buffer(&device, b_f32);
        destroy_buffer(&device, c_f32);

        // ---------------- 3. IEEE 754 FP64 + blade (12 B/elem: f64 + u32 blade) ----------------
        let mut f64_bw_ms = f64::NAN;
        let mut f64_cmp_ms = f64::NAN;
        if has_fp64 {
            let sz_f64 = (n * 8) as vk::DeviceSize;
            let a_f64 = create_buffer(&device, &mem_props, sz_f64, usage, dev_local);
            let b_f64 = create_buffer(&device, &mem_props, sz_f64, usage, dev_local);
            let c_f64 = create_buffer(&device, &mem_props, sz_f64, usage, dev_local);
            let f64_init = vec![1.0f64; n];
            upload_to_device_local(
                &device,
                &mem_props,
                queue,
                cmd_pool,
                &a_f64,
                std::slice::from_raw_parts(f64_init.as_ptr() as *const u8, n * 8),
            );
            upload_to_device_local(
                &device,
                &mem_props,
                queue,
                cmd_pool,
                &b_f64,
                std::slice::from_raw_parts(f64_init.as_ptr() as *const u8, n * 8),
            );
            drop(f64_init);

            let pb_f64 = create_compute_pipeline(
                &device,
                IEEE_F64_SPV,
                &[&a_f64, &b_f64, &c_f64, &a_bl, &b_bl, &c_bl],
            );
            f64_bw_ms = time_dispatch_ms(
                &device, queue, cmd_pool, qpool, ts_period, &pb_f64, N_ELEMS, 1,
            );
            f64_cmp_ms = time_dispatch_ms(
                &device, queue, cmd_pool, qpool, ts_period, &pb_f64, N_ELEMS, 128,
            );
            let chk_f64 = readback_first_bytes(&device, &mem_props, queue, cmd_pool, &c_f64, 8);
            assert_eq!(f64::from_le_bytes(chk_f64.try_into().unwrap()), 1.0);

            destroy_pipeline(&device, pb_f64);
            destroy_buffer(&device, a_f64);
            destroy_buffer(&device, b_f64);
            destroy_buffer(&device, c_f64);
        }

        destroy_buffer(&device, a_bl);
        destroy_buffer(&device, b_bl);
        destroy_buffer(&device, c_bl);
        drop(bl_init);

        // ---------------- 4. GA 3D ROTOR COMPOSE + SANDWICH R v R~ (4M elements) ----------------
        let nr = N_ROTORS as usize;
        let half_ang = 0.5_f64 * 0.013_711_f64;
        let (sa, ca) = half_ang.sin_cos();
        let norm_axis = (1.0_f64 + 4.0 + 9.0).sqrt();
        let (rx_f64, ry_f64, rz_f64) = (
            1.0 / norm_axis * sa,
            2.0 / norm_axis * sa,
            3.0 / norm_axis * sa,
        );
        let q30 = 1073741824.0_f64;

        // 4A. VrcLine64 Q2.30 ivec4 (16 B/rotor, 16 B/vec)
        let sz_i4 = (nr * 16) as vk::DeviceSize;
        let ra_q = create_buffer(&device, &mem_props, sz_i4, usage, dev_local);
        let rb_q = create_buffer(&device, &mem_props, sz_i4, usage, dev_local);
        let rc_q = create_buffer(&device, &mem_props, sz_i4, usage, dev_local);
        let vi_q = create_buffer(&device, &mem_props, sz_i4, usage, dev_local);
        let vo_q = create_buffer(&device, &mem_props, sz_i4, usage, dev_local);

        let r_q_elem = [
            (ca * q30).round() as i32,
            (rx_f64 * q30).round() as i32,
            (ry_f64 * q30).round() as i32,
            (rz_f64 * q30).round() as i32,
        ];
        let v_q_elem = [
            (0.6 * q30).round() as i32,
            (-0.3 * q30).round() as i32,
            (0.5 * q30).round() as i32,
            0i32,
        ];
        let rq_init = vec![r_q_elem; nr];
        let vq_init = vec![v_q_elem; nr];
        upload_to_device_local(
            &device,
            &mem_props,
            queue,
            cmd_pool,
            &ra_q,
            std::slice::from_raw_parts(rq_init.as_ptr() as *const u8, nr * 16),
        );
        upload_to_device_local(
            &device,
            &mem_props,
            queue,
            cmd_pool,
            &rb_q,
            std::slice::from_raw_parts(rq_init.as_ptr() as *const u8, nr * 16),
        );
        upload_to_device_local(
            &device,
            &mem_props,
            queue,
            cmd_pool,
            &vi_q,
            std::slice::from_raw_parts(vq_init.as_ptr() as *const u8, nr * 16),
        );
        drop(rq_init);
        drop(vq_init);

        let pb_rq = create_compute_pipeline(
            &device,
            VRC_ROTOR3D_SPV,
            &[&ra_q, &rb_q, &rc_q, &vi_q, &vo_q],
        );
        let rq_bw_ms = time_dispatch_ms(
            &device, queue, cmd_pool, qpool, ts_period, &pb_rq, N_ROTORS, 1,
        );
        let rq_cmp64_ms = time_dispatch_ms(
            &device, queue, cmd_pool, qpool, ts_period, &pb_rq, N_ROTORS, 64,
        );
        let rq_cmp512_ms = time_dispatch_ms(
            &device, queue, cmd_pool, qpool, ts_period, &pb_rq, N_ROTORS, 512,
        );
        let chk_rq = readback_first_bytes(&device, &mem_props, queue, cmd_pool, &vo_q, 16);
        let vq_out = [
            i32::from_le_bytes(chk_rq[0..4].try_into().unwrap()) as f64 / q30,
            i32::from_le_bytes(chk_rq[4..8].try_into().unwrap()) as f64 / q30,
            i32::from_le_bytes(chk_rq[8..12].try_into().unwrap()) as f64 / q30,
        ];
        let v0_norm = (0.6_f64 * 0.6 + 0.3 * 0.3 + 0.5 * 0.5).sqrt();
        let vq_norm =
            (vq_out[0] * vq_out[0] + vq_out[1] * vq_out[1] + vq_out[2] * vq_out[2]).sqrt();
        assert!(
            (vq_norm - v0_norm).abs() < 1e-4,
            "GPU Q2.30 rotor sandwich norm drift: {vq_norm}"
        );
        destroy_pipeline(&device, pb_rq);
        destroy_buffer(&device, ra_q);
        destroy_buffer(&device, rb_q);
        destroy_buffer(&device, rc_q);
        destroy_buffer(&device, vi_q);
        destroy_buffer(&device, vo_q);

        // 4B. IEEE 754 FP32 vec4 (16 B/rotor, 16 B/vec)
        let ra_f32 = create_buffer(&device, &mem_props, sz_i4, usage, dev_local);
        let rb_f32 = create_buffer(&device, &mem_props, sz_i4, usage, dev_local);
        let rc_f32 = create_buffer(&device, &mem_props, sz_i4, usage, dev_local);
        let vi_f32 = create_buffer(&device, &mem_props, sz_i4, usage, dev_local);
        let vo_f32 = create_buffer(&device, &mem_props, sz_i4, usage, dev_local);
        let rf32_init = vec![[ca as f32, rx_f64 as f32, ry_f64 as f32, rz_f64 as f32]; nr];
        let vf32_init = vec![[0.6f32, -0.3f32, 0.5f32, 0.0f32]; nr];
        upload_to_device_local(
            &device,
            &mem_props,
            queue,
            cmd_pool,
            &ra_f32,
            std::slice::from_raw_parts(rf32_init.as_ptr() as *const u8, nr * 16),
        );
        upload_to_device_local(
            &device,
            &mem_props,
            queue,
            cmd_pool,
            &rb_f32,
            std::slice::from_raw_parts(rf32_init.as_ptr() as *const u8, nr * 16),
        );
        upload_to_device_local(
            &device,
            &mem_props,
            queue,
            cmd_pool,
            &vi_f32,
            std::slice::from_raw_parts(vf32_init.as_ptr() as *const u8, nr * 16),
        );
        drop(rf32_init);
        drop(vf32_init);

        let pb_rf32 = create_compute_pipeline(
            &device,
            IEEE_ROTOR3D_F32_SPV,
            &[&ra_f32, &rb_f32, &rc_f32, &vi_f32, &vo_f32],
        );
        let rf32_bw_ms = time_dispatch_ms(
            &device, queue, cmd_pool, qpool, ts_period, &pb_rf32, N_ROTORS, 1,
        );
        let rf32_cmp64_ms = time_dispatch_ms(
            &device, queue, cmd_pool, qpool, ts_period, &pb_rf32, N_ROTORS, 64,
        );
        let rf32_cmp512_ms = time_dispatch_ms(
            &device, queue, cmd_pool, qpool, ts_period, &pb_rf32, N_ROTORS, 512,
        );
        let chk_rf32 = readback_first_bytes(&device, &mem_props, queue, cmd_pool, &vo_f32, 16);
        let vf32_out = [
            f32::from_le_bytes(chk_rf32[0..4].try_into().unwrap()) as f64,
            f32::from_le_bytes(chk_rf32[4..8].try_into().unwrap()) as f64,
            f32::from_le_bytes(chk_rf32[8..12].try_into().unwrap()) as f64,
        ];
        let vf32_norm =
            (vf32_out[0] * vf32_out[0] + vf32_out[1] * vf32_out[1] + vf32_out[2] * vf32_out[2])
                .sqrt();
        destroy_pipeline(&device, pb_rf32);
        destroy_buffer(&device, ra_f32);
        destroy_buffer(&device, rb_f32);
        destroy_buffer(&device, rc_f32);
        destroy_buffer(&device, vi_f32);
        destroy_buffer(&device, vo_f32);

        // 4C. IEEE 754 FP64 dvec4 (32 B/rotor, 32 B/vec)
        let mut rf64_bw_ms = f64::NAN;
        let mut rf64_cmp64_ms = f64::NAN;
        let mut rf64_cmp512_ms = f64::NAN;
        let mut vf64_out = [f64::NAN; 3];
        if has_fp64 {
            let sz_d4 = (nr * 32) as vk::DeviceSize;
            let ra_f64 = create_buffer(&device, &mem_props, sz_d4, usage, dev_local);
            let rb_f64 = create_buffer(&device, &mem_props, sz_d4, usage, dev_local);
            let rc_f64 = create_buffer(&device, &mem_props, sz_d4, usage, dev_local);
            let vi_f64 = create_buffer(&device, &mem_props, sz_d4, usage, dev_local);
            let vo_f64 = create_buffer(&device, &mem_props, sz_d4, usage, dev_local);
            let rf64_init = vec![[ca, rx_f64, ry_f64, rz_f64]; nr];
            let vf64_init = vec![[0.6_f64, -0.3, 0.5, 0.0]; nr];
            upload_to_device_local(
                &device,
                &mem_props,
                queue,
                cmd_pool,
                &ra_f64,
                std::slice::from_raw_parts(rf64_init.as_ptr() as *const u8, nr * 32),
            );
            upload_to_device_local(
                &device,
                &mem_props,
                queue,
                cmd_pool,
                &rb_f64,
                std::slice::from_raw_parts(rf64_init.as_ptr() as *const u8, nr * 32),
            );
            upload_to_device_local(
                &device,
                &mem_props,
                queue,
                cmd_pool,
                &vi_f64,
                std::slice::from_raw_parts(vf64_init.as_ptr() as *const u8, nr * 32),
            );
            drop(rf64_init);
            drop(vf64_init);

            let pb_rf64 = create_compute_pipeline(
                &device,
                IEEE_ROTOR3D_F64_SPV,
                &[&ra_f64, &rb_f64, &rc_f64, &vi_f64, &vo_f64],
            );
            rf64_bw_ms = time_dispatch_ms(
                &device, queue, cmd_pool, qpool, ts_period, &pb_rf64, N_ROTORS, 1,
            );
            rf64_cmp64_ms = time_dispatch_ms(
                &device, queue, cmd_pool, qpool, ts_period, &pb_rf64, N_ROTORS, 64,
            );
            rf64_cmp512_ms = time_dispatch_ms(
                &device, queue, cmd_pool, qpool, ts_period, &pb_rf64, N_ROTORS, 512,
            );
            let chk_rf64 = readback_first_bytes(&device, &mem_props, queue, cmd_pool, &vo_f64, 32);
            vf64_out = [
                f64::from_le_bytes(chk_rf64[0..8].try_into().unwrap()),
                f64::from_le_bytes(chk_rf64[8..16].try_into().unwrap()),
                f64::from_le_bytes(chk_rf64[16..24].try_into().unwrap()),
            ];
            destroy_pipeline(&device, pb_rf64);
            destroy_buffer(&device, ra_f64);
            destroy_buffer(&device, rb_f64);
            destroy_buffer(&device, rc_f64);
            destroy_buffer(&device, vi_f64);
            destroy_buffer(&device, vo_f64);
        }

        device.destroy_query_pool(qpool, None);
        device.destroy_command_pool(cmd_pool, None);
        device.destroy_device(None);
        instance.destroy_instance(None);

        let gb_vrc = (n as f64 * 8.0 * 3.0) / 1e9; // 2 reads + 1 write of 8 B/elem
        let gb_f32 = (n as f64 * 8.0 * 3.0) / 1e9;
        let gb_f64 = (n as f64 * 12.0 * 3.0) / 1e9; // 2 reads + 1 write of 12 B/elem
        let gops_cmp = (n as f64 * 128.0) / 1e9;
        let grots_64 = (nr as f64 * 64.0) / 1e9;
        let grots_512 = (nr as f64 * 512.0) / 1e9;
        let err_q30_vs_f64 = ((vq_out[0] - vf64_out[0]).powi(2)
            + (vq_out[1] - vf64_out[1]).powi(2)
            + (vq_out[2] - vf64_out[2]).powi(2))
        .sqrt();
        let err_f32_vs_f64 = ((vf32_out[0] - vf64_out[0]).powi(2)
            + (vf32_out[1] - vf64_out[1]).powi(2)
            + (vf32_out[2] - vf64_out[2]).powi(2))
        .sqrt();

        println!("\n--- MODE A: VRAM BANDWIDTH-BOUND (16M elements, 1 op/thread) ---");
        println!(
            "VrcLine64 Q2.30 (8 B/elem)  : {:7.3} ms | {:7.2} GB/s VRAM",
            vrc_bw_ms,
            gb_vrc / (vrc_bw_ms * 1e-3)
        );
        println!(
            "IEEE 754 FP32   (8 B/elem)  : {:7.3} ms | {:7.2} GB/s VRAM",
            f32_bw_ms,
            gb_f32 / (f32_bw_ms * 1e-3)
        );
        println!(
            "IEEE 754 FP64   (12 B/elem) : {:7.3} ms | {:7.2} GB/s VRAM (VrcLine64 speedup: {:.2}x)",
            f64_bw_ms,
            gb_f64 / (f64_bw_ms * 1e-3),
            f64_bw_ms / vrc_bw_ms
        );

        println!(
            "\n--- MODE B: GPU ALU COMPUTE-BOUND (16M elements x 128 iters = 2.15G blade ops) ---"
        );
        println!(
            "VrcLine64 Q2.30 (INT32 umul): {:7.3} ms | {:7.2} G-blade-ops/s",
            vrc_cmp_ms,
            gops_cmp / (vrc_cmp_ms * 1e-3)
        );
        println!(
            "IEEE 754 FP32   (FP32 + u32): {:7.3} ms | {:7.2} G-blade-ops/s",
            f32_cmp_ms,
            gops_cmp / (f32_cmp_ms * 1e-3)
        );
        println!(
            "IEEE 754 FP64   (FP64 + u32): {:7.3} ms | {:7.2} G-blade-ops/s (VrcLine64 speedup vs FP64: {:.2}x)",
            f64_cmp_ms,
            gops_cmp / (f64_cmp_ms * 1e-3),
            f64_cmp_ms / vrc_cmp_ms
        );

        println!(
            "\n--- MODE C1: GA 3D ROTOR COMPOSE + SANDWICH R v R~ (4M elems, 1 iter — VRAM BW) ---"
        );
        println!("VrcLine64 Q2.30 (16 B/rot)  : {:7.3} ms", rq_bw_ms);
        println!("IEEE 754 FP32   (16 B/rot)  : {:7.3} ms", rf32_bw_ms);
        println!(
            "IEEE 754 FP64   (32 B/rot)  : {:7.3} ms (VrcLine64 speedup vs FP64: {:.2}x)",
            rf64_bw_ms,
            rf64_bw_ms / rq_bw_ms
        );

        println!("\n--- MODE C2: GA 3D ROTOR + SANDWICH (4M x 64 iters = 268M ops — ALU) ---");
        println!(
            "VrcLine64 Q2.30 (imulExt)   : {:7.3} ms | {:7.2} G-(rot+sand)/s",
            rq_cmp64_ms,
            grots_64 / (rq_cmp64_ms * 1e-3)
        );
        println!(
            "IEEE 754 FP32   (FFMA)      : {:7.3} ms | {:7.2} G-(rot+sand)/s",
            rf32_cmp64_ms,
            grots_64 / (rf32_cmp64_ms * 1e-3)
        );
        println!(
            "IEEE 754 FP64   (DFMA 1:64) : {:7.3} ms | {:7.2} G-(rot+sand)/s (VrcLine64 speedup vs FP64: {:.2}x)",
            rf64_cmp64_ms,
            grots_64 / (rf64_cmp64_ms * 1e-3),
            rf64_cmp64_ms / rq_cmp64_ms
        );

        println!(
            "\n--- MODE C3 (DCE AUDIT): GA 3D ROTOR + SANDWICH (4M x 512 iters = 2.15G ops) ---"
        );
        println!(
            "VrcLine64 Q2.30 (imulExt)   : {:7.3} ms | {:7.2} G-(rot+sand)/s | 512/64 ratio: {:.2}x | err vs f64: {:.3e}",
            rq_cmp512_ms,
            grots_512 / (rq_cmp512_ms * 1e-3),
            rq_cmp512_ms / rq_cmp64_ms,
            err_q30_vs_f64
        );
        println!(
            "IEEE 754 FP32   (FFMA)      : {:7.3} ms | {:7.2} G-(rot+sand)/s | 512/64 ratio: {:.2}x | err vs f64: {:.3e} (norm drift: {:.3e})",
            rf32_cmp512_ms,
            grots_512 / (rf32_cmp512_ms * 1e-3),
            rf32_cmp512_ms / rf32_cmp64_ms,
            err_f32_vs_f64,
            (vf32_norm - v0_norm).abs()
        );
        println!(
            "IEEE 754 FP64   (DFMA 1:64) : {:7.3} ms | {:7.2} G-(rot+sand)/s | 512/64 ratio: {:.2}x (VrcLine64 speedup vs FP64: {:.2}x)",
            rf64_cmp512_ms,
            grots_512 / (rf64_cmp512_ms * 1e-3),
            rf64_cmp512_ms / rf64_cmp64_ms,
            rf64_cmp512_ms / rq_cmp512_ms
        );
    }
}
