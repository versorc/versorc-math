// ============================================================================
// VERSORC SLANG AOT PRIMITIVE: RMSNORM (SUBGROUP/WARP REDUCTION)
// License: Apache-2.0
// ============================================================================

struct PushConstants {
    uint d_model;
    float eps;
    uint gamma_offset_f32;
    uint _pad1;
};

groupshared float s_subgroup_sums[32];
groupshared float s_inv_rms;

void run_rmsnorm(
    uint tid,
    PushConstants pc,
    StructuredBuffer<float> x_in,
    StructuredBuffer<float> gamma,
    RWStructuredBuffer<float> y_out
) {
    if (pc.d_model == 0u) {
        return;
    }

    float thread_sum = 0.0;
    for (uint i = tid; i < pc.d_model; i += 256u) {
        float val = x_in[i];
        thread_sum += val * val;
    }

    float wave_sum = WaveActiveSum(thread_sum);
    uint lane_count = WaveGetLaneCount();
    uint subgroup_id = tid / lane_count;
    if (WaveIsFirstLane()) {
        s_subgroup_sums[subgroup_id] = wave_sum;
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid == 0u) {
        float total_sum = 0.0;
        uint num_subgroups = (256u + lane_count - 1u) / lane_count;
        for (uint s = 0u; s < num_subgroups; s++) {
            total_sum += s_subgroup_sums[s];
        }
        float mean = total_sum / float(pc.d_model);
        s_inv_rms = rsqrt(mean + pc.eps);
    }
    GroupMemoryBarrierWithGroupSync();

    float inv = s_inv_rms;
    for (uint i = tid; i < pc.d_model; i += 256u) {
        y_out[i] = x_in[i] * inv * gamma[pc.gamma_offset_f32 + i];
    }
}

#ifdef TARGET_CUDA
[shader("compute")]
[numthreads(256, 1, 1)]
void versorc_rmsnorm(
    uint3 ltid : SV_GroupThreadID,
    uniform PushConstants pc,
    StructuredBuffer<float> x_in,
    StructuredBuffer<float> gamma,
    RWStructuredBuffer<float> y_out
) {
    run_rmsnorm(ltid.x, pc, x_in, gamma, y_out);
}
#else
[[vk::push_constant]] PushConstants pc;
[[vk::binding(0, 0)]] StructuredBuffer<float> x_in;
[[vk::binding(1, 0)]] StructuredBuffer<float> gamma;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> y_out;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 ltid : SV_GroupThreadID) {
    run_rmsnorm(ltid.x, pc, x_in, gamma, y_out);
}
#endif
