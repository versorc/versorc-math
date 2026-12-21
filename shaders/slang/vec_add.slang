// ============================================================================
// VERSORC SLANG AOT PRIMITIVE: VEC_ADD
// y[idx] += x[idx] across Vulkan SPIR-V and CUDA PTX
// License: Apache-2.0
// ============================================================================

struct PushConstants {
    uint num_elements;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

void run_vec_add(
    uint idx,
    PushConstants pc,
    StructuredBuffer<float> x,
    RWStructuredBuffer<float> y
) {
    if (idx < pc.num_elements) {
        y[idx] += x[idx];
    }
}

#ifdef TARGET_CUDA
[shader("compute")]
[numthreads(64, 1, 1)]
void versorc_vec_add(
    uint3 tid : SV_DispatchThreadID,
    uniform PushConstants pc,
    StructuredBuffer<float> x,
    RWStructuredBuffer<float> y
) {
    run_vec_add(tid.x, pc, x, y);
}
#else
[[vk::push_constant]] PushConstants pc;
[[vk::binding(0, 0)]] StructuredBuffer<float> x;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> y;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    run_vec_add(tid.x, pc, x, y);
}
#endif
