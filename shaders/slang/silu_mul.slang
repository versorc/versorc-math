// ============================================================================
// VERSORC SLANG AOT PRIMITIVE: SILU_MUL (SWIGLU ACTIVATION FUSION)
// License: Apache-2.0
// ============================================================================

struct PushConstants {
    uint num_elements;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

float silu(float x) {
    return x / (1.0 + exp(-x));
}

void run_silu_mul(
    uint idx,
    PushConstants pc,
    StructuredBuffer<float> gate,
    StructuredBuffer<float> up,
    RWStructuredBuffer<float> act
) {
    if (idx < pc.num_elements) {
        act[idx] = silu(gate[idx]) * up[idx];
    }
}

#ifdef TARGET_CUDA
[shader("compute")]
[numthreads(64, 1, 1)]
void versorc_silu_mul(
    uint3 tid : SV_DispatchThreadID,
    uniform PushConstants pc,
    StructuredBuffer<float> gate,
    StructuredBuffer<float> up,
    RWStructuredBuffer<float> act
) {
    run_silu_mul(tid.x, pc, gate, up, act);
}
#else
[[vk::push_constant]] PushConstants pc;
[[vk::binding(0, 0)]] StructuredBuffer<float> gate;
[[vk::binding(1, 0)]] StructuredBuffer<float> up;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> act;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    run_silu_mul(tid.x, pc, gate, up, act);
}
#endif
