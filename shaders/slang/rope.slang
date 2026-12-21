// ============================================================================
// VERSORC SLANG AOT PRIMITIVE: ROPE (ROTARY POSITION EMBEDDING / SPINOR BANK)
// License: Apache-2.0
// ============================================================================

struct PushConstants {
    uint pos;
    uint n_heads;
    uint head_dim;
    float rope_theta;
    uint is_neox;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

void run_rope(uint gid, PushConstants pc, RWStructuredBuffer<float> v) {
    uint half_dim = pc.head_dim / 2u;
    uint total_pairs = pc.n_heads * half_dim;

    if (gid >= total_pairs) {
        return;
    }

    uint h = gid / half_dim;
    uint i = gid % half_dim;
    uint base = h * pc.head_dim;

    float inv_freq = 1.0 / pow(pc.rope_theta, float(2u * i) / float(pc.head_dim));
    float theta = float(pc.pos) * inv_freq;
    float c = cos(theta);
    float s = sin(theta);

    if (pc.is_neox == 1u) {
        uint idx_a = base + i;
        uint idx_b = base + i + half_dim;
        float a = v[idx_a];
        float b = v[idx_b];
        v[idx_a] = a * c - b * s;
        v[idx_b] = a * s + b * c;
    } else {
        uint idx_a = base + 2u * i;
        uint idx_b = base + 2u * i + 1u;
        float a = v[idx_a];
        float b = v[idx_b];
        v[idx_a] = a * c - b * s;
        v[idx_b] = a * s + b * c;
    }
}

#ifdef TARGET_CUDA
[shader("compute")]
[numthreads(64, 1, 1)]
void versorc_rope(
    uint3 tid : SV_DispatchThreadID,
    uniform PushConstants pc,
    RWStructuredBuffer<float> v
) {
    run_rope(tid.x, pc, v);
}
#else
[[vk::push_constant]] PushConstants pc;
[[vk::binding(0, 0)]] RWStructuredBuffer<float> v;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    run_rope(tid.x, pc, v);
}
#endif
