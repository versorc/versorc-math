// ============================================================================
// VERSORC SLANG AOT PRIMITIVE: CL2_BATCH
// Batch Cl(2, 0) Planar Multivector Operators (0..=4) on [s, e1, e2, e12]
// License: Apache-2.0
// ============================================================================

struct Cl2PushConstants {
    uint num_elements;
    uint op_code;
    uint _pad0;
    uint _pad1;
};

float4 cl2_gp(float4 a, float4 b) {
    // e1^2 = +1, e2^2 = +1, e12^2 = -1, e1*e2 = e12, e2*e1 = -e12
    float c0 = a.x * b.x + a.y * b.y + a.z * b.z - a.w * b.w;
    float c1 = a.x * b.y + a.y * b.x - a.z * b.w + a.w * b.z;
    float c2 = a.x * b.z + a.z * b.x + a.y * b.w - a.w * b.y;
    float c3 = a.x * b.w + a.w * b.x + a.y * b.z - a.z * b.y;
    return float4(c0, c1, c2, c3);
}

float4 cl2_wedge(float4 a, float4 b) {
    float c0 = a.x * b.x;
    float c1 = a.x * b.y + a.y * b.x;
    float c2 = a.x * b.z + a.z * b.x;
    float c3 = a.x * b.w + a.w * b.x + a.y * b.z - a.z * b.y;
    return float4(c0, c1, c2, c3);
}

void run_cl2_batch(
    uint idx,
    Cl2PushConstants params,
    StructuredBuffer<float> a_coords,
    StructuredBuffer<float> b_coords,
    RWStructuredBuffer<float> out_coords
) {
    if (idx >= params.num_elements) {
        return;
    }

    uint base = idx * 4u;
    float4 a = float4(
        a_coords[base + 0u],
        a_coords[base + 1u],
        a_coords[base + 2u],
        a_coords[base + 3u]
    );

    float4 res = float4(0.0, 0.0, 0.0, 0.0);
    if (params.op_code == 0u) {
        float4 b = float4(b_coords[base + 0u], b_coords[base + 1u], b_coords[base + 2u], b_coords[base + 3u]);
        res = cl2_gp(a, b);
    } else if (params.op_code == 1u) {
        float4 b = float4(b_coords[base + 0u], b_coords[base + 1u], b_coords[base + 2u], b_coords[base + 3u]);
        res = cl2_wedge(a, b);
    } else if (params.op_code == 2u) {
        // Dual: A * I^-1 = A * (-e12) = [a3, a2, -a1, -a0]
        res = float4(a.w, a.z, -a.y, -a.x);
    } else if (params.op_code == 3u) {
        // Reverse: [a0, a1, a2, -a3]
        res = float4(a.x, a.y, a.z, -a.w);
    } else if (params.op_code == 4u) {
        // Exact Cl(2,0) inverse: conj(a) / (a * conj(a)).scalar
        float4 conj = float4(a.x, -a.y, -a.z, -a.w);
        float denom = a.x * a.x - a.y * a.y - a.z * a.z + a.w * a.w;
        if (abs(denom) > 1e-12) {
            res = conj / denom;
        }
    }

    out_coords[base + 0u] = res.x;
    out_coords[base + 1u] = res.y;
    out_coords[base + 2u] = res.z;
    out_coords[base + 3u] = res.w;
}

#ifdef TARGET_CUDA
[shader("compute")]
[numthreads(64, 1, 1)]
void versorc_cl2_batch(
    uint3 tid : SV_DispatchThreadID,
    uniform Cl2PushConstants params,
    StructuredBuffer<float> a_coords,
    StructuredBuffer<float> b_coords,
    RWStructuredBuffer<float> out_coords
) {
    run_cl2_batch(tid.x, params, a_coords, b_coords, out_coords);
}
#else
[[vk::push_constant]] Cl2PushConstants params;
[[vk::binding(0, 0)]] StructuredBuffer<float> a_coords;
[[vk::binding(1, 0)]] StructuredBuffer<float> b_coords;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> out_coords;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    run_cl2_batch(tid.x, params, a_coords, b_coords, out_coords);
}
#endif
