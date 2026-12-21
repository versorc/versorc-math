// ============================================================================
// VERSORC SLANG AOT PRIMITIVE: POINCARE_MOBIUS_BATCH
// Poincare / Hyperbolic & Conformal Sphere Batch Operations (0..=5)
// License: Apache-2.0
// ============================================================================

import versorc_ga;

struct PoincarePushConstants {
    uint num_elements;
    uint op_code;
    float sphere_cx;
    float sphere_cy;
    float sphere_cz;
    float sphere_radius;
    uint _pad0;
    uint _pad1;
};

void run_poincare_mobius_batch(
    uint idx,
    PoincarePushConstants params,
    StructuredBuffer<float> u_coords,
    StructuredBuffer<float> v_coords,
    RWStructuredBuffer<float> out_coords
) {
    if (idx >= params.num_elements) {
        return;
    }

    uint base3 = idx * 3u;
    float3 u = float3(u_coords[base3 + 0u], u_coords[base3 + 1u], u_coords[base3 + 2u]);

    if (params.op_code == 0u) {
        float3 v = float3(v_coords[base3 + 0u], v_coords[base3 + 1u], v_coords[base3 + 2u]);
        float3 res = poincare_mobius_add(u, v);
        out_coords[base3 + 0u] = res.x;
        out_coords[base3 + 1u] = res.y;
        out_coords[base3 + 2u] = res.z;
    } else if (params.op_code == 1u) {
        float3 v = float3(v_coords[base3 + 0u], v_coords[base3 + 1u], v_coords[base3 + 2u]);
        float d = poincare_distance(u, v);
        out_coords[base3 + 0u] = d;
        out_coords[base3 + 1u] = 0.0;
        out_coords[base3 + 2u] = 0.0;
    } else if (params.op_code == 2u) {
        float3 center = float3(params.sphere_cx, params.sphere_cy, params.sphere_cz);
        float3 res = cga_spherical_inversion(u, center, params.sphere_radius);
        out_coords[base3 + 0u] = res.x;
        out_coords[base3 + 1u] = res.y;
        out_coords[base3 + 2u] = res.z;
    } else if (params.op_code == 3u) {
        float3 res = poincare_to_klein(u);
        out_coords[base3 + 0u] = res.x;
        out_coords[base3 + 1u] = res.y;
        out_coords[base3 + 2u] = res.z;
    } else if (params.op_code == 4u) {
        float3 res = klein_to_poincare(u);
        out_coords[base3 + 0u] = res.x;
        out_coords[base3 + 1u] = res.y;
        out_coords[base3 + 2u] = res.z;
    } else if (params.op_code == 5u) {
        float3 v = float3(v_coords[base3 + 0u], v_coords[base3 + 1u], v_coords[base3 + 2u]);
        float3 res = poincare_einstein_midpoint(u, v);
        out_coords[base3 + 0u] = res.x;
        out_coords[base3 + 1u] = res.y;
        out_coords[base3 + 2u] = res.z;
    }
}

#ifdef TARGET_CUDA
[shader("compute")]
[numthreads(64, 1, 1)]
void versorc_poincare_mobius_batch(
    uint3 tid : SV_DispatchThreadID,
    uniform PoincarePushConstants params,
    StructuredBuffer<float> u_coords,
    StructuredBuffer<float> v_coords,
    RWStructuredBuffer<float> out_coords
) {
    run_poincare_mobius_batch(tid.x, params, u_coords, v_coords, out_coords);
}
#else
[[vk::push_constant]] PoincarePushConstants params;
[[vk::binding(0, 0)]] StructuredBuffer<float> u_coords;
[[vk::binding(1, 0)]] StructuredBuffer<float> v_coords;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> out_coords;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    run_poincare_mobius_batch(tid.x, params, u_coords, v_coords, out_coords);
}
#endif
