// ============================================================================
// VERSORC SLANG AOT PRIMITIVE: GA_CL3_BATCH
// Batch Cl(3, 0) Multivector Operators (0..=12)
// License: Apache-2.0
// ============================================================================

import versorc_ga;

struct BatchPushConstants {
    uint num_elements;
    uint op_code;
    uint _pad0;
    uint _pad1;
};

void run_ga_cl3_batch(
    uint idx,
    BatchPushConstants params,
    StructuredBuffer<float> a_coords,
    StructuredBuffer<float> b_coords,
    RWStructuredBuffer<float> c_coords
) {
    if (idx >= params.num_elements) {
        return;
    }

    uint base = idx * 8u;
    Cl3MV a;
    [ForceUnroll]
    for (int i = 0; i < 8; ++i) {
        a.c[i] = a_coords[base + uint(i)];
    }

    Cl3MV b;
    [ForceUnroll]
    for (int i = 0; i < 8; ++i) {
        b.c[i] = b_coords[base + uint(i)];
    }

    Cl3MV result;
    switch (params.op_code) {
        case 0u:
            result = cl3_geometric_product(a, b);
            break;
        case 1u:
            result = cl3_wedge(a, b);
            break;
        case 2u:
            result = cl3_left_contraction(a, b);
            break;
        case 3u:
            result = cl3_hestenes_inner(a, b);
            break;
        case 4u:
            result = cl3_regressive_meet(a, b);
            break;
        case 5u:
            result = cl3_commutator(a, b);
            break;
        case 6u:
            result = cl3_anticommutator(a, b);
            break;
        case 7u:
            result = cl3_sandwich(a, b);
            break;
        case 8u:
            result = cl3_hodge_dual(a);
            break;
        case 9u:
            result = cl3_reverse(a);
            break;
        case 10u:
            result = cl3_involution(a);
            break;
        case 11u:
            result = cl3_conjugation(a);
            break;
        case 12u:
            result = cl3_undual(a);
            break;
        default:
            result = cl3_zero();
            break;
    }

    [ForceUnroll]
    for (int i = 0; i < 8; ++i) {
        c_coords[base + uint(i)] = result.c[i];
    }
}

#ifdef TARGET_CUDA
[shader("compute")]
[numthreads(64, 1, 1)]
void versorc_ga_cl3_batch(
    uint3 tid : SV_DispatchThreadID,
    uniform BatchPushConstants params,
    StructuredBuffer<float> a_coords,
    StructuredBuffer<float> b_coords,
    RWStructuredBuffer<float> c_coords
) {
    run_ga_cl3_batch(tid.x, params, a_coords, b_coords, c_coords);
}
#else
[[vk::push_constant]] BatchPushConstants params;
[[vk::binding(0, 0)]] StructuredBuffer<float> a_coords;
[[vk::binding(1, 0)]] StructuredBuffer<float> b_coords;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> c_coords;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    run_ga_cl3_batch(tid.x, params, a_coords, b_coords, c_coords);
}
#endif
