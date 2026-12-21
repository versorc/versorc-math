// ============================================================================
// VERSORC SLANG AOT PRIMITIVE: CGA_TRANSFORM
// 3D Conformal Geometric Algebra Spherical Inversion & Conformal Versors
// License: Apache-2.0
// ============================================================================

struct CgaPushConstants {
    uint num_points;
    uint op_type; // 0: Spherical Inversion, 1: Dilation, 2: Translation
    float sphere_cx;
    float sphere_cy;
    float sphere_cz;
    float sphere_radius;
    float param_lambda; // Dilation factor or translation dx
    float param_dy;
    float param_dz;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

void run_cga_transform(
    uint idx,
    CgaPushConstants pc,
    StructuredBuffer<float4> in_pts,
    RWStructuredBuffer<float4> out_pts
) {
    if (idx >= pc.num_points) {
        return;
    }

    float3 p = in_pts[idx].xyz;
    float3 center = float3(pc.sphere_cx, pc.sphere_cy, pc.sphere_cz);

    if (pc.op_type == 0u) {
        float3 d = p - center;
        float dist_sq = dot(d, d);
        float r_sq = pc.sphere_radius * pc.sphere_radius;
        if (dist_sq > 1e-12) {
            float3 p_inv = center + (r_sq / dist_sq) * d;
            out_pts[idx] = float4(p_inv, 1.0);
        } else {
            out_pts[idx] = float4(center, 0.0);
        }
    } else if (pc.op_type == 1u) {
        out_pts[idx] = float4(p * pc.param_lambda, 1.0);
    } else {
        float3 shift = float3(pc.param_lambda, pc.param_dy, pc.param_dz);
        out_pts[idx] = float4(p + shift, 1.0);
    }
}

#ifdef TARGET_CUDA
[shader("compute")]
[numthreads(64, 1, 1)]
void versorc_cga_transform(
    uint3 tid : SV_DispatchThreadID,
    uniform CgaPushConstants pc,
    StructuredBuffer<float4> in_pts,
    RWStructuredBuffer<float4> out_pts
) {
    run_cga_transform(tid.x, pc, in_pts, out_pts);
}
#else
[[vk::push_constant]] CgaPushConstants pc;
[[vk::binding(0, 0)]] StructuredBuffer<float4> in_pts;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> out_pts;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    run_cga_transform(tid.x, pc, in_pts, out_pts);
}
#endif
