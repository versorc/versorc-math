// ============================================================================
// VERSORC SLANG AOT PRIMITIVE: PGA_TRANSFORM
// 3D Projective Geometric Algebra / Dual Quaternion Rigid Tensor Transformation
// License: Apache-2.0
// ============================================================================

struct PgaPushConstants {
    uint num_points;
    float motor_s;
    float motor_b23;
    float motor_b31;
    float motor_b12;
    float motor_d01;
    float motor_d02;
    float motor_d03;
    float motor_e0123;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

void run_pga_transform(
    uint idx,
    PgaPushConstants pc,
    StructuredBuffer<float4> in_pts,
    RWStructuredBuffer<float4> out_pts
) {
    if (idx >= pc.num_points) {
        return;
    }

    float3 p = in_pts[idx].xyz;

    float qw = pc.motor_s;
    float3 qv = float3(-pc.motor_b23, -pc.motor_b31, -pc.motor_b12);

    float qdw = -pc.motor_e0123;
    float3 qdv = float3(-pc.motor_d01, -pc.motor_d02, -pc.motor_d03);

    float3 t_rot = 2.0 * cross(qv, p);
    float3 p_rot = p + qw * t_rot + cross(qv, t_rot);
    float3 t_trans = 2.0 * (-qdw * qv + qw * qdv - cross(qdv, qv));

    out_pts[idx] = float4(p_rot + t_trans, 1.0);
}

#ifdef TARGET_CUDA
[shader("compute")]
[numthreads(64, 1, 1)]
void versorc_pga_transform(
    uint3 tid : SV_DispatchThreadID,
    uniform PgaPushConstants pc,
    StructuredBuffer<float4> in_pts,
    RWStructuredBuffer<float4> out_pts
) {
    run_pga_transform(tid.x, pc, in_pts, out_pts);
}
#else
[[vk::push_constant]] PgaPushConstants pc;
[[vk::binding(0, 0)]] StructuredBuffer<float4> in_pts;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> out_pts;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    run_pga_transform(tid.x, pc, in_pts, out_pts);
}
#endif
