// ============================================================================
// VERSORC SLANG AOT PRIMITIVE: QUAT_BATCH
// Batch Quaternion Rotate/Multiply & Dual Quaternion Rigid Point Transform
// op_code: 0 = rotate vec3 by quat, 1 = quat mul, 2 = dual_quat transform point
// License: Apache-2.0
// ============================================================================

struct QuatPushConstants {
    uint num_elements;
    uint op_code;
    uint _pad0;
    uint _pad1;
};

float4 quat_mul(float4 a, float4 b) {
    return float4(
        a.x * b.x - a.y * b.y - a.z * b.z - a.w * b.w,
        a.x * b.y + a.y * b.x + a.z * b.w - a.w * b.z,
        a.x * b.z - a.y * b.w + a.z * b.x + a.w * b.y,
        a.x * b.w + a.y * b.z - a.z * b.y + a.w * b.x
    );
}

float3 quat_rotate(float4 q, float3 v) {
    float3 qv = float3(q.y, q.z, q.w);
    float3 t = 2.0 * cross(qv, v);
    return v + q.x * t + cross(qv, t);
}

void run_quat_batch(
    uint idx,
    QuatPushConstants params,
    StructuredBuffer<float> a_buf,
    StructuredBuffer<float> b_buf,
    RWStructuredBuffer<float> out_buf
) {
    if (idx >= params.num_elements) {
        return;
    }

    uint b4 = idx * 4u;
    float4 a = float4(a_buf[b4 + 0u], a_buf[b4 + 1u], a_buf[b4 + 2u], a_buf[b4 + 3u]);
    float4 res = float4(0.0, 0.0, 0.0, 0.0);

    if (params.op_code == 0u) {
        float4 q = float4(b_buf[b4 + 0u], b_buf[b4 + 1u], b_buf[b4 + 2u], b_buf[b4 + 3u]);
        float3 r = quat_rotate(q, a.xyz);
        res = float4(r.x, r.y, r.z, 0.0);
    } else if (params.op_code == 1u) {
        float4 q = float4(b_buf[b4 + 0u], b_buf[b4 + 1u], b_buf[b4 + 2u], b_buf[b4 + 3u]);
        res = quat_mul(a, q);
    } else if (params.op_code == 2u) {
        uint b8 = idx * 8u;
        float4 qr = float4(b_buf[b8 + 0u], b_buf[b8 + 1u], b_buf[b8 + 2u], b_buf[b8 + 3u]);
        float4 qd = float4(b_buf[b8 + 4u], b_buf[b8 + 5u], b_buf[b8 + 6u], b_buf[b8 + 7u]);
        float rn = sqrt(dot(qr, qr));
        if (rn > 1e-12) {
            float inv = 1.0 / rn;
            qr = qr * inv;
            qd = qd * inv;
        }
        float4 qr_conj = float4(qr.x, -qr.y, -qr.z, -qr.w);
        float4 t_quat = quat_mul(qd, qr_conj) * 2.0;
        float3 r = quat_rotate(qr, a.xyz) + float3(t_quat.y, t_quat.z, t_quat.w);
        res = float4(r.x, r.y, r.z, 0.0);
    }

    out_buf[b4 + 0u] = res.x;
    out_buf[b4 + 1u] = res.y;
    out_buf[b4 + 2u] = res.z;
    out_buf[b4 + 3u] = res.w;
}

#ifdef TARGET_CUDA
[shader("compute")]
[numthreads(64, 1, 1)]
void versorc_quat_batch(
    uint3 tid : SV_DispatchThreadID,
    uniform QuatPushConstants params,
    StructuredBuffer<float> a_buf,
    StructuredBuffer<float> b_buf,
    RWStructuredBuffer<float> out_buf
) {
    run_quat_batch(tid.x, params, a_buf, b_buf, out_buf);
}
#else
[[vk::push_constant]] QuatPushConstants params;
[[vk::binding(0, 0)]] StructuredBuffer<float> a_buf;
[[vk::binding(1, 0)]] StructuredBuffer<float> b_buf;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> out_buf;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    run_quat_batch(tid.x, params, a_buf, b_buf, out_buf);
}
#endif
