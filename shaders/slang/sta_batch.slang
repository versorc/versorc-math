// ============================================================================
// VERSORC SLANG AOT PRIMITIVE: STA_BATCH
// Batch Spacetime Algebra Cl(1, 3) Minkowski Interval & Dirac Bilinear Covariants
// op_code: 0 = interval_sq + causal class on [ct, x, y, z, 0, 0, 0, 0]
//          1 = bilinear_covariants on [s, ex, ey, ez, bx, by, bz, p]
//              -> [sigma, omega, j0, jx, jy, jz, 0, 0]
// License: Apache-2.0
// ============================================================================

struct StaPushConstants {
    uint num_elements;
    uint op_code;
    uint _pad0;
    uint _pad1;
};

void run_sta_batch(
    uint idx,
    StaPushConstants params,
    StructuredBuffer<float> in_buf,
    RWStructuredBuffer<float> out_buf
) {
    if (idx >= params.num_elements) {
        return;
    }

    uint base = idx * 8u;
    float o0 = 0.0, o1 = 0.0, o2 = 0.0, o3 = 0.0;
    float o4 = 0.0, o5 = 0.0, o6 = 0.0, o7 = 0.0;

    if (params.op_code == 0u) {
        float ct = in_buf[base + 0u];
        float x = in_buf[base + 1u];
        float y = in_buf[base + 2u];
        float z = in_buf[base + 3u];
        float s2 = ct * ct - (x * x + y * y + z * z);
        float causal = 0.0;
        if (s2 > 1e-12) {
            causal = 1.0;
        } else if (s2 < -1e-12) {
            causal = -1.0;
        }
        o0 = s2;
        o1 = causal;
    } else if (params.op_code == 1u) {
        float s  = in_buf[base + 0u];
        float ex = in_buf[base + 1u];
        float ey = in_buf[base + 2u];
        float ez = in_buf[base + 3u];
        float bx = in_buf[base + 4u];
        float by = in_buf[base + 5u];
        float bz = in_buf[base + 6u];
        float p  = in_buf[base + 7u];

        float e2 = ex * ex + ey * ey + ez * ez;
        float b2 = bx * bx + by * by + bz * bz;
        o0 = (s * s - p * p) - e2 + b2;
        o1 = 2.0 * (s * p - (ex * bx + ey * by + ez * bz));
        o2 = s * s + p * p + e2 + b2;
        o3 = 2.0 * (s * ex + p * bx + ey * bz - ez * by);
        o4 = 2.0 * (s * ey + p * by + ez * bx - ex * bz);
        o5 = 2.0 * (s * ez + p * bz + ex * by - ey * bx);
    }

    out_buf[base + 0u] = o0;
    out_buf[base + 1u] = o1;
    out_buf[base + 2u] = o2;
    out_buf[base + 3u] = o3;
    out_buf[base + 4u] = o4;
    out_buf[base + 5u] = o5;
    out_buf[base + 6u] = o6;
    out_buf[base + 7u] = o7;
}

#ifdef TARGET_CUDA
[shader("compute")]
[numthreads(64, 1, 1)]
void versorc_sta_batch(
    uint3 tid : SV_DispatchThreadID,
    uniform StaPushConstants params,
    StructuredBuffer<float> in_buf,
    RWStructuredBuffer<float> out_buf
) {
    run_sta_batch(tid.x, params, in_buf, out_buf);
}
#else
[[vk::push_constant]] StaPushConstants params;
[[vk::binding(0, 0)]] StructuredBuffer<float> in_buf;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> out_buf;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    run_sta_batch(tid.x, params, in_buf, out_buf);
}
#endif
