// ============================================================================
// VERSORC SLANG AOT PRIMITIVE: STAT_LATENT_BATCH
// Batch Statistical Manifold Fisher-Rao Distances & Pairwise Euclidean Matrix
// op_code: 0 = fisher_rao_gaussian_pair
//              a: [n_a * 2] (mu1, sigma1), b: [n_a * 2] (mu2, sigma2) -> out: [n_a]
//          1 = fisher_rao_cauchy_pair
//              a: [n_a * 2] (loc1, scale1), b: [n_a * 2] (loc2, scale2) -> out: [n_a]
//          2 = pairwise_euclidean_dist
//              a: [n_a * dim], b: [n_b * dim] -> out: [n_a * n_b]
// License: Apache-2.0
// ============================================================================

import versorc_ga;

struct StatLatentPushConstants {
    uint n_a;
    uint n_b;
    uint dim;
    uint op_code;
};

float sl_nan() {
    return asfloat(0x7fc00000u);
}

void run_stat_latent_batch(
    uint idx,
    StatLatentPushConstants params,
    StructuredBuffer<float> a_buf,
    StructuredBuffer<float> b_buf,
    RWStructuredBuffer<float> out_buf
) {
    if (params.op_code == 0u) {
        if (idx >= params.n_a) {
            return;
        }
        uint p = idx * 2u;
        float mu1 = a_buf[p + 0u];
        float s1  = a_buf[p + 1u];
        float mu2 = b_buf[p + 0u];
        float s2  = b_buf[p + 1u];
        if (!isfinite(mu1) || !isfinite(s1) || !isfinite(mu2) || !isfinite(s2) || s1 <= 0.0 || s2 <= 0.0) {
            out_buf[idx] = sl_nan();
            return;
        }
        float dm = mu1 - mu2;
        float ds = s1 - s2;
        float arg = sqrt((dm * dm + 2.0 * ds * ds) / (8.0 * s1 * s2));
        // safe_two_asinh returns 2 * asinh(arg); multiply by sqrt(2) -> 2*sqrt(2)*asinh(arg)
        out_buf[idx] = 1.4142135623730951 * safe_two_asinh(arg);
    } else if (params.op_code == 1u) {
        if (idx >= params.n_a) {
            return;
        }
        uint p = idx * 2u;
        float l1 = a_buf[p + 0u];
        float s1 = a_buf[p + 1u];
        float l2 = b_buf[p + 0u];
        float s2 = b_buf[p + 1u];
        if (!isfinite(l1) || !isfinite(s1) || !isfinite(l2) || !isfinite(s2) || s1 <= 0.0 || s2 <= 0.0) {
            out_buf[idx] = sl_nan();
            return;
        }
        float dl = l1 - l2;
        float ds = s1 - s2;
        float arg = sqrt((dl * dl + ds * ds) / (4.0 * s1 * s2));
        // safe_two_asinh returns 2 * asinh(arg); multiply by 1/sqrt(2) -> sqrt(2)*asinh(arg)
        out_buf[idx] = 0.7071067811865476 * safe_two_asinh(arg);
    } else if (params.op_code == 2u) {
        uint total = params.n_a * params.n_b;
        if (idx >= total) {
            return;
        }
        uint i = idx / params.n_b;
        uint j = idx % params.n_b;
        uint ba = i * params.dim;
        uint bb = j * params.dim;
        float sum_sq = 0.0;
        for (uint d = 0u; d < params.dim; ++d) {
            float diff = a_buf[ba + d] - b_buf[bb + d];
            sum_sq += diff * diff;
        }
        out_buf[idx] = sqrt(sum_sq);
    }
}

#ifdef TARGET_CUDA
[shader("compute")]
[numthreads(64, 1, 1)]
void versorc_stat_latent_batch(
    uint3 tid : SV_DispatchThreadID,
    uniform StatLatentPushConstants params,
    StructuredBuffer<float> a_buf,
    StructuredBuffer<float> b_buf,
    RWStructuredBuffer<float> out_buf
) {
    run_stat_latent_batch(tid.x, params, a_buf, b_buf, out_buf);
}
#else
[[vk::push_constant]] StatLatentPushConstants params;
[[vk::binding(0, 0)]] StructuredBuffer<float> a_buf;
[[vk::binding(1, 0)]] StructuredBuffer<float> b_buf;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> out_buf;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    run_stat_latent_batch(tid.x, params, a_buf, b_buf, out_buf);
}
#endif
