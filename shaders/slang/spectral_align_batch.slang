// ============================================================================
// VERSORC SLANG AOT PRIMITIVE: SPECTRAL_ALIGN_BATCH
// Deployable Spectral Fields F_theta(u, alpha), Procrustes Apply & Isometry Partials
// op_code: 0 = walsh_deploy
//              n_a=rows, n_b=dim, param0=k, param1=block_size, alpha, interp_mode (0|1), flags (bit0=signs)
//              a_buf: [indices(k) as float, coeffs_a(rows*k)]
//              b_buf: [coeffs_b(rows*k), optional signs(dim)]
//              out_buf: [rows * dim]
//          1 = dct2_deploy
//              n_a=rows, n_b=cols, param0=modes_r, param1=modes_c, alpha, interp_mode (0|1)
//              a_buf: [coeffs_a(modes_r*modes_c)]
//              b_buf: [coeffs_b(modes_r*modes_c)]
//              out_buf: [rows * cols]
//          2 = procrustes_apply
//              n_a=n_samples, n_b=dim_a, param0=dim_b
//              a_buf: [Z_A(n_samples*dim_a)]
//              b_buf: [R(dim_a*dim_b)]
//              out_buf: [n_samples * dim_b]
//          3 = isometry_partials
//              n_a=len
//              a_buf: [D_orig(len)]
//              b_buf: [D_desp(len)]
//              out_buf: [num_groups * 2]  (pairs: sum_diff_sq, sum_ref_sq per 64-lane group)
// License: Apache-2.0
// ============================================================================

struct SpectralAlignPushConstants {
    uint n_a;
    uint n_b;
    uint param0;
    uint param1;
    float alpha;
    uint op_code;
    uint interp_mode;
    uint flags;
};

static const float SL_PI = 3.14159265358979323846;

groupshared float s_diff[64];
groupshared float s_ref[64];

struct InterpWeights {
    float wa;
    float wb;
    uint linear_mode;
};

InterpWeights compute_interp_weights(
    float alpha,
    uint interp_mode,
    float na_sq,
    float nb_sq,
    float dot_ab
) {
    InterpWeights w;
    w.wa = 1.0 - alpha;
    w.wb = alpha;
    w.linear_mode = 1u;

    if (interp_mode == 0u || alpha <= 0.0 || alpha >= 1.0) {
        if (alpha <= 0.0) {
            w.wa = 1.0;
            w.wb = 0.0;
        } else if (alpha >= 1.0) {
            w.wa = 0.0;
            w.wb = 1.0;
        }
        return w;
    }

    if (na_sq <= 0.0 || nb_sq <= 0.0) {
        return w;
    }

    float na = sqrt(na_sq);
    float nb = sqrt(nb_sq);
    float r_interp = exp((1.0 - alpha) * log(na) + alpha * log(nb));
    float cos_t = clamp(dot_ab / (na * nb), -1.0, 1.0);
    float theta = acos(cos_t);

    if (theta < 1e-4) {
        // Near-collinear directions: linear chord scaled onto geometric-mean norm
        float va = (1.0 - alpha) / na;
        float vb = alpha / nb;
        float n_mix = sqrt(max(va * va * na_sq + vb * vb * nb_sq + 2.0 * va * vb * dot_ab, 1e-30));
        float scale = r_interp / n_mix;
        w.wa = va * scale;
        w.wb = vb * scale;
        w.linear_mode = 0u;
    } else if (cos_t < -0.99) {
        return w;
    } else {
        float sin_t = sin(theta);
        w.wa = r_interp * (sin((1.0 - alpha) * theta) / sin_t) / na;
        w.wb = r_interp * (sin(alpha * theta) / sin_t) / nb;
        w.linear_mode = 0u;
    }
    return w;
}

void run_spectral_align_batch(
    uint idx,
    uint ltid,
    uint gid,
    SpectralAlignPushConstants params,
    StructuredBuffer<float> a_buf,
    StructuredBuffer<float> b_buf,
    RWStructuredBuffer<float> out_buf
) {
    if (params.op_code == 3u) {
        float d2 = 0.0;
        float r2 = 0.0;
        if (idx < params.n_a) {
            float orig = a_buf[idx];
            float desp = b_buf[idx];
            float diff = orig - desp;
            d2 = diff * diff;
            r2 = orig * orig;
        }
        s_diff[ltid] = d2;
        s_ref[ltid] = r2;
        GroupMemoryBarrierWithGroupSync();

        for (uint stride = 32u; stride > 0u; stride >>= 1u) {
            if (ltid < stride) {
                s_diff[ltid] += s_diff[ltid + stride];
                s_ref[ltid] += s_ref[ltid + stride];
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (ltid == 0u) {
            out_buf[gid * 2u + 0u] = s_diff[0];
            out_buf[gid * 2u + 1u] = s_ref[0];
        }
        return;
    }

    if (params.op_code == 0u) {
        uint rows = params.n_a;
        uint dim = params.n_b;
        uint k = params.param0;
        uint block_size = params.param1;
        uint total = rows * dim;
        if (idx >= total || block_size == 0u || k == 0u) {
            return;
        }
        uint r = idx / dim;
        uint c = idx % dim;
        uint blk = c / block_size;
        uint local_c = c % block_size;
        uint ca_base = k + r * k;
        uint cb_base = r * k;

        float wa = 1.0 - params.alpha;
        float wb = params.alpha;
        if (params.interp_mode == 1u && params.alpha > 0.0 && params.alpha < 1.0) {
            float na_sq = 0.0;
            float nb_sq = 0.0;
            float dot_ab = 0.0;
            for (uint m = 0u; m < k; ++m) {
                float av = a_buf[ca_base + m];
                float bv = b_buf[cb_base + m];
                na_sq += av * av;
                nb_sq += bv * bv;
                dot_ab += av * bv;
            }
            InterpWeights w = compute_interp_weights(params.alpha, 1u, na_sq, nb_sq, dot_ab);
            wa = w.wa;
            wb = w.wb;
        } else if (params.alpha <= 0.0) {
            wa = 1.0;
            wb = 0.0;
        } else if (params.alpha >= 1.0) {
            wa = 0.0;
            wb = 1.0;
        }

        float acc = 0.0;
        for (uint m = 0u; m < k; ++m) {
            uint mode_idx = uint(a_buf[m] + 0.5);
            if ((mode_idx / block_size) != blk) {
                continue;
            }
            uint local_idx = mode_idx % block_size;
            uint parity = countbits(local_c & local_idx) & 1u;
            float h = (parity == 0u) ? 1.0 : -1.0;
            float coeff = wa * a_buf[ca_base + m] + wb * b_buf[cb_base + m];
            acc += coeff * h;
        }
        float scale = rsqrt(float(block_size));
        float sign = ((params.flags & 1u) != 0u) ? b_buf[rows * k + c] : 1.0;
        out_buf[idx] = acc * scale * sign;
    } else if (params.op_code == 1u) {
        uint rows = params.n_a;
        uint cols = params.n_b;
        uint modes_r = params.param0;
        uint modes_c = params.param1;
        uint total = rows * cols;
        if (idx >= total || modes_r == 0u || modes_c == 0u) {
            return;
        }
        uint r = idx / cols;
        uint c = idx % cols;
        uint num_modes = modes_r * modes_c;

        float wa = 1.0 - params.alpha;
        float wb = params.alpha;
        if (params.interp_mode == 1u && params.alpha > 0.0 && params.alpha < 1.0) {
            float na_sq = 0.0;
            float nb_sq = 0.0;
            float dot_ab = 0.0;
            for (uint t = 0u; t < num_modes; ++t) {
                float av = a_buf[t];
                float bv = b_buf[t];
                na_sq += av * av;
                nb_sq += bv * bv;
                dot_ab += av * bv;
            }
            InterpWeights w = compute_interp_weights(params.alpha, 1u, na_sq, nb_sq, dot_ab);
            wa = w.wa;
            wb = w.wb;
        } else if (params.alpha <= 0.0) {
            wa = 1.0;
            wb = 0.0;
        } else if (params.alpha >= 1.0) {
            wa = 0.0;
            wb = 1.0;
        }

        float nr0 = rsqrt(float(rows));
        float nrk = sqrt(2.0 / float(rows));
        float nc0 = rsqrt(float(cols));
        float nck = sqrt(2.0 / float(cols));
        float pir = (SL_PI / float(rows)) * (float(r) + 0.5);
        float pic = (SL_PI / float(cols)) * (float(c) + 0.5);

        float acc = 0.0;
        for (uint m = 0u; m < modes_r; ++m) {
            float br = ((m == 0u) ? nr0 : nrk) * cos(pir * float(m));
            float inner = 0.0;
            uint row_off = m * modes_c;
            for (uint n = 0u; n < modes_c; ++n) {
                float bc = ((n == 0u) ? nc0 : nck) * cos(pic * float(n));
                float coeff = wa * a_buf[row_off + n] + wb * b_buf[row_off + n];
                inner += coeff * bc;
            }
            acc += br * inner;
        }
        out_buf[idx] = acc;
    } else if (params.op_code == 2u) {
        uint n_samples = params.n_a;
        uint dim_a = params.n_b;
        uint dim_b = params.param0;
        uint total = n_samples * dim_b;
        if (idx >= total) {
            return;
        }
        uint row = idx / dim_b;
        uint col = idx % dim_b;
        uint a_base = row * dim_a;
        float acc = 0.0;
        for (uint k = 0u; k < dim_a; ++k) {
            acc += a_buf[a_base + k] * b_buf[k * dim_b + col];
        }
        out_buf[idx] = acc;
    }
}

#ifdef TARGET_CUDA
[shader("compute")]
[numthreads(64, 1, 1)]
void versorc_spectral_align_batch(
    uint3 tid : SV_DispatchThreadID,
    uint3 ltid : SV_GroupThreadID,
    uint3 gid : SV_GroupID,
    uniform SpectralAlignPushConstants params,
    StructuredBuffer<float> a_buf,
    StructuredBuffer<float> b_buf,
    RWStructuredBuffer<float> out_buf
) {
    run_spectral_align_batch(tid.x, ltid.x, gid.x, params, a_buf, b_buf, out_buf);
}
#else
[[vk::push_constant]] SpectralAlignPushConstants params;
[[vk::binding(0, 0)]] StructuredBuffer<float> a_buf;
[[vk::binding(1, 0)]] StructuredBuffer<float> b_buf;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> out_buf;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 ltid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    run_spectral_align_batch(tid.x, ltid.x, gid.x, params, a_buf, b_buf, out_buf);
}
#endif
