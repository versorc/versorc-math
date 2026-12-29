// ============================================================================
// VERSORC SLANG AOT PRIMITIVE: MANIFOLD_GRID_BATCH
// NaN-Masked 2D Discrete Differential Geometry & Pullback Metric Conditioning
// op_code: 0 = curvature_kh (in: [rows*cols] scalar field)
//              -> out: [rows*cols*4] [gaussian_k, mean_h, grad_norm, is_interior]
//          1 = pullback_2d (in: [rows*cols*dim] descriptor field)
//              -> out: [rows*cols*4] [g_rr, g_rc, g_cc, area_element]
//          2 = pullback_spectral_2d (in: [rows*cols*dim] descriptor field)
//              -> out: [rows*cols*4] [area_element, lambda_min, lambda_max, cond_g]
// License: Apache-2.0
// ============================================================================

struct ManifoldGridPushConstants {
    uint rows;
    uint cols;
    uint dim;
    uint op_code;
    float dr;
    float dc;
    uint _pad0;
    uint _pad1;
};

float mg_nan() {
    return asfloat(0x7fc00000u);
}

float mg_inf() {
    return asfloat(0x7f800000u);
}

bool mg_scalar_finite(
    int r,
    int c,
    uint rows,
    uint cols,
    StructuredBuffer<float> in_buf,
    out float val
) {
    if (r < 0 || c < 0 || r >= int(rows) || c >= int(cols)) {
        val = 0.0;
        return false;
    }
    float v = in_buf[uint(r) * cols + uint(c)];
    if (!isfinite(v)) {
        val = 0.0;
        return false;
    }
    val = v;
    return true;
}

bool mg_cell_finite(
    int r,
    int c,
    uint rows,
    uint cols,
    uint dim,
    StructuredBuffer<float> in_buf
) {
    if (r < 0 || c < 0 || r >= int(rows) || c >= int(cols)) {
        return false;
    }
    uint base_idx = (uint(r) * cols + uint(c)) * dim;
    for (uint d = 0u; d < dim; ++d) {
        if (!isfinite(in_buf[base_idx + d])) {
            return false;
        }
    }
    return true;
}

void run_manifold_grid_batch(
    uint idx,
    ManifoldGridPushConstants params,
    StructuredBuffer<float> in_buf,
    RWStructuredBuffer<float> out_buf
) {
    uint total = params.rows * params.cols;
    if (idx >= total) {
        return;
    }

    uint out4 = idx * 4u;
    float nan_v = mg_nan();
    int r = int(idx / params.cols);
    int c = int(idx % params.cols);

    if (params.op_code == 0u) {
        float center = 0.0;
        if (!mg_scalar_finite(r, c, params.rows, params.cols, in_buf, center)) {
            out_buf[out4 + 0u] = nan_v;
            out_buf[out4 + 1u] = nan_v;
            out_buf[out4 + 2u] = nan_v;
            out_buf[out4 + 3u] = 0.0;
            return;
        }

        float inv_dr = 1.0 / params.dr;
        float inv_dc = 1.0 / params.dc;
        float inv_dr2 = inv_dr * inv_dr;
        float inv_dc2 = inv_dc * inv_dc;
        float inv_4drdc = 0.25 * inv_dr * inv_dc;

        float rm = 0.0, rp = 0.0, cm = 0.0, cp = 0.0;
        bool has_rm = mg_scalar_finite(r - 1, c, params.rows, params.cols, in_buf, rm);
        bool has_rp = mg_scalar_finite(r + 1, c, params.rows, params.cols, in_buf, rp);
        bool has_cm = mg_scalar_finite(r, c - 1, params.rows, params.cols, in_buf, cm);
        bool has_cp = mg_scalar_finite(r, c + 1, params.rows, params.cols, in_buf, cp);

        float d_r = nan_v;
        float d_rr = nan_v;
        bool central_r = false;
        if (has_rm && has_rp) {
            d_r = 0.5 * (rp - rm) * inv_dr;
            d_rr = (rp - 2.0 * center + rm) * inv_dr2;
            central_r = true;
        } else if (has_rp) {
            d_r = (rp - center) * inv_dr;
        } else if (has_rm) {
            d_r = (center - rm) * inv_dr;
        }

        float d_c = nan_v;
        float d_cc = nan_v;
        bool central_c = false;
        if (has_cm && has_cp) {
            d_c = 0.5 * (cp - cm) * inv_dc;
            d_cc = (cp - 2.0 * center + cm) * inv_dc2;
            central_c = true;
        } else if (has_cp) {
            d_c = (cp - center) * inv_dc;
        } else if (has_cm) {
            d_c = (center - cm) * inv_dc;
        }

        float pp = 0.0, pm = 0.0, mp = 0.0, mm = 0.0;
        bool has_diag =
            mg_scalar_finite(r + 1, c + 1, params.rows, params.cols, in_buf, pp) &&
            mg_scalar_finite(r + 1, c - 1, params.rows, params.cols, in_buf, pm) &&
            mg_scalar_finite(r - 1, c + 1, params.rows, params.cols, in_buf, mp) &&
            mg_scalar_finite(r - 1, c - 1, params.rows, params.cols, in_buf, mm);
        float d_rc = has_diag ? (pp - pm - mp + mm) * inv_4drdc : nan_v;

        float grad_norm = (isfinite(d_r) && isfinite(d_c)) ? sqrt(d_r * d_r + d_c * d_c) : nan_v;
        float gk = nan_v;
        float mh = nan_v;
        if (isfinite(d_r) && isfinite(d_c) && isfinite(d_rr) && isfinite(d_rc) && isfinite(d_cc)) {
            float pr2 = d_r * d_r;
            float pc2 = d_c * d_c;
            float det_i = 1.0 + pr2 + pc2;
            gk = (d_rr * d_cc - d_rc * d_rc) / (det_i * det_i);
            mh = ((1.0 + pr2) * d_cc - 2.0 * d_r * d_c * d_rc + (1.0 + pc2) * d_rr)
                / (2.0 * det_i * sqrt(det_i));
        }

        out_buf[out4 + 0u] = gk;
        out_buf[out4 + 1u] = mh;
        out_buf[out4 + 2u] = grad_norm;
        out_buf[out4 + 3u] = (central_r && central_c) ? 1.0 : 0.0;
        return;
    }

    if (params.op_code == 1u || params.op_code == 2u) {
        if (!mg_cell_finite(r, c, params.rows, params.cols, params.dim, in_buf)) {
            out_buf[out4 + 0u] = nan_v;
            out_buf[out4 + 1u] = nan_v;
            out_buf[out4 + 2u] = nan_v;
            out_buf[out4 + 3u] = nan_v;
            return;
        }

        bool has_rm = mg_cell_finite(r - 1, c, params.rows, params.cols, params.dim, in_buf);
        bool has_rp = mg_cell_finite(r + 1, c, params.rows, params.cols, params.dim, in_buf);
        bool has_cm = mg_cell_finite(r, c - 1, params.rows, params.cols, params.dim, in_buf);
        bool has_cp = mg_cell_finite(r, c + 1, params.rows, params.cols, params.dim, in_buf);

        bool has_r = has_rm || has_rp;
        bool has_c = has_cm || has_cp;
        if (!has_r || !has_c) {
            out_buf[out4 + 0u] = nan_v;
            out_buf[out4 + 1u] = nan_v;
            out_buf[out4 + 2u] = nan_v;
            out_buf[out4 + 3u] = nan_v;
            return;
        }

        float inv_dr = 1.0 / params.dr;
        float inv_dc = 1.0 / params.dc;
        uint d_n = params.dim;
        uint b_c  = idx * d_n;
        uint b_rm = (uint(max(r - 1, 0)) * params.cols + uint(c)) * d_n;
        uint b_rp = (uint(min(r + 1, int(params.rows) - 1)) * params.cols + uint(c)) * d_n;
        uint b_cm = (uint(r) * params.cols + uint(max(c - 1, 0))) * d_n;
        uint b_cp = (uint(r) * params.cols + uint(min(c + 1, int(params.cols) - 1))) * d_n;

        float grr = 0.0;
        float grc = 0.0;
        float gcc = 0.0;
        for (uint d = 0u; d < d_n; ++d) {
            float cv = in_buf[b_c + d];
            float dxr = 0.0;
            if (has_rm && has_rp) {
                dxr = 0.5 * (in_buf[b_rp + d] - in_buf[b_rm + d]) * inv_dr;
            } else if (has_rp) {
                dxr = (in_buf[b_rp + d] - cv) * inv_dr;
            } else {
                dxr = (cv - in_buf[b_rm + d]) * inv_dr;
            }

            float dxc = 0.0;
            if (has_cm && has_cp) {
                dxc = 0.5 * (in_buf[b_cp + d] - in_buf[b_cm + d]) * inv_dc;
            } else if (has_cp) {
                dxc = (in_buf[b_cp + d] - cv) * inv_dc;
            } else {
                dxc = (cv - in_buf[b_cm + d]) * inv_dc;
            }

            grr += dxr * dxr;
            grc += dxr * dxc;
            gcc += dxc * dxc;
        }

        float area = sqrt(max(grr * gcc - grc * grc, 0.0));
        if (params.op_code == 1u) {
            out_buf[out4 + 0u] = grr;
            out_buf[out4 + 1u] = grc;
            out_buf[out4 + 2u] = gcc;
            out_buf[out4 + 3u] = area;
        } else {
            float half_tr = 0.5 * (grr + gcc);
            float half_diff = 0.5 * (grr - gcc);
            float scale = max(abs(half_diff), abs(grc));
            float rad = 0.0;
            if (scale > 0.0) {
                float u = half_diff / scale;
                float v = grc / scale;
                rad = scale * sqrt(u * u + v * v);
            }
            float lmax = max(half_tr + rad, 0.0);
            float lmin = max(half_tr - rad, 0.0);
            float cond = nan_v;
            if (lmax > 0.0) {
                cond = (lmin <= 1e-6 * lmax) ? mg_inf() : (lmax / lmin);
            }
            out_buf[out4 + 0u] = area;
            out_buf[out4 + 1u] = lmin;
            out_buf[out4 + 2u] = lmax;
            out_buf[out4 + 3u] = cond;
        }
    }
}

#ifdef TARGET_CUDA
[shader("compute")]
[numthreads(64, 1, 1)]
void versorc_manifold_grid_batch(
    uint3 tid : SV_DispatchThreadID,
    uniform ManifoldGridPushConstants params,
    StructuredBuffer<float> in_buf,
    RWStructuredBuffer<float> out_buf
) {
    run_manifold_grid_batch(tid.x, params, in_buf, out_buf);
}
#else
[[vk::push_constant]] ManifoldGridPushConstants params;
[[vk::binding(0, 0)]] StructuredBuffer<float> in_buf;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> out_buf;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    run_manifold_grid_batch(tid.x, params, in_buf, out_buf);
}
#endif
