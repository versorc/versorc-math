// ============================================================================
// VERSORC SLANG AOT PRIMITIVE: QUANT_LATTICE_BATCH
// Batch Conway-Sloane E8/D8 Lattice Projections & 8-pt Fast Walsh-Hadamard
// op_code: 0 = project_to_e8, 1 = project_to_d8, 2 = fwht8
// License: Apache-2.0
// ============================================================================

struct QuantLatticePushConstants {
    uint num_elements;
    uint op_code;
    uint _pad0;
    uint _pad1;
};

float round_half_away(float v) {
    return (v >= 0.0) ? floor(v + 0.5) : ceil(v - 0.5);
}

void project_d8_vec(float x[8], out float out_d[8]) {
    int f[8];
    float errs[8];
    int sum_f = 0;

    [ForceUnroll]
    for (int i = 0; i < 8; ++i) {
        float rf = round_half_away(x[i]);
        f[i] = int(rf);
        errs[i] = abs(x[i] - rf);
        sum_f += f[i];
    }

    if ((sum_f & 1) != 0) {
        int max_idx = 0;
        float max_err = errs[0];
        [ForceUnroll]
        for (int i = 1; i < 8; ++i) {
            if (errs[i] > max_err) {
                max_err = errs[i];
                max_idx = i;
            }
        }
        float fm = float(f[max_idx]);
        if (x[max_idx] >= fm) {
            f[max_idx] += 1;
        } else {
            f[max_idx] -= 1;
        }
    }

    [ForceUnroll]
    for (int i = 0; i < 8; ++i) {
        out_d[i] = float(f[i]);
    }
}

void run_quant_lattice_batch(
    uint idx,
    QuantLatticePushConstants params,
    StructuredBuffer<float> in_buf,
    RWStructuredBuffer<float> out_buf
) {
    if (idx >= params.num_elements) {
        return;
    }

    uint base = idx * 8u;
    float x[8];
    [ForceUnroll]
    for (int i = 0; i < 8; ++i) {
        x[i] = in_buf[base + uint(i)];
    }

    float res[8];
    if (params.op_code == 0u) {
        float p1[8];
        float shifted[8];
        float p2[8];
        project_d8_vec(x, p1);
        [ForceUnroll]
        for (int i = 0; i < 8; ++i) {
            shifted[i] = x[i] - 0.5;
        }
        project_d8_vec(shifted, p2);
        float d1 = 0.0;
        float d2 = 0.0;
        [ForceUnroll]
        for (int i = 0; i < 8; ++i) {
            p2[i] = p2[i] + 0.5;
            float e1 = x[i] - p1[i];
            float e2 = x[i] - p2[i];
            d1 += e1 * e1;
            d2 += e2 * e2;
        }
        [ForceUnroll]
        for (int i = 0; i < 8; ++i) {
            res[i] = (d1 <= d2) ? p1[i] : p2[i];
        }
    } else if (params.op_code == 1u) {
        project_d8_vec(x, res);
    } else if (params.op_code == 2u) {
        // Unnormalized 8-pt FWHT matching DyadicWalshVersor::fwht_scalar (h = 1, 2, 4)
        float t[8];
        t[0] = x[0] + x[1]; t[1] = x[0] - x[1];
        t[2] = x[2] + x[3]; t[3] = x[2] - x[3];
        t[4] = x[4] + x[5]; t[5] = x[4] - x[5];
        t[6] = x[6] + x[7]; t[7] = x[6] - x[7];

        float u[8];
        u[0] = t[0] + t[2]; u[2] = t[0] - t[2];
        u[1] = t[1] + t[3]; u[3] = t[1] - t[3];
        u[4] = t[4] + t[6]; u[6] = t[4] - t[6];
        u[5] = t[5] + t[7]; u[7] = t[5] - t[7];

        res[0] = u[0] + u[4]; res[4] = u[0] - u[4];
        res[1] = u[1] + u[5]; res[5] = u[1] - u[5];
        res[2] = u[2] + u[6]; res[6] = u[2] - u[6];
        res[3] = u[3] + u[7]; res[7] = u[3] - u[7];
    } else {
        [ForceUnroll]
        for (int i = 0; i < 8; ++i) {
            res[i] = 0.0;
        }
    }

    [ForceUnroll]
    for (int i = 0; i < 8; ++i) {
        out_buf[base + uint(i)] = res[i];
    }
}

#ifdef TARGET_CUDA
[shader("compute")]
[numthreads(64, 1, 1)]
void versorc_quant_lattice_batch(
    uint3 tid : SV_DispatchThreadID,
    uniform QuantLatticePushConstants params,
    StructuredBuffer<float> in_buf,
    RWStructuredBuffer<float> out_buf
) {
    run_quant_lattice_batch(tid.x, params, in_buf, out_buf);
}
#else
[[vk::push_constant]] QuantLatticePushConstants params;
[[vk::binding(0, 0)]] StructuredBuffer<float> in_buf;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> out_buf;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    run_quant_lattice_batch(tid.x, params, in_buf, out_buf);
}
#endif
