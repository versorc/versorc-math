module versorc_ga;

// ============================================================================
// VERSORC-MATH: UNIFIED GEOMETRIC ALGEBRA SHADER LIBRARY (SLANG AOT)
// License: Apache-2.0
// Targets: Vulkan SPIR-V 1.3 (.spv) & CUDA PTX (.ptx)
// ============================================================================

public struct Cl3MV {
    public float c[8];
};

public Cl3MV cl3_zero() {
    Cl3MV res;
    [ForceUnroll]
    for (int i = 0; i < 8; ++i) {
        res.c[i] = 0.0;
    }
    return res;
}

public Cl3MV cl3_scalar(float s) {
    Cl3MV res = cl3_zero();
    res.c[0] = s;
    return res;
}

public Cl3MV cl3_vector(float x, float y, float z) {
    Cl3MV res = cl3_zero();
    res.c[1] = x;
    res.c[2] = y;
    res.c[4] = z;
    return res;
}

public Cl3MV cl3_add(Cl3MV a, Cl3MV b) {
    Cl3MV res;
    [ForceUnroll]
    for (int i = 0; i < 8; ++i) {
        res.c[i] = a.c[i] + b.c[i];
    }
    return res;
}

public Cl3MV cl3_sub(Cl3MV a, Cl3MV b) {
    Cl3MV res;
    [ForceUnroll]
    for (int i = 0; i < 8; ++i) {
        res.c[i] = a.c[i] - b.c[i];
    }
    return res;
}

public Cl3MV cl3_scale(Cl3MV a, float s) {
    Cl3MV res;
    [ForceUnroll]
    for (int i = 0; i < 8; ++i) {
        res.c[i] = a.c[i] * s;
    }
    return res;
}

// Geometric Product (A B) in Cl(3, 0)
public Cl3MV cl3_geometric_product(Cl3MV a, Cl3MV b) {
    Cl3MV res;
    res.c[0] = a.c[0] * b.c[0] + a.c[1] * b.c[1] + a.c[2] * b.c[2] - a.c[3] * b.c[3] + a.c[4] * b.c[4] - a.c[5] * b.c[5] - a.c[6] * b.c[6] - a.c[7] * b.c[7];
    res.c[1] = a.c[0] * b.c[1] + a.c[1] * b.c[0] - a.c[2] * b.c[3] + a.c[3] * b.c[2] - a.c[4] * b.c[5] + a.c[5] * b.c[4] - a.c[6] * b.c[7] - a.c[7] * b.c[6];
    res.c[2] = a.c[0] * b.c[2] + a.c[1] * b.c[3] + a.c[2] * b.c[0] - a.c[3] * b.c[1] - a.c[4] * b.c[6] + a.c[5] * b.c[7] + a.c[6] * b.c[4] + a.c[7] * b.c[5];
    res.c[3] = a.c[0] * b.c[3] + a.c[1] * b.c[2] - a.c[2] * b.c[1] + a.c[3] * b.c[0] + a.c[4] * b.c[7] - a.c[5] * b.c[6] + a.c[6] * b.c[5] + a.c[7] * b.c[4];
    res.c[4] = a.c[0] * b.c[4] + a.c[1] * b.c[5] + a.c[2] * b.c[6] - a.c[3] * b.c[7] + a.c[4] * b.c[0] - a.c[5] * b.c[1] - a.c[6] * b.c[2] - a.c[7] * b.c[3];
    res.c[5] = a.c[0] * b.c[5] + a.c[1] * b.c[4] - a.c[2] * b.c[7] + a.c[3] * b.c[6] - a.c[4] * b.c[1] + a.c[5] * b.c[0] - a.c[6] * b.c[3] - a.c[7] * b.c[2];
    res.c[6] = a.c[0] * b.c[6] + a.c[1] * b.c[7] + a.c[2] * b.c[4] - a.c[3] * b.c[5] - a.c[4] * b.c[2] + a.c[5] * b.c[3] + a.c[6] * b.c[0] + a.c[7] * b.c[1];
    res.c[7] = a.c[0] * b.c[7] + a.c[1] * b.c[6] - a.c[2] * b.c[5] + a.c[3] * b.c[4] + a.c[4] * b.c[3] - a.c[5] * b.c[2] + a.c[6] * b.c[1] + a.c[7] * b.c[0];
    return res;
}

// Outer / Wedge Product (A ^ B)
public Cl3MV cl3_wedge(Cl3MV a, Cl3MV b) {
    Cl3MV res;
    res.c[0] = a.c[0] * b.c[0];
    res.c[1] = a.c[0] * b.c[1] + a.c[1] * b.c[0];
    res.c[2] = a.c[0] * b.c[2] + a.c[2] * b.c[0];
    res.c[3] = a.c[0] * b.c[3] + a.c[1] * b.c[2] - a.c[2] * b.c[1] + a.c[3] * b.c[0];
    res.c[4] = a.c[0] * b.c[4] + a.c[4] * b.c[0];
    res.c[5] = a.c[0] * b.c[5] + a.c[1] * b.c[4] - a.c[4] * b.c[1] + a.c[5] * b.c[0];
    res.c[6] = a.c[0] * b.c[6] + a.c[2] * b.c[4] - a.c[4] * b.c[2] + a.c[6] * b.c[0];
    res.c[7] = a.c[0] * b.c[7] + a.c[1] * b.c[6] - a.c[2] * b.c[5] + a.c[3] * b.c[4] + a.c[4] * b.c[3] - a.c[5] * b.c[2] + a.c[6] * b.c[1] + a.c[7] * b.c[0];
    return res;
}

// Left Contraction (A _| B)
public Cl3MV cl3_left_contraction(Cl3MV a, Cl3MV b) {
    Cl3MV res;
    res.c[0] = a.c[0] * b.c[0] + a.c[1] * b.c[1] + a.c[2] * b.c[2] - a.c[3] * b.c[3] + a.c[4] * b.c[4] - a.c[5] * b.c[5] - a.c[6] * b.c[6] - a.c[7] * b.c[7];
    res.c[1] = a.c[0] * b.c[1] - a.c[2] * b.c[3] - a.c[4] * b.c[5] - a.c[6] * b.c[7];
    res.c[2] = a.c[0] * b.c[2] + a.c[1] * b.c[3] - a.c[4] * b.c[6] + a.c[5] * b.c[7];
    res.c[3] = a.c[0] * b.c[3] + a.c[4] * b.c[7];
    res.c[4] = a.c[0] * b.c[4] + a.c[1] * b.c[5] + a.c[2] * b.c[6] - a.c[3] * b.c[7];
    res.c[5] = a.c[0] * b.c[5] - a.c[2] * b.c[7];
    res.c[6] = a.c[0] * b.c[6] + a.c[1] * b.c[7];
    res.c[7] = a.c[0] * b.c[7];
    return res;
}

// Hestenes Inner Product (Fat Dot: A . B)
public Cl3MV cl3_hestenes_inner(Cl3MV a, Cl3MV b) {
    Cl3MV res;
    res.c[0] = a.c[1] * b.c[1] + a.c[2] * b.c[2] - a.c[3] * b.c[3] + a.c[4] * b.c[4] - a.c[5] * b.c[5] - a.c[6] * b.c[6] - a.c[7] * b.c[7];
    res.c[1] = - a.c[2] * b.c[3] + a.c[3] * b.c[2] - a.c[4] * b.c[5] + a.c[5] * b.c[4] - a.c[6] * b.c[7] - a.c[7] * b.c[6];
    res.c[2] = a.c[1] * b.c[3] - a.c[3] * b.c[1] - a.c[4] * b.c[6] + a.c[5] * b.c[7] + a.c[6] * b.c[4] + a.c[7] * b.c[5];
    res.c[3] = a.c[4] * b.c[7] + a.c[7] * b.c[4];
    res.c[4] = a.c[1] * b.c[5] + a.c[2] * b.c[6] - a.c[3] * b.c[7] - a.c[5] * b.c[1] - a.c[6] * b.c[2] - a.c[7] * b.c[3];
    res.c[5] = - a.c[2] * b.c[7] - a.c[7] * b.c[2];
    res.c[6] = a.c[1] * b.c[7] + a.c[7] * b.c[1];
    res.c[7] = 0.0;
    return res;
}

// Hodge Dual (*A = A I^{-1}) & Undual (A I)
public Cl3MV cl3_hodge_dual(Cl3MV a) {
    Cl3MV res;
    res.c[0] = a.c[7];
    res.c[1] = a.c[6];
    res.c[2] = -a.c[5];
    res.c[3] = -a.c[4];
    res.c[4] = a.c[3];
    res.c[5] = a.c[2];
    res.c[6] = -a.c[1];
    res.c[7] = -a.c[0];
    return res;
}

public Cl3MV cl3_undual(Cl3MV a) {
    Cl3MV res;
    res.c[0] = -a.c[7];
    res.c[1] = -a.c[6];
    res.c[2] = a.c[5];
    res.c[3] = a.c[4];
    res.c[4] = -a.c[3];
    res.c[5] = -a.c[2];
    res.c[6] = a.c[1];
    res.c[7] = a.c[0];
    return res;
}

public Cl3MV cl3_regressive_meet(Cl3MV a, Cl3MV b) {
    Cl3MV dual_a = cl3_hodge_dual(a);
    Cl3MV dual_b = cl3_hodge_dual(b);
    Cl3MV wedge_dual = cl3_wedge(dual_a, dual_b);
    return cl3_undual(wedge_dual);
}

public Cl3MV cl3_reverse(Cl3MV a) {
    Cl3MV res;
    res.c[0] = a.c[0];
    res.c[1] = a.c[1];
    res.c[2] = a.c[2];
    res.c[3] = -a.c[3];
    res.c[4] = a.c[4];
    res.c[5] = -a.c[5];
    res.c[6] = -a.c[6];
    res.c[7] = -a.c[7];
    return res;
}

public Cl3MV cl3_involution(Cl3MV a) {
    Cl3MV res;
    res.c[0] = a.c[0];
    res.c[1] = -a.c[1];
    res.c[2] = -a.c[2];
    res.c[3] = a.c[3];
    res.c[4] = -a.c[4];
    res.c[5] = a.c[5];
    res.c[6] = a.c[6];
    res.c[7] = -a.c[7];
    return res;
}

public Cl3MV cl3_conjugation(Cl3MV a) {
    Cl3MV res;
    res.c[0] = a.c[0];
    res.c[1] = -a.c[1];
    res.c[2] = -a.c[2];
    res.c[3] = -a.c[3];
    res.c[4] = -a.c[4];
    res.c[5] = -a.c[5];
    res.c[6] = -a.c[6];
    res.c[7] = a.c[7];
    return res;
}

public Cl3MV cl3_sandwich(Cl3MV v, Cl3MV x) {
    Cl3MV vx = cl3_geometric_product(v, x);
    Cl3MV v_rev = cl3_reverse(v);
    return cl3_geometric_product(vx, v_rev);
}

public Cl3MV cl3_commutator(Cl3MV a, Cl3MV b) {
    Cl3MV ab = cl3_geometric_product(a, b);
    Cl3MV ba = cl3_geometric_product(b, a);
    return cl3_scale(cl3_sub(ab, ba), 0.5);
}

public Cl3MV cl3_anticommutator(Cl3MV a, Cl3MV b) {
    Cl3MV ab = cl3_geometric_product(a, b);
    Cl3MV ba = cl3_geometric_product(b, a);
    return cl3_scale(cl3_add(ab, ba), 0.5);
}

public float3 cga_spherical_inversion(float3 p, float3 center, float radius) {
    float3 diff = p - center;
    float dist_sq = dot(diff, diff);
    if (dist_sq < 1e-12) return center;
    float factor = (radius * radius) / dist_sq;
    return center + diff * factor;
}

static const float POINCARE_EPS_BOUNDARY = 1e-5;
static const float POINCARE_MAX_NORM_SQ = (1.0 - POINCARE_EPS_BOUNDARY) * (1.0 - POINCARE_EPS_BOUNDARY);

float3 poincare_clamp(float3 p) {
    float n2 = dot(p, p);
    if (n2 >= POINCARE_MAX_NORM_SQ) {
        return p * ((1.0 - POINCARE_EPS_BOUNDARY) / max(sqrt(n2), 1e-7));
    }
    return p;
}

public float safe_two_asinh(float x) {
    // Cancellation-free 2 * asinh(x) for x >= 0 (avoids sqrt(z^2 - 1) near z = 1 and overflow at large x).
    if (x > 1e18) {
        return 2.0 * (log(x) + 0.6931471805599453);
    }
    return 2.0 * log(x + sqrt(x * x + 1.0));
}

public float3 poincare_mobius_add(float3 u, float3 v) {
    float u2 = min(dot(u, u), POINCARE_MAX_NORM_SQ);
    float v2 = min(dot(v, v), POINCARE_MAX_NORM_SQ);
    float uv2 = 2.0 * dot(u, v);
    float denom = 1.0 + uv2 + u2 * v2;
    float3 num = (1.0 + uv2 + v2) * u + (1.0 - u2) * v;
    float inv_denom = 1.0 / max(denom, 1e-7);
    return poincare_clamp(num * inv_denom);
}

public float poincare_distance(float3 u, float3 v) {
    float u2_raw = dot(u, u);
    float v2_raw = dot(v, v);
    float3 diff = u - v;
    float diff2 = dot(diff, diff);
    if (!isfinite(diff2) || !isfinite(u2_raw) || !isfinite(v2_raw)) {
        return asfloat(0x7f800000u);
    }
    float u2 = min(u2_raw, POINCARE_MAX_NORM_SQ);
    float v2 = min(v2_raw, POINCARE_MAX_NORM_SQ);
    float denom = max((1.0 - u2) * (1.0 - v2), 1e-12);
    float arg = sqrt(diff2 / denom);
    return safe_two_asinh(arg);
}

public float3 poincare_to_klein(float3 p) {
    float p2 = min(dot(p, p), POINCARE_MAX_NORM_SQ);
    return (2.0 / (1.0 + p2)) * p;
}

public float3 klein_to_poincare(float3 k) {
    float k2 = min(dot(k, k), POINCARE_MAX_NORM_SQ);
    return poincare_clamp(k / (1.0 + sqrt(max(1.0 - k2, 1e-12))));
}

public float3 poincare_einstein_midpoint(float3 u, float3 v) {
    float3 ku = poincare_to_klein(u);
    float3 kv = poincare_to_klein(v);
    float ku2 = min(dot(ku, ku), POINCARE_MAX_NORM_SQ);
    float kv2 = min(dot(kv, kv), POINCARE_MAX_NORM_SQ);
    float gu = 1.0 / max(sqrt(1.0 - ku2), 1e-7);
    float gv = 1.0 / max(sqrt(1.0 - kv2), 1e-7);
    float sum_g = gu + gv;
    if (sum_g <= 1e-9) return u;
    float3 km = (gu * ku + gv * kv) / sum_g;
    return klein_to_poincare(km);
}
