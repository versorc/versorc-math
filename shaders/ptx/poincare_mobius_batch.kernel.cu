

#line 10374 "hlsl.meta.slang"
static __device__ float dot_0(float3  x_0, float3  y_0)
{

#line 10401
    return x_0.x * y_0.x + x_0.y * y_0.y + x_0.z * y_0.z;
}


#line 218 "versorc_slang/versorc_ga.slang"
static __device__ float3  poincare_mobius_add_0(float3  u_0, float3  v_0)
{

#line 219
    float u2_0 = dot_0(u_0, u_0);
    float v2_0 = dot_0(v_0, v_0);

    float _S1 = 1.0f + 2.0f * dot_0(u_0, v_0);

#line 222
    float denom_0 = _S1 + u2_0 * v2_0;
    if((F32_abs((denom_0))) < 9.999999960041972e-13f)
    {

#line 223
        return u_0;
    }
    return (make_float3 (_S1 + v2_0) * u_0 + make_float3 (1.0f - u2_0) * v_0) / make_float3 (denom_0);
}

static __device__ float poincare_distance_0(float3  u_1, float3  v_1)
{

    float3  diff_0 = u_1 - v_1;
    float diff2_0 = dot_0(diff_0, diff_0);
    float denom_1 = (1.0f - (F32_min((dot_0(u_1, u_1)), (0.99999898672103882f)))) * (1.0f - (F32_min((dot_0(v_1, v_1)), (0.99999898672103882f))));
    if(denom_1 <= 9.999999960041972e-13f)
    {

#line 234
        return 0.0f;
    }

#line 235
    float alpha_0 = 1.0f + 2.0f * diff2_0 / denom_1;
    return (F32_log((alpha_0 + (F32_sqrt(((F32_max((alpha_0 * alpha_0 - 1.0f), (0.0f)))))))));
}


#line 210
static __device__ float3  cga_spherical_inversion_0(float3  p_0, float3  center_0, float radius_0)
{

#line 211
    float3  diff_1 = p_0 - center_0;
    float dist_sq_0 = dot_0(diff_1, diff_1);
    if(dist_sq_0 < 9.999999960041972e-13f)
    {

#line 213
        return center_0;
    }
    return center_0 + diff_1 * make_float3 (radius_0 * radius_0 / dist_sq_0);
}


#line 239
static __device__ float3  poincare_to_klein_0(float3  p_1)
{
    return make_float3 (2.0f / (1.0f + dot_0(p_1, p_1))) * p_1;
}

static __device__ float3  klein_to_poincare_0(float3  k_0)
{

#line 245
    float k2_0 = dot_0(k_0, k_0);

#line 245
    float k2_1;
    if(k2_0 >= 1.0f)
    {

#line 246
        k2_1 = 0.99999898672103882f;

#line 246
    }
    else
    {

#line 246
        k2_1 = k2_0;

#line 246
    }
    return k_0 / make_float3 (1.0f + (F32_sqrt(((F32_max((1.0f - k2_1), (9.999999960041972e-13f)))))));
}

static __device__ float3  poincare_einstein_midpoint_0(float3  u_2, float3  v_2)
{

#line 251
    float3  ku_0 = poincare_to_klein_0(u_2);
    float3  kv_0 = poincare_to_klein_0(v_2);


    float gu_0 = 1.0f / (F32_max(((F32_sqrt((1.0f - (F32_min((dot_0(ku_0, ku_0)), (0.99998998641967773f))))))), (1.00000001168609742e-07f)));
    float gv_0 = 1.0f / (F32_max(((F32_sqrt((1.0f - (F32_min((dot_0(kv_0, kv_0)), (0.99998998641967773f))))))), (1.00000001168609742e-07f)));
    float sum_g_0 = gu_0 + gv_0;
    if(sum_g_0 <= 9.99999971718068537e-10f)
    {

#line 258
        return u_2;
    }
    return klein_to_poincare_0((make_float3 (gu_0) * ku_0 + make_float3 (gv_0) * kv_0) / make_float3 (sum_g_0));
}


#line 9 "versorc_slang/poincare_mobius_batch.slang"
struct PoincarePushConstants_0
{
    uint num_elements_0;
    uint op_code_0;
    float sphere_cx_0;
    float sphere_cy_0;
    float sphere_cz_0;
    float sphere_radius_0;
    uint _pad0_0;
    uint _pad1_0;
};


#line 20
static __device__ void run_poincare_mobius_batch_0(uint idx_0, PoincarePushConstants_0 * params_0, StructuredBuffer<float> u_coords_0, StructuredBuffer<float> v_coords_0, RWStructuredBuffer<float> out_coords_0)
{

#line 27
    if(idx_0 >= (params_0->num_elements_0))
    {

#line 28
        return;
    }

    uint base3_0 = idx_0 * 3U;

#line 31
    float _S2 = __ldg((&(u_coords_0)[base3_0]));
    uint _S3 = base3_0 + 1U;

#line 32
    float _S4 = __ldg((&(u_coords_0)[_S3]));

#line 32
    uint _S5 = base3_0 + 2U;

#line 32
    float _S6 = __ldg((&(u_coords_0)[_S5]));

#line 32
    float3  u_3 = make_float3 (_S2, _S4, _S6);

#line 32
    uint _S7 = params_0->op_code_0;

    if((params_0->op_code_0) == 0U)
    {

#line 34
        float _S8 = __ldg((&(v_coords_0)[base3_0]));

#line 34
        float _S9 = __ldg((&(v_coords_0)[_S3]));

#line 34
        float _S10 = __ldg((&(v_coords_0)[_S5]));

        float3  res_0 = poincare_mobius_add_0(u_3, make_float3 (_S8, _S9, _S10));
        *(&(out_coords_0)[base3_0]) = res_0.x;
        *(&(out_coords_0)[_S3]) = res_0.y;
        *(&(out_coords_0)[_S5]) = res_0.z;

#line 34
    }
    else
    {



        if(_S7 == 1U)
        {

#line 40
            float _S11 = __ldg((&(v_coords_0)[base3_0]));

#line 40
            float _S12 = __ldg((&(v_coords_0)[_S3]));

#line 40
            float _S13 = __ldg((&(v_coords_0)[_S5]));


            *(&(out_coords_0)[base3_0]) = poincare_distance_0(u_3, make_float3 (_S11, _S12, _S13));
            *(&(out_coords_0)[_S3]) = 0.0f;
            *(&(out_coords_0)[_S5]) = 0.0f;

#line 40
        }
        else
        {



            if(_S7 == 2U)
            {
                float3  res_1 = cga_spherical_inversion_0(u_3, make_float3 (params_0->sphere_cx_0, params_0->sphere_cy_0, params_0->sphere_cz_0), params_0->sphere_radius_0);
                *(&(out_coords_0)[base3_0]) = res_1.x;
                *(&(out_coords_0)[_S3]) = res_1.y;
                *(&(out_coords_0)[_S5]) = res_1.z;

#line 46
            }
            else
            {



                if(_S7 == 3U)
                {

#line 53
                    float3  res_2 = poincare_to_klein_0(u_3);
                    *(&(out_coords_0)[base3_0]) = res_2.x;
                    *(&(out_coords_0)[_S3]) = res_2.y;
                    *(&(out_coords_0)[_S5]) = res_2.z;

#line 52
                }
                else
                {


                    if(_S7 == 4U)
                    {

#line 58
                        float3  res_3 = klein_to_poincare_0(u_3);
                        *(&(out_coords_0)[base3_0]) = res_3.x;
                        *(&(out_coords_0)[_S3]) = res_3.y;
                        *(&(out_coords_0)[_S5]) = res_3.z;

#line 57
                    }
                    else
                    {


                        if(_S7 == 5U)
                        {

#line 62
                            float _S14 = __ldg((&(v_coords_0)[base3_0]));

#line 62
                            float _S15 = __ldg((&(v_coords_0)[_S3]));

#line 62
                            float _S16 = __ldg((&(v_coords_0)[_S5]));

                            float3  res_4 = poincare_einstein_midpoint_0(u_3, make_float3 (_S14, _S15, _S16));
                            *(&(out_coords_0)[base3_0]) = res_4.x;
                            *(&(out_coords_0)[_S3]) = res_4.y;
                            *(&(out_coords_0)[_S5]) = res_4.z;

#line 62
                        }

#line 57
                    }

#line 52
                }

#line 46
            }

#line 40
        }

#line 34
    }

#line 69
    return;
}



extern "C" __global__ void versorc_poincare_mobius_batch(PoincarePushConstants_0 params_1, StructuredBuffer<float> u_coords_1, StructuredBuffer<float> v_coords_1, RWStructuredBuffer<float> out_coords_1)
{

#line 81
    uint _S17 = (blockIdx * blockDim + threadIdx).x;

#line 81
    PoincarePushConstants_0 _S18 = params_1;

#line 81
    run_poincare_mobius_batch_0(_S17, &_S18, u_coords_1, v_coords_1, out_coords_1);
    return;
}

