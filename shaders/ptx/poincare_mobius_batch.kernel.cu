

#line 10374 "hlsl.meta.slang"
static __device__ float dot_0(float3  x_0, float3  y_0)
{

#line 10401
    return x_0.x * y_0.x + x_0.y * y_0.y + x_0.z * y_0.z;
}


#line 221 "versorc_slang/versorc_ga.slang"
static __device__ float3  poincare_clamp_0(float3  p_0)
{

#line 222
    float n2_0 = dot_0(p_0, p_0);
    if(n2_0 >= 0.99997997283935547f)
    {

#line 224
        return p_0 * make_float3 (0.99998998641967773f / (F32_max(((F32_sqrt((n2_0)))), (1.00000001168609742e-07f))));
    }
    return p_0;
}


#line 237
static __device__ float3  poincare_mobius_add_0(float3  u_0, float3  v_0)
{

#line 238
    float _S1 = (F32_min((dot_0(u_0, u_0)), (0.99997997283935547f)));
    float _S2 = (F32_min((dot_0(v_0, v_0)), (0.99997997283935547f)));

    float _S3 = 1.0f + 2.0f * dot_0(u_0, v_0);


    return poincare_clamp_0((make_float3 (_S3 + _S2) * u_0 + make_float3 (1.0f - _S1) * v_0) * make_float3 (1.0f / (F32_max((_S3 + _S1 * _S2), (1.00000001168609742e-07f)))));
}


#line 229
static __device__ float safe_two_asinh_0(float x_1)
{
    if(x_1 > 9.9999998430674944e+17f)
    {

#line 232
        return 2.0f * ((F32_log((x_1))) + 0.69314718246459961f);
    }
    return 2.0f * (F32_log((x_1 + (F32_sqrt((x_1 * x_1 + 1.0f))))));
}


#line 247
static __device__ float poincare_distance_0(float3  u_1, float3  v_1)
{

#line 248
    float u2_raw_0 = dot_0(u_1, u_1);
    float v2_raw_0 = dot_0(v_1, v_1);
    float3  diff_0 = u_1 - v_1;
    float diff2_0 = dot_0(diff_0, diff_0);

#line 251
    bool _S4;
    if(!(F32_isfinite((diff2_0))))
    {

#line 252
        _S4 = true;

#line 252
    }
    else
    {

#line 252
        _S4 = !(F32_isfinite((u2_raw_0)));

#line 252
    }

#line 252
    if(_S4)
    {

#line 252
        _S4 = true;

#line 252
    }
    else
    {

#line 252
        _S4 = !(F32_isfinite((v2_raw_0)));

#line 252
    }

#line 252
    if(_S4)
    {

#line 253
        return (U32_asfloat((2139095040U)));
    }

#line 259
    return safe_two_asinh_0((F32_sqrt((diff2_0 / (F32_max(((1.0f - (F32_min((u2_raw_0), (0.99997997283935547f)))) * (1.0f - (F32_min((v2_raw_0), (0.99997997283935547f))))), (9.999999960041972e-13f)))))));
}


#line 210
static __device__ float3  cga_spherical_inversion_0(float3  p_1, float3  center_0, float radius_0)
{

#line 211
    float3  diff_1 = p_1 - center_0;
    float dist_sq_0 = dot_0(diff_1, diff_1);
    if(dist_sq_0 < 9.999999960041972e-13f)
    {

#line 213
        return center_0;
    }
    return center_0 + diff_1 * make_float3 (radius_0 * radius_0 / dist_sq_0);
}


#line 262
static __device__ float3  poincare_to_klein_0(float3  p_2)
{
    return make_float3 (2.0f / (1.0f + (F32_min((dot_0(p_2, p_2)), (0.99997997283935547f))))) * p_2;
}

static __device__ float3  klein_to_poincare_0(float3  k_0)
{
    return poincare_clamp_0(k_0 / make_float3 (1.0f + (F32_sqrt(((F32_max((1.0f - (F32_min((dot_0(k_0, k_0)), (0.99997997283935547f)))), (9.999999960041972e-13f))))))));
}

static __device__ float3  poincare_einstein_midpoint_0(float3  u_2, float3  v_2)
{

#line 273
    float3  ku_0 = poincare_to_klein_0(u_2);
    float3  kv_0 = poincare_to_klein_0(v_2);


    float gu_0 = 1.0f / (F32_max(((F32_sqrt((1.0f - (F32_min((dot_0(ku_0, ku_0)), (0.99997997283935547f))))))), (1.00000001168609742e-07f)));
    float gv_0 = 1.0f / (F32_max(((F32_sqrt((1.0f - (F32_min((dot_0(kv_0, kv_0)), (0.99997997283935547f))))))), (1.00000001168609742e-07f)));
    float sum_g_0 = gu_0 + gv_0;
    if(sum_g_0 <= 9.99999971718068537e-10f)
    {

#line 280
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
    float _S5 = __ldg((&(u_coords_0)[base3_0]));
    uint _S6 = base3_0 + 1U;

#line 32
    float _S7 = __ldg((&(u_coords_0)[_S6]));

#line 32
    uint _S8 = base3_0 + 2U;

#line 32
    float _S9 = __ldg((&(u_coords_0)[_S8]));

#line 32
    float3  u_3 = make_float3 (_S5, _S7, _S9);

#line 32
    uint _S10 = params_0->op_code_0;

    if((params_0->op_code_0) == 0U)
    {

#line 34
        float _S11 = __ldg((&(v_coords_0)[base3_0]));

#line 34
        float _S12 = __ldg((&(v_coords_0)[_S6]));

#line 34
        float _S13 = __ldg((&(v_coords_0)[_S8]));

        float3  res_0 = poincare_mobius_add_0(u_3, make_float3 (_S11, _S12, _S13));
        *(&(out_coords_0)[base3_0]) = res_0.x;
        *(&(out_coords_0)[_S6]) = res_0.y;
        *(&(out_coords_0)[_S8]) = res_0.z;

#line 34
    }
    else
    {



        if(_S10 == 1U)
        {

#line 40
            float _S14 = __ldg((&(v_coords_0)[base3_0]));

#line 40
            float _S15 = __ldg((&(v_coords_0)[_S6]));

#line 40
            float _S16 = __ldg((&(v_coords_0)[_S8]));


            *(&(out_coords_0)[base3_0]) = poincare_distance_0(u_3, make_float3 (_S14, _S15, _S16));
            *(&(out_coords_0)[_S6]) = 0.0f;
            *(&(out_coords_0)[_S8]) = 0.0f;

#line 40
        }
        else
        {



            if(_S10 == 2U)
            {
                float3  res_1 = cga_spherical_inversion_0(u_3, make_float3 (params_0->sphere_cx_0, params_0->sphere_cy_0, params_0->sphere_cz_0), params_0->sphere_radius_0);
                *(&(out_coords_0)[base3_0]) = res_1.x;
                *(&(out_coords_0)[_S6]) = res_1.y;
                *(&(out_coords_0)[_S8]) = res_1.z;

#line 46
            }
            else
            {



                if(_S10 == 3U)
                {

#line 53
                    float3  res_2 = poincare_to_klein_0(u_3);
                    *(&(out_coords_0)[base3_0]) = res_2.x;
                    *(&(out_coords_0)[_S6]) = res_2.y;
                    *(&(out_coords_0)[_S8]) = res_2.z;

#line 52
                }
                else
                {


                    if(_S10 == 4U)
                    {

#line 58
                        float3  res_3 = klein_to_poincare_0(u_3);
                        *(&(out_coords_0)[base3_0]) = res_3.x;
                        *(&(out_coords_0)[_S6]) = res_3.y;
                        *(&(out_coords_0)[_S8]) = res_3.z;

#line 57
                    }
                    else
                    {


                        if(_S10 == 5U)
                        {

#line 62
                            float _S17 = __ldg((&(v_coords_0)[base3_0]));

#line 62
                            float _S18 = __ldg((&(v_coords_0)[_S6]));

#line 62
                            float _S19 = __ldg((&(v_coords_0)[_S8]));

                            float3  res_4 = poincare_einstein_midpoint_0(u_3, make_float3 (_S17, _S18, _S19));
                            *(&(out_coords_0)[base3_0]) = res_4.x;
                            *(&(out_coords_0)[_S6]) = res_4.y;
                            *(&(out_coords_0)[_S8]) = res_4.z;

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
    uint _S20 = (blockIdx * blockDim + threadIdx).x;

#line 81
    PoincarePushConstants_0 _S21 = params_1;

#line 81
    run_poincare_mobius_batch_0(_S20, &_S21, u_coords_1, v_coords_1, out_coords_1);
    return;
}

