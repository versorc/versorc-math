

#line 14 "versorc_slang/cl2_batch.slang"
static __device__ float4  cl2_gp_0(float4  a_0, float4  b_0)
{
    float _S1 = a_0.x;

#line 16
    float _S2 = b_0.x;

#line 16
    float _S3 = a_0.y;

#line 16
    float _S4 = b_0.y;

#line 16
    float _S5 = a_0.z;

#line 16
    float _S6 = b_0.z;

#line 16
    float _S7 = a_0.w;

#line 16
    float _S8 = b_0.w;



    return make_float4 (_S1 * _S2 + _S3 * _S4 + _S5 * _S6 - _S7 * _S8, _S1 * _S4 + _S3 * _S2 - _S5 * _S8 + _S7 * _S6, _S1 * _S6 + _S5 * _S2 + _S3 * _S8 - _S7 * _S4, _S1 * _S8 + _S7 * _S2 + _S3 * _S6 - _S5 * _S4);
}

static __device__ float4  cl2_wedge_0(float4  a_1, float4  b_1)
{

#line 24
    float _S9 = a_1.x;

#line 24
    float _S10 = b_1.x;
    float _S11 = b_1.y;

#line 25
    float _S12 = a_1.y;
    float _S13 = b_1.z;

#line 26
    float _S14 = a_1.z;

    return make_float4 (_S9 * _S10, _S9 * _S11 + _S12 * _S10, _S9 * _S13 + _S14 * _S10, _S9 * b_1.w + a_1.w * _S10 + _S12 * _S13 - _S14 * _S11);
}


#line 7
struct Cl2PushConstants_0
{
    uint num_elements_0;
    uint op_code_0;
    uint _pad0_0;
    uint _pad1_0;
};


#line 31
static __device__ void run_cl2_batch_0(uint idx_0, Cl2PushConstants_0 * params_0, StructuredBuffer<float> a_coords_0, StructuredBuffer<float> b_coords_0, RWStructuredBuffer<float> out_coords_0)
{

#line 38
    if(idx_0 >= (params_0->num_elements_0))
    {

#line 39
        return;
    }

    uint base_0 = idx_0 * 4U;

#line 42
    float _S15 = __ldg((&(a_coords_0)[base_0]));


    uint _S16 = base_0 + 1U;

#line 45
    float _S17 = __ldg((&(a_coords_0)[_S16]));
    uint _S18 = base_0 + 2U;

#line 46
    float _S19 = __ldg((&(a_coords_0)[_S18]));
    uint _S20 = base_0 + 3U;

#line 47
    float _S21 = __ldg((&(a_coords_0)[_S20]));

#line 43
    float4  a_2 = make_float4 (_S15, _S17, _S19, _S21);

#line 50
    float4  _S22 = make_float4 (0.0f, 0.0f, 0.0f, 0.0f);

#line 50
    uint _S23 = params_0->op_code_0;

#line 50
    float4  res_0;
    if((params_0->op_code_0) == 0U)
    {

#line 51
        float _S24 = __ldg((&(b_coords_0)[base_0]));

#line 51
        float _S25 = __ldg((&(b_coords_0)[_S16]));

#line 51
        float _S26 = __ldg((&(b_coords_0)[_S18]));

#line 51
        float _S27 = __ldg((&(b_coords_0)[_S20]));

#line 51
        res_0 = cl2_gp_0(a_2, make_float4 (_S24, _S25, _S26, _S27));

#line 51
    }
    else
    {
        if(_S23 == 1U)
        {

#line 54
            float _S28 = __ldg((&(b_coords_0)[base_0]));

#line 54
            float _S29 = __ldg((&(b_coords_0)[_S16]));

#line 54
            float _S30 = __ldg((&(b_coords_0)[_S18]));

#line 54
            float _S31 = __ldg((&(b_coords_0)[_S20]));

#line 54
            res_0 = cl2_wedge_0(a_2, make_float4 (_S28, _S29, _S30, _S31));

#line 54
        }
        else
        {
            if(_S23 == 2U)
            {

#line 57
                res_0 = make_float4 (_S21, _S19, - _S17, - _S15);

#line 57
            }
            else
            {
                if(_S23 == 3U)
                {

#line 60
                    res_0 = make_float4 (_S15, _S17, _S19, - _S21);

#line 60
                }
                else
                {
                    if(_S23 == 4U)
                    {
                        float4  conj_0 = make_float4 (_S15, - _S17, - _S19, - _S21);
                        float denom_0 = _S15 * _S15 - _S17 * _S17 - _S19 * _S19 + _S21 * _S21;
                        if((F32_abs((denom_0))) > 9.999999960041972e-13f)
                        {

#line 67
                            res_0 = conj_0 / make_float4 (denom_0);

#line 67
                        }
                        else
                        {

#line 67
                            res_0 = _S22;

#line 67
                        }

#line 63
                    }
                    else
                    {

#line 63
                        res_0 = _S22;

#line 63
                    }

#line 60
                }

#line 57
            }

#line 54
        }

#line 51
    }

#line 72
    *(&(out_coords_0)[base_0]) = res_0.x;
    *(&(out_coords_0)[_S16]) = res_0.y;
    *(&(out_coords_0)[_S18]) = res_0.z;
    *(&(out_coords_0)[_S20]) = res_0.w;
    return;
}



extern "C" __global__ void versorc_cl2_batch(Cl2PushConstants_0 params_1, StructuredBuffer<float> a_coords_1, StructuredBuffer<float> b_coords_1, RWStructuredBuffer<float> out_coords_1)
{

#line 88
    uint _S32 = (blockIdx * blockDim + threadIdx).x;

#line 88
    Cl2PushConstants_0 _S33 = params_1;

#line 88
    run_cl2_batch_0(_S32, &_S33, a_coords_1, b_coords_1, out_coords_1);
    return;
}

