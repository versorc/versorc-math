

#line 10374 "hlsl.meta.slang"
static __device__ float dot_0(float4  x_0, float4  y_0)
{

#line 10401
    return x_0.x * y_0.x + x_0.y * y_0.y + x_0.z * y_0.z + x_0.w * y_0.w;
}


#line 9732
static __device__ float3  cross_0(float3  left_0, float3  right_0)
{

#line 9746
    float _S1 = left_0.y;

#line 9746
    float _S2 = right_0.z;

#line 9746
    float _S3 = left_0.z;

#line 9746
    float _S4 = right_0.y;
    float _S5 = right_0.x;

#line 9747
    float _S6 = left_0.x;

#line 9745
    return make_float3 (_S1 * _S2 - _S3 * _S4, _S3 * _S5 - _S6 * _S2, _S6 * _S4 - _S1 * _S5);
}


#line 24 "versorc_slang/quat_batch.slang"
static __device__ float3  quat_rotate_0(float4  q_0, float3  v_0)
{

#line 25
    float3  qv_0 = make_float3 (q_0.y, q_0.z, q_0.w);
    float3  t_0 = make_float3 (2.0f) * cross_0(qv_0, v_0);
    return v_0 + make_float3 (q_0.x) * t_0 + cross_0(qv_0, t_0);
}


#line 15
static __device__ float4  quat_mul_0(float4  a_0, float4  b_0)
{
    float _S7 = a_0.x;

#line 17
    float _S8 = b_0.x;

#line 17
    float _S9 = a_0.y;

#line 17
    float _S10 = b_0.y;

#line 17
    float _S11 = a_0.z;

#line 17
    float _S12 = b_0.z;

#line 17
    float _S13 = a_0.w;

#line 17
    float _S14 = b_0.w;

#line 16
    return make_float4 (_S7 * _S8 - _S9 * _S10 - _S11 * _S12 - _S13 * _S14, _S7 * _S10 + _S9 * _S8 + _S11 * _S14 - _S13 * _S12, _S7 * _S12 - _S9 * _S14 + _S11 * _S8 + _S13 * _S10, _S7 * _S14 + _S9 * _S12 - _S11 * _S10 + _S13 * _S8);
}


#line 8
struct QuatPushConstants_0
{
    uint num_elements_0;
    uint op_code_0;
    uint _pad0_0;
    uint _pad1_0;
};


#line 30
static __device__ void run_quat_batch_0(uint idx_0, QuatPushConstants_0 * params_0, StructuredBuffer<float> a_buf_0, StructuredBuffer<float> b_buf_0, RWStructuredBuffer<float> out_buf_0)
{

#line 37
    if(idx_0 >= (params_0->num_elements_0))
    {

#line 38
        return;
    }

    uint b4_0 = idx_0 * 4U;

#line 41
    float _S15 = __ldg((&(a_buf_0)[b4_0]));
    uint _S16 = b4_0 + 1U;

#line 42
    float _S17 = __ldg((&(a_buf_0)[_S16]));

#line 42
    uint _S18 = b4_0 + 2U;

#line 42
    float _S19 = __ldg((&(a_buf_0)[_S18]));

#line 42
    uint _S20 = b4_0 + 3U;

#line 42
    float _S21 = __ldg((&(a_buf_0)[_S20]));

#line 42
    float4  a_1 = make_float4 (_S15, _S17, _S19, _S21);
    float4  _S22 = make_float4 (0.0f, 0.0f, 0.0f, 0.0f);

#line 43
    uint _S23 = params_0->op_code_0;

#line 43
    float4  res_0;

    if((params_0->op_code_0) == 0U)
    {

#line 45
        float _S24 = __ldg((&(b_buf_0)[b4_0]));

#line 45
        float _S25 = __ldg((&(b_buf_0)[_S16]));

#line 45
        float _S26 = __ldg((&(b_buf_0)[_S18]));

#line 45
        float _S27 = __ldg((&(b_buf_0)[_S20]));

        float3  r_0 = quat_rotate_0(make_float4 (_S24, _S25, _S26, _S27), make_float3 (_S15, _S17, _S19));

#line 47
        res_0 = make_float4 (r_0.x, r_0.y, r_0.z, 0.0f);

#line 45
    }
    else
    {

        if(_S23 == 1U)
        {

#line 49
            float _S28 = __ldg((&(b_buf_0)[b4_0]));

#line 49
            float _S29 = __ldg((&(b_buf_0)[_S16]));

#line 49
            float _S30 = __ldg((&(b_buf_0)[_S18]));

#line 49
            float _S31 = __ldg((&(b_buf_0)[_S20]));

#line 49
            res_0 = quat_mul_0(a_1, make_float4 (_S28, _S29, _S30, _S31));

#line 49
        }
        else
        {
            if(_S23 == 2U)
            {

#line 53
                uint b8_0 = idx_0 * 8U;

#line 53
                float _S32 = __ldg((&(b_buf_0)[b8_0]));

#line 53
                float _S33 = __ldg((&(b_buf_0)[b8_0 + 1U]));

#line 53
                float _S34 = __ldg((&(b_buf_0)[b8_0 + 2U]));

#line 53
                float _S35 = __ldg((&(b_buf_0)[b8_0 + 3U]));
                float4  qr_0 = make_float4 (_S32, _S33, _S34, _S35);

#line 54
                float _S36 = __ldg((&(b_buf_0)[b8_0 + 4U]));

#line 54
                float _S37 = __ldg((&(b_buf_0)[b8_0 + 5U]));

#line 54
                float _S38 = __ldg((&(b_buf_0)[b8_0 + 6U]));

#line 54
                float _S39 = __ldg((&(b_buf_0)[b8_0 + 7U]));
                float4  qd_0 = make_float4 (_S36, _S37, _S38, _S39);
                float rn_0 = (F32_sqrt((dot_0(qr_0, qr_0))));

#line 56
                float4  qd_1;
                if(rn_0 > 9.999999960041972e-13f)
                {

#line 58
                    float inv_0 = 1.0f / rn_0;

                    float4  _S40 = qd_0 * make_float4 (inv_0);

#line 60
                    res_0 = qr_0 * make_float4 (inv_0);

#line 60
                    qd_1 = _S40;

#line 57
                }
                else
                {

#line 57
                    res_0 = qr_0;

#line 57
                    qd_1 = qd_0;

#line 57
                }

#line 63
                float4  t_quat_0 = quat_mul_0(qd_1, make_float4 (res_0.x, - res_0.y, - res_0.z, - res_0.w)) * make_float4 (2.0f);
                float3  r_1 = quat_rotate_0(res_0, make_float3 (_S15, _S17, _S19)) + make_float3 (t_quat_0.y, t_quat_0.z, t_quat_0.w);

#line 64
                res_0 = make_float4 (r_1.x, r_1.y, r_1.z, 0.0f);

#line 52
            }
            else
            {

#line 52
                res_0 = _S22;

#line 52
            }

#line 49
        }

#line 45
    }

#line 68
    *(&(out_buf_0)[b4_0]) = res_0.x;
    *(&(out_buf_0)[_S16]) = res_0.y;
    *(&(out_buf_0)[_S18]) = res_0.z;
    *(&(out_buf_0)[_S20]) = res_0.w;
    return;
}



extern "C" __global__ void versorc_quat_batch(QuatPushConstants_0 params_1, StructuredBuffer<float> a_buf_1, StructuredBuffer<float> b_buf_1, RWStructuredBuffer<float> out_buf_1)
{

#line 84
    uint _S41 = (blockIdx * blockDim + threadIdx).x;

#line 84
    QuatPushConstants_0 _S42 = params_1;

#line 84
    run_quat_batch_0(_S41, &_S42, a_buf_1, b_buf_1, out_buf_1);
    return;
}

