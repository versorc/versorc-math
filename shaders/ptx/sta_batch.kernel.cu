

#line 10 "versorc_slang/sta_batch.slang"
struct StaPushConstants_0
{
    uint num_elements_0;
    uint op_code_0;
    uint _pad0_0;
    uint _pad1_0;
};


#line 17
static __device__ void run_sta_batch_0(uint idx_0, StaPushConstants_0 * params_0, StructuredBuffer<float> in_buf_0, RWStructuredBuffer<float> out_buf_0)
{

#line 23
    if(idx_0 >= (params_0->num_elements_0))
    {

#line 24
        return;
    }

    uint base_0 = idx_0 * 8U;

#line 27
    uint _S1 = params_0->op_code_0;

#line 27
    float o0_0;

#line 27
    float o1_0;

#line 27
    float o2_0;

#line 27
    float o3_0;

#line 27
    float o4_0;

#line 27
    float o5_0;



    if((params_0->op_code_0) == 0U)
    {

#line 31
        float _S2 = __ldg((&(in_buf_0)[base_0]));

#line 31
        float _S3 = __ldg((&(in_buf_0)[base_0 + 1U]));

#line 31
        float _S4 = __ldg((&(in_buf_0)[base_0 + 2U]));

#line 31
        float _S5 = __ldg((&(in_buf_0)[base_0 + 3U]));

#line 36
        float s2_0 = _S2 * _S2 - (_S3 * _S3 + _S4 * _S4 + _S5 * _S5);

        if(s2_0 > 9.999999960041972e-13f)
        {

#line 38
            o0_0 = 1.0f;

#line 38
        }
        else
        {

#line 40
            if(s2_0 < -9.999999960041972e-13f)
            {

#line 40
                o0_0 = -1.0f;

#line 40
            }
            else
            {

#line 40
                o0_0 = 0.0f;

#line 40
            }

#line 38
        }

#line 37
        float _S6 = o0_0;

#line 37
        o0_0 = s2_0;

#line 37
        o1_0 = _S6;

#line 37
        o2_0 = 0.0f;

#line 37
        o3_0 = 0.0f;

#line 37
        o4_0 = 0.0f;

#line 37
        o5_0 = 0.0f;

#line 31
    }
    else
    {

#line 45
        if(_S1 == 1U)
        {

#line 45
            float _S7 = __ldg((&(in_buf_0)[base_0]));

#line 45
            float _S8 = __ldg((&(in_buf_0)[base_0 + 1U]));

#line 45
            float _S9 = __ldg((&(in_buf_0)[base_0 + 2U]));

#line 45
            float _S10 = __ldg((&(in_buf_0)[base_0 + 3U]));

#line 45
            float _S11 = __ldg((&(in_buf_0)[base_0 + 4U]));

#line 45
            float _S12 = __ldg((&(in_buf_0)[base_0 + 5U]));

#line 45
            float _S13 = __ldg((&(in_buf_0)[base_0 + 6U]));

#line 45
            float _S14 = __ldg((&(in_buf_0)[base_0 + 7U]));

#line 55
            float e2_0 = _S8 * _S8 + _S9 * _S9 + _S10 * _S10;
            float b2_0 = _S11 * _S11 + _S12 * _S12 + _S13 * _S13;
            float _S15 = _S7 * _S7;

#line 57
            float _S16 = _S14 * _S14;
            float _S17 = 2.0f * (_S7 * _S14 - (_S8 * _S11 + _S9 * _S12 + _S10 * _S13));
            float _S18 = _S15 + _S16 + e2_0 + b2_0;
            float _S19 = 2.0f * (_S7 * _S8 + _S14 * _S11 + _S9 * _S13 - _S10 * _S12);
            float _S20 = 2.0f * (_S7 * _S9 + _S14 * _S12 + _S10 * _S11 - _S8 * _S13);
            float _S21 = 2.0f * (_S7 * _S10 + _S14 * _S13 + _S8 * _S12 - _S9 * _S11);

#line 62
            o0_0 = _S15 - _S16 - e2_0 + b2_0;

#line 62
            o1_0 = _S17;

#line 62
            o2_0 = _S18;

#line 62
            o3_0 = _S19;

#line 62
            o4_0 = _S20;

#line 62
            o5_0 = _S21;

#line 45
        }
        else
        {

#line 45
            o0_0 = 0.0f;

#line 45
            o1_0 = 0.0f;

#line 45
            o2_0 = 0.0f;

#line 45
            o3_0 = 0.0f;

#line 45
            o4_0 = 0.0f;

#line 45
            o5_0 = 0.0f;

#line 45
        }

#line 31
    }

#line 65
    *(&(out_buf_0)[base_0]) = o0_0;
    *(&(out_buf_0)[base_0 + 1U]) = o1_0;
    *(&(out_buf_0)[base_0 + 2U]) = o2_0;
    *(&(out_buf_0)[base_0 + 3U]) = o3_0;
    *(&(out_buf_0)[base_0 + 4U]) = o4_0;
    *(&(out_buf_0)[base_0 + 5U]) = o5_0;
    *(&(out_buf_0)[base_0 + 6U]) = 0.0f;
    *(&(out_buf_0)[base_0 + 7U]) = 0.0f;
    return;
}



extern "C" __global__ void versorc_sta_batch(StaPushConstants_0 params_1, StructuredBuffer<float> in_buf_1, RWStructuredBuffer<float> out_buf_1)
{

#line 84
    uint _S22 = (blockIdx * blockDim + threadIdx).x;

#line 84
    StaPushConstants_0 _S23 = params_1;

#line 84
    run_sta_batch_0(_S22, &_S23, in_buf_1, out_buf_1);
    return;
}

