

#line 22 "versorc_slang/stat_latent_batch.slang"
static __device__ float sl_nan_0()
{

#line 23
    return (U32_asfloat((2143289344U)));
}


#line 229 "versorc_slang/versorc_ga.slang"
static __device__ float safe_two_asinh_0(float x_0)
{
    if(x_0 > 9.9999998430674944e+17f)
    {

#line 232
        return 2.0f * ((F32_log((x_0))) + 0.69314718246459961f);
    }
    return 2.0f * (F32_log((x_0 + (F32_sqrt((x_0 * x_0 + 1.0f))))));
}


#line 15 "versorc_slang/stat_latent_batch.slang"
struct StatLatentPushConstants_0
{
    uint n_a_0;
    uint n_b_0;
    uint dim_0;
    uint op_code_0;
};




static __device__ void run_stat_latent_batch_0(uint idx_0, StatLatentPushConstants_0 * params_0, StructuredBuffer<float> a_buf_0, StructuredBuffer<float> b_buf_0, RWStructuredBuffer<float> out_buf_0)
{



    uint _S1 = params_0->op_code_0;

#line 31
    bool _S2;

    if((params_0->op_code_0) == 0U)
    {

#line 34
        if(idx_0 >= (params_0->n_a_0))
        {

#line 35
            return;
        }
        uint p_0 = idx_0 * 2U;

#line 37
        float _S3 = __ldg((&(a_buf_0)[p_0]));

        uint _S4 = p_0 + 1U;

#line 39
        float _S5 = __ldg((&(a_buf_0)[_S4]));

#line 39
        float _S6 = __ldg((&(b_buf_0)[p_0]));

#line 39
        float _S7 = __ldg((&(b_buf_0)[_S4]));


        if(!(F32_isfinite((_S3))))
        {

#line 42
            _S2 = true;

#line 42
        }
        else
        {

#line 42
            _S2 = !(F32_isfinite((_S5)));

#line 42
        }

#line 42
        if(_S2)
        {

#line 42
            _S2 = true;

#line 42
        }
        else
        {

#line 42
            _S2 = !(F32_isfinite((_S6)));

#line 42
        }

#line 42
        if(_S2)
        {

#line 42
            _S2 = true;

#line 42
        }
        else
        {

#line 42
            _S2 = !(F32_isfinite((_S7)));

#line 42
        }

#line 42
        if(_S2)
        {

#line 42
            _S2 = true;

#line 42
        }
        else
        {

#line 42
            _S2 = _S5 <= 0.0f;

#line 42
        }

#line 42
        if(_S2)
        {

#line 42
            _S2 = true;

#line 42
        }
        else
        {

#line 42
            _S2 = _S7 <= 0.0f;

#line 42
        }

#line 42
        if(_S2)
        {

#line 43
            *(&(out_buf_0)[idx_0]) = sl_nan_0();
            return;
        }
        float dm_0 = _S3 - _S6;
        float ds_0 = _S5 - _S7;


        *(&(out_buf_0)[idx_0]) = 1.41421353816986084f * safe_two_asinh_0((F32_sqrt(((dm_0 * dm_0 + 2.0f * ds_0 * ds_0) / (8.0f * _S5 * _S7)))));

#line 33
    }
    else
    {

#line 51
        if(_S1 == 1U)
        {

#line 52
            if(idx_0 >= (params_0->n_a_0))
            {

#line 53
                return;
            }
            uint p_1 = idx_0 * 2U;

#line 55
            float _S8 = __ldg((&(a_buf_0)[p_1]));

            uint _S9 = p_1 + 1U;

#line 57
            float _S10 = __ldg((&(a_buf_0)[_S9]));

#line 57
            float _S11 = __ldg((&(b_buf_0)[p_1]));

#line 57
            float _S12 = __ldg((&(b_buf_0)[_S9]));


            if(!(F32_isfinite((_S8))))
            {

#line 60
                _S2 = true;

#line 60
            }
            else
            {

#line 60
                _S2 = !(F32_isfinite((_S10)));

#line 60
            }

#line 60
            if(_S2)
            {

#line 60
                _S2 = true;

#line 60
            }
            else
            {

#line 60
                _S2 = !(F32_isfinite((_S11)));

#line 60
            }

#line 60
            if(_S2)
            {

#line 60
                _S2 = true;

#line 60
            }
            else
            {

#line 60
                _S2 = !(F32_isfinite((_S12)));

#line 60
            }

#line 60
            if(_S2)
            {

#line 60
                _S2 = true;

#line 60
            }
            else
            {

#line 60
                _S2 = _S10 <= 0.0f;

#line 60
            }

#line 60
            if(_S2)
            {

#line 60
                _S2 = true;

#line 60
            }
            else
            {

#line 60
                _S2 = _S12 <= 0.0f;

#line 60
            }

#line 60
            if(_S2)
            {

#line 61
                *(&(out_buf_0)[idx_0]) = sl_nan_0();
                return;
            }
            float dl_0 = _S8 - _S11;
            float ds_1 = _S10 - _S12;


            *(&(out_buf_0)[idx_0]) = 0.70710676908493042f * safe_two_asinh_0((F32_sqrt(((dl_0 * dl_0 + ds_1 * ds_1) / (4.0f * _S10 * _S12)))));

#line 51
        }
        else
        {

#line 69
            if(_S1 == 2U)
            {

#line 69
                uint _S13 = params_0->n_b_0;

                if(idx_0 >= (params_0->n_a_0 * params_0->n_b_0))
                {

#line 72
                    return;
                }
                uint i_0 = idx_0 / _S13;
                uint j_0 = idx_0 % _S13;

#line 75
                uint _S14 = params_0->dim_0;
                uint _S15 = i_0 * params_0->dim_0;
                uint _S16 = j_0 * params_0->dim_0;

#line 77
                uint d_0 = 0U;

#line 77
                float sum_sq_0 = 0.0f;

                for(;;)
                {

#line 79
                    if(d_0 < _S14)
                    {
                    }
                    else
                    {

#line 79
                        break;
                    }

#line 79
                    float _S17 = __ldg((&(a_buf_0)[_S15 + d_0]));

#line 79
                    float _S18 = __ldg((&(b_buf_0)[_S16 + d_0]));
                    float diff_0 = _S17 - _S18;
                    float sum_sq_1 = sum_sq_0 + diff_0 * diff_0;

#line 79
                    d_0 = d_0 + 1U;

#line 79
                    sum_sq_0 = sum_sq_1;

#line 79
                }



                *(&(out_buf_0)[idx_0]) = (F32_sqrt((sum_sq_0)));

#line 69
            }

#line 51
        }

#line 33
    }

#line 85
    return;
}



extern "C" __global__ void versorc_stat_latent_batch(StatLatentPushConstants_0 params_1, StructuredBuffer<float> a_buf_1, StructuredBuffer<float> b_buf_1, RWStructuredBuffer<float> out_buf_1)
{

#line 97
    uint _S19 = (blockIdx * blockDim + threadIdx).x;

#line 97
    StatLatentPushConstants_0 _S20 = params_1;

#line 97
    run_stat_latent_batch_0(_S19, &_S20, a_buf_1, b_buf_1, out_buf_1);
    return;
}

