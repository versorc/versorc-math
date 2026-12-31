

#line 9341 "hlsl.meta.slang"
static __device__ float clamp_0(float x_0, float minBound_0, float maxBound_0)
{

#line 9353
    return (F32_min(((F32_max((x_0), (minBound_0)))), (maxBound_0)));
}


#line 40 "versorc_slang/spectral_align_batch.slang"
__device__ __shared__ FixedArray<float, 64>  s_diff_0;


#line 41
__device__ __shared__ FixedArray<float, 64>  s_ref_0;

struct InterpWeights_0
{
    float wa_0;
    float wb_0;
    uint linear_mode_0;
};


#line 49
static __device__ InterpWeights_0 compute_interp_weights_0(float alpha_0, uint interp_mode_0, float na_sq_0, float nb_sq_0, float dot_ab_0)
{

#line 56
    InterpWeights_0 w_0;
    float _S1 = 1.0f - alpha_0;

#line 57
    (&w_0)->wa_0 = _S1;
    (&w_0)->wb_0 = alpha_0;
    (&w_0)->linear_mode_0 = 1U;

#line 59
    bool _S2;

    if(interp_mode_0 == 0U)
    {

#line 61
        _S2 = true;

#line 61
    }
    else
    {

#line 61
        _S2 = alpha_0 <= 0.0f;

#line 61
    }

#line 61
    if(_S2)
    {

#line 61
        _S2 = true;

#line 61
    }
    else
    {

#line 61
        _S2 = alpha_0 >= 1.0f;

#line 61
    }

#line 61
    if(_S2)
    {

#line 62
        if(alpha_0 <= 0.0f)
        {

#line 63
            (&w_0)->wa_0 = 1.0f;
            (&w_0)->wb_0 = 0.0f;

#line 62
        }
        else
        {
            if(alpha_0 >= 1.0f)
            {

#line 66
                (&w_0)->wa_0 = 0.0f;
                (&w_0)->wb_0 = 1.0f;

#line 65
            }

#line 62
        }

#line 69
        return w_0;
    }

    if(na_sq_0 <= 0.0f)
    {

#line 72
        _S2 = true;

#line 72
    }
    else
    {

#line 72
        _S2 = nb_sq_0 <= 0.0f;

#line 72
    }

#line 72
    if(_S2)
    {

#line 73
        return w_0;
    }

    float na_0 = (F32_sqrt((na_sq_0)));
    float nb_0 = (F32_sqrt((nb_sq_0)));
    float r_interp_0 = (F32_exp((_S1 * (F32_log((na_0))) + alpha_0 * (F32_log((nb_0))))));
    float cos_t_0 = clamp_0(dot_ab_0 / (na_0 * nb_0), -1.0f, 1.0f);
    float theta_0 = (F32_acos((cos_t_0)));

    if(theta_0 < 0.00009999999747379f)
    {
        float va_0 = _S1 / na_0;
        float vb_0 = alpha_0 / nb_0;

        float scale_0 = r_interp_0 / (F32_sqrt(((F32_max((va_0 * va_0 * na_sq_0 + vb_0 * vb_0 * nb_sq_0 + 2.0f * va_0 * vb_0 * dot_ab_0), (1.00000000317107685e-30f))))));
        (&w_0)->wa_0 = va_0 * scale_0;
        (&w_0)->wb_0 = vb_0 * scale_0;
        (&w_0)->linear_mode_0 = 0U;

#line 82
    }
    else
    {

#line 91
        if(cos_t_0 < -0.99000000953674316f)
        {

#line 92
            return w_0;
        }
        else
        {

#line 94
            float sin_t_0 = (F32_sin((theta_0)));
            (&w_0)->wa_0 = r_interp_0 * ((F32_sin((_S1 * theta_0))) / sin_t_0) / na_0;
            (&w_0)->wb_0 = r_interp_0 * ((F32_sin((alpha_0 * theta_0))) / sin_t_0) / nb_0;
            (&w_0)->linear_mode_0 = 0U;

#line 91
        }

#line 82
    }

#line 99
    return w_0;
}


#line 27
struct SpectralAlignPushConstants_0
{
    uint n_a_0;
    uint n_b_0;
    uint param0_0;
    uint param1_0;
    float alpha_1;
    uint op_code_0;
    uint interp_mode_1;
    uint flags_0;
};


#line 102
static __device__ void run_spectral_align_batch_0(uint idx_0, uint ltid_0, uint gid_0, SpectralAlignPushConstants_0 * params_0, StructuredBuffer<float> a_buf_0, StructuredBuffer<float> b_buf_0, RWStructuredBuffer<float> out_buf_0)
{

#line 109
    uint _S3 = params_0->op_code_0;

#line 109
    uint stride_0;

#line 109
    float d2_0;

#line 109
    float r2_0;

    if((params_0->op_code_0) == 3U)
    {

        if(idx_0 < (params_0->n_a_0))
        {

#line 114
            float _S4 = __ldg((&(a_buf_0)[idx_0]));

#line 114
            float _S5 = __ldg((&(b_buf_0)[idx_0]));


            float diff_0 = _S4 - _S5;

            float _S6 = _S4 * _S4;

#line 119
            d2_0 = diff_0 * diff_0;

#line 119
            r2_0 = _S6;

#line 114
        }
        else
        {

#line 114
            d2_0 = 0.0f;

#line 114
            r2_0 = 0.0f;

#line 114
        }

#line 121
        (*&s_diff_0)[ltid_0] = d2_0;
        (*&s_ref_0)[ltid_0] = r2_0;
        __syncthreads();

#line 123
        stride_0 = 32U;

        for(;;)
        {

#line 125
            if(stride_0 > 0U)
            {
            }
            else
            {

#line 125
                break;
            }

#line 126
            if(ltid_0 < stride_0)
            {

#line 127
                uint _S7 = ltid_0 + stride_0;

#line 127
                (*&s_diff_0)[ltid_0] = (*&s_diff_0)[ltid_0] + (*&s_diff_0)[_S7];
                (*&s_ref_0)[ltid_0] = (*&s_ref_0)[ltid_0] + (*&s_ref_0)[_S7];

#line 126
            }



            __syncthreads();

#line 125
            stride_0 = stride_0 >> 1U;

#line 125
        }

#line 132
        if(ltid_0 == 0U)
        {

#line 133
            uint _S8 = gid_0 * 2U;

#line 133
            *(&(out_buf_0)[_S8]) = (*&s_diff_0)[int(0)];
            *(&(out_buf_0)[_S8 + 1U]) = (*&s_ref_0)[int(0)];

#line 132
        }



        return;
    }

#line 136
    float acc_0;

#line 136
    float h_0;

#line 136
    bool _S9;


    if(_S3 == 0U)
    {

#line 139
        uint _S10 = params_0->n_a_0;

#line 139
        uint _S11 = params_0->n_b_0;

#line 139
        uint _S12 = params_0->param0_0;

#line 139
        uint _S13 = params_0->param1_0;

#line 145
        if(idx_0 >= (params_0->n_a_0 * params_0->n_b_0))
        {

#line 145
            _S9 = true;

#line 145
        }
        else
        {

#line 145
            _S9 = _S13 == 0U;

#line 145
        }

#line 145
        if(_S9)
        {

#line 145
            _S9 = true;

#line 145
        }
        else
        {

#line 145
            _S9 = _S12 == 0U;

#line 145
        }

#line 145
        if(_S9)
        {

#line 146
            return;
        }
        uint r_0 = idx_0 / _S11;
        uint c_0 = idx_0 % _S11;
        uint _S14 = c_0 / _S13;
        uint _S15 = c_0 % _S13;
        uint _S16 = r_0 * _S12;

#line 152
        uint _S17 = _S12 + _S16;

#line 152
        float _S18 = params_0->alpha_1;


        float _S19 = 1.0f - params_0->alpha_1;

        if((params_0->interp_mode_1) == 1U)
        {

#line 157
            _S9 = _S18 > 0.0f;

#line 157
        }
        else
        {

#line 157
            _S9 = false;

#line 157
        }

#line 157
        if(_S9)
        {

#line 157
            _S9 = _S18 < 1.0f;

#line 157
        }
        else
        {

#line 157
            _S9 = false;

#line 157
        }

#line 157
        if(_S9)
        {

#line 157
            stride_0 = 0U;

#line 157
            d2_0 = 0.0f;

#line 157
            r2_0 = 0.0f;

#line 157
            acc_0 = 0.0f;



            for(;;)
            {

#line 161
                if(stride_0 < _S12)
                {
                }
                else
                {

#line 161
                    break;
                }

#line 161
                float _S20 = __ldg((&(a_buf_0)[_S17 + stride_0]));

#line 161
                float _S21 = __ldg((&(b_buf_0)[_S16 + stride_0]));


                float na_sq_1 = d2_0 + _S20 * _S20;
                float nb_sq_1 = r2_0 + _S21 * _S21;
                float dot_ab_1 = acc_0 + _S20 * _S21;

#line 161
                stride_0 = stride_0 + 1U;

#line 161
                d2_0 = na_sq_1;

#line 161
                r2_0 = nb_sq_1;

#line 161
                acc_0 = dot_ab_1;

#line 161
            }

#line 168
            InterpWeights_0 w_1 = compute_interp_weights_0(_S18, 1U, d2_0, r2_0, acc_0);

#line 168
            d2_0 = w_1.wa_0;

#line 168
            r2_0 = w_1.wb_0;

#line 157
        }
        else
        {

#line 171
            if(_S18 <= 0.0f)
            {

#line 171
                d2_0 = 1.0f;

#line 171
                r2_0 = 0.0f;

#line 171
            }
            else
            {
                if(_S18 >= 1.0f)
                {

#line 174
                    d2_0 = 0.0f;

#line 174
                    r2_0 = 1.0f;

#line 174
                }
                else
                {

#line 174
                    d2_0 = _S19;

#line 174
                    r2_0 = _S18;

#line 174
                }

#line 171
            }

#line 157
        }

#line 157
        stride_0 = 0U;

#line 157
        acc_0 = 0.0f;

#line 180
        for(;;)
        {

#line 180
            if(stride_0 < _S12)
            {
            }
            else
            {

#line 180
                break;
            }

#line 180
            float _S22 = __ldg((&(a_buf_0)[stride_0]));
            uint mode_idx_0 = uint(_S22 + 0.5f);
            uint _S23 = mode_idx_0 / _S13;

#line 182
            if(_S23 != _S14)
            {

#line 183
                stride_0 = stride_0 + 1U;

#line 180
                continue;
            }



            uint local_idx_0 = mode_idx_0 % _S13;

            if(((U32_countbits((_S15 & local_idx_0))) & 1U) == 0U)
            {

#line 187
                h_0 = 1.0f;

#line 187
            }
            else
            {

#line 187
                h_0 = -1.0f;

#line 187
            }

#line 187
            float _S24 = __ldg((&(a_buf_0)[_S17 + stride_0]));
            float _S25 = d2_0 * _S24;

#line 188
            float _S26 = __ldg((&(b_buf_0)[_S16 + stride_0]));

#line 188
            acc_0 = acc_0 + (_S25 + r2_0 * _S26) * h_0;

#line 180
            stride_0 = stride_0 + 1U;

#line 180
        }

#line 191
        float scale_1 = (F32_rsqrt((float(_S13))));
        if(((params_0->flags_0) & 1U) != 0U)
        {

#line 192
            float _S27 = __ldg((&(b_buf_0)[_S10 * _S12 + c_0]));

#line 192
            h_0 = _S27;

#line 192
        }
        else
        {

#line 192
            h_0 = 1.0f;

#line 192
        }
        *(&(out_buf_0)[idx_0]) = acc_0 * scale_1 * h_0;

#line 139
    }
    else
    {

#line 194
        if(_S3 == 1U)
        {

#line 194
            uint _S28 = params_0->n_a_0;

#line 194
            uint _S29 = params_0->n_b_0;

#line 194
            uint _S30 = params_0->param0_0;

#line 194
            uint _S31 = params_0->param1_0;

#line 200
            if(idx_0 >= (params_0->n_a_0 * params_0->n_b_0))
            {

#line 200
                _S9 = true;

#line 200
            }
            else
            {

#line 200
                _S9 = _S30 == 0U;

#line 200
            }

#line 200
            if(_S9)
            {

#line 200
                _S9 = true;

#line 200
            }
            else
            {

#line 200
                _S9 = _S31 == 0U;

#line 200
            }

#line 200
            if(_S9)
            {

#line 201
                return;
            }
            uint r_1 = idx_0 / _S29;
            uint c_1 = idx_0 % _S29;
            uint _S32 = _S30 * _S31;

#line 205
            float _S33 = params_0->alpha_1;

            float _S34 = 1.0f - params_0->alpha_1;

            if((params_0->interp_mode_1) == 1U)
            {

#line 209
                _S9 = _S33 > 0.0f;

#line 209
            }
            else
            {

#line 209
                _S9 = false;

#line 209
            }

#line 209
            if(_S9)
            {

#line 209
                _S9 = _S33 < 1.0f;

#line 209
            }
            else
            {

#line 209
                _S9 = false;

#line 209
            }

#line 209
            if(_S9)
            {

#line 209
                stride_0 = 0U;

#line 209
                d2_0 = 0.0f;

#line 209
                r2_0 = 0.0f;

#line 209
                acc_0 = 0.0f;



                for(;;)
                {

#line 213
                    if(stride_0 < _S32)
                    {
                    }
                    else
                    {

#line 213
                        break;
                    }

#line 213
                    float _S35 = __ldg((&(a_buf_0)[stride_0]));

#line 213
                    float _S36 = __ldg((&(b_buf_0)[stride_0]));


                    float na_sq_2 = d2_0 + _S35 * _S35;
                    float nb_sq_2 = r2_0 + _S36 * _S36;
                    float dot_ab_2 = acc_0 + _S35 * _S36;

#line 213
                    stride_0 = stride_0 + 1U;

#line 213
                    d2_0 = na_sq_2;

#line 213
                    r2_0 = nb_sq_2;

#line 213
                    acc_0 = dot_ab_2;

#line 213
                }

#line 220
                InterpWeights_0 w_2 = compute_interp_weights_0(_S33, 1U, d2_0, r2_0, acc_0);

#line 220
                d2_0 = w_2.wa_0;

#line 220
                r2_0 = w_2.wb_0;

#line 209
            }
            else
            {

#line 223
                if(_S33 <= 0.0f)
                {

#line 223
                    d2_0 = 1.0f;

#line 223
                    r2_0 = 0.0f;

#line 223
                }
                else
                {
                    if(_S33 >= 1.0f)
                    {

#line 226
                        d2_0 = 0.0f;

#line 226
                        r2_0 = 1.0f;

#line 226
                    }
                    else
                    {

#line 226
                        d2_0 = _S34;

#line 226
                        r2_0 = _S33;

#line 226
                    }

#line 223
                }

#line 209
            }

#line 231
            float _S37 = float(_S28);

#line 231
            float _S38 = (F32_rsqrt((_S37)));
            float _S39 = (F32_sqrt((2.0f / _S37)));
            float _S40 = float(_S29);

#line 233
            float _S41 = (F32_rsqrt((_S40)));
            float _S42 = (F32_sqrt((2.0f / _S40)));
            float _S43 = 3.14159274101257324f / _S37 * (float(r_1) + 0.5f);
            float _S44 = 3.14159274101257324f / _S40 * (float(c_1) + 0.5f);

#line 236
            stride_0 = 0U;

#line 236
            acc_0 = 0.0f;


            for(;;)
            {

#line 239
                if(stride_0 < _S30)
                {
                }
                else
                {

#line 239
                    break;
                }

#line 240
                if(stride_0 == 0U)
                {

#line 240
                    h_0 = _S38;

#line 240
                }
                else
                {

#line 240
                    h_0 = _S39;

#line 240
                }

#line 240
                float br_0 = h_0 * (F32_cos((_S43 * float(stride_0))));

                uint _S45 = stride_0 * _S31;

#line 242
                uint n_0 = 0U;

#line 242
                float inner_0 = 0.0f;
                for(;;)
                {

#line 243
                    if(n_0 < _S31)
                    {
                    }
                    else
                    {

#line 243
                        break;
                    }

#line 243
                    float _S46;
                    if(n_0 == 0U)
                    {

#line 244
                        _S46 = _S41;

#line 244
                    }
                    else
                    {

#line 244
                        _S46 = _S42;

#line 244
                    }

#line 244
                    float bc_0 = _S46 * (F32_cos((_S44 * float(n_0))));
                    uint _S47 = _S45 + n_0;

#line 245
                    float _S48 = __ldg((&(a_buf_0)[_S47]));

#line 245
                    float _S49 = d2_0 * _S48;

#line 245
                    float _S50 = __ldg((&(b_buf_0)[_S47]));
                    float inner_1 = inner_0 + (_S49 + r2_0 * _S50) * bc_0;

#line 243
                    n_0 = n_0 + 1U;

#line 243
                    inner_0 = inner_1;

#line 243
                }

#line 248
                float acc_1 = acc_0 + br_0 * inner_0;

#line 239
                stride_0 = stride_0 + 1U;

#line 239
                acc_0 = acc_1;

#line 239
            }

#line 250
            *(&(out_buf_0)[idx_0]) = acc_0;

#line 194
        }
        else
        {

#line 251
            if(_S3 == 2U)
            {

#line 251
                uint _S51 = params_0->n_b_0;

#line 251
                uint _S52 = params_0->param0_0;

#line 256
                if(idx_0 >= (params_0->n_a_0 * params_0->param0_0))
                {

#line 257
                    return;
                }
                uint row_0 = idx_0 / _S52;
                uint _S53 = idx_0 % _S52;
                uint _S54 = row_0 * _S51;

#line 261
                stride_0 = 0U;

#line 261
                d2_0 = 0.0f;

                for(;;)
                {

#line 263
                    if(stride_0 < _S51)
                    {
                    }
                    else
                    {

#line 263
                        break;
                    }

#line 263
                    float _S55 = __ldg((&(a_buf_0)[_S54 + stride_0]));

#line 263
                    float _S56 = __ldg((&(b_buf_0)[stride_0 * _S52 + _S53]));
                    float acc_2 = d2_0 + _S55 * _S56;

#line 263
                    stride_0 = stride_0 + 1U;

#line 263
                    d2_0 = acc_2;

#line 263
                }


                *(&(out_buf_0)[idx_0]) = d2_0;

#line 251
            }

#line 194
        }

#line 139
    }

#line 268
    return;
}



extern "C" __global__ void versorc_spectral_align_batch(SpectralAlignPushConstants_0 params_1, StructuredBuffer<float> a_buf_1, StructuredBuffer<float> b_buf_1, RWStructuredBuffer<float> out_buf_1)
{

#line 282
    uint _S57 = (blockIdx * blockDim + threadIdx).x;

#line 282
    uint _S58 = threadIdx.x;

#line 282
    uint _S59 = blockIdx.x;

#line 282
    SpectralAlignPushConstants_0 _S60 = params_1;

#line 282
    run_spectral_align_batch_0(_S57, _S58, _S59, &_S60, a_buf_1, b_buf_1, out_buf_1);
    return;
}

