

#line 24 "versorc_slang/manifold_grid_batch.slang"
static __device__ float mg_nan_0()
{

#line 25
    return (U32_asfloat((2143289344U)));
}


#line 32
static __device__ bool mg_scalar_finite_0(int r_0, int c_0, uint rows_0, uint cols_0, StructuredBuffer<float> in_buf_0, float * val_0)
{

#line 38
    bool _S1;

    if(r_0 < int(0))
    {

#line 40
        _S1 = true;

#line 40
    }
    else
    {

#line 40
        _S1 = c_0 < int(0);

#line 40
    }

#line 40
    if(_S1)
    {

#line 40
        _S1 = true;

#line 40
    }
    else
    {

#line 40
        _S1 = r_0 >= int(rows_0);

#line 40
    }

#line 40
    if(_S1)
    {

#line 40
        _S1 = true;

#line 40
    }
    else
    {

#line 40
        _S1 = c_0 >= int(cols_0);

#line 40
    }

#line 40
    if(_S1)
    {

#line 41
        *val_0 = 0.0f;
        return false;
    }

#line 42
    float _S2 = __ldg((&(in_buf_0)[uint(r_0) * cols_0 + uint(c_0)]));


    if(!(F32_isfinite((_S2))))
    {

#line 46
        *val_0 = 0.0f;
        return false;
    }
    *val_0 = _S2;
    return true;
}

static __device__ bool mg_cell_finite_0(int r_1, int c_1, uint rows_1, uint cols_1, uint dim_0, StructuredBuffer<float> in_buf_1)
{

#line 59
    bool _S3;

    if(r_1 < int(0))
    {

#line 61
        _S3 = true;

#line 61
    }
    else
    {

#line 61
        _S3 = c_1 < int(0);

#line 61
    }

#line 61
    if(_S3)
    {

#line 61
        _S3 = true;

#line 61
    }
    else
    {

#line 61
        _S3 = r_1 >= int(rows_1);

#line 61
    }

#line 61
    if(_S3)
    {

#line 61
        _S3 = true;

#line 61
    }
    else
    {

#line 61
        _S3 = c_1 >= int(cols_1);

#line 61
    }

#line 61
    if(_S3)
    {

#line 62
        return false;
    }
    uint _S4 = (uint(r_1) * cols_1 + uint(c_1)) * dim_0;

#line 64
    uint d_0 = 0U;
    for(;;)
    {

#line 65
        if(d_0 < dim_0)
        {
        }
        else
        {

#line 65
            break;
        }

#line 65
        float _S5 = __ldg((&(in_buf_1)[_S4 + d_0]));
        if(!(F32_isfinite((_S5))))
        {

#line 67
            return false;
        }

#line 65
        d_0 = d_0 + 1U;

#line 65
    }

#line 70
    return true;
}


#line 28
static __device__ float mg_inf_0()
{

#line 29
    return (U32_asfloat((2139095040U)));
}


#line 13
struct ManifoldGridPushConstants_0
{
    uint rows_2;
    uint cols_2;
    uint dim_1;
    uint op_code_0;
    float dr_0;
    float dc_0;
    uint _pad0_0;
    uint _pad1_0;
};


#line 73
static __device__ void run_manifold_grid_batch_0(uint idx_0, ManifoldGridPushConstants_0 * params_0, StructuredBuffer<float> in_buf_2, RWStructuredBuffer<float> out_buf_0)
{


    uint _S6 = params_0->rows_2;

#line 77
    uint _S7 = params_0->cols_2;


    if(idx_0 >= (params_0->rows_2 * params_0->cols_2))
    {

#line 81
        return;
    }

    uint out4_0 = idx_0 * 4U;
    float nan_v_0 = mg_nan_0();
    uint _S8 = idx_0 / _S7;

#line 86
    int r_2 = int(_S8);
    uint _S9 = idx_0 % _S7;

#line 87
    int c_2 = int(_S9);

#line 87
    uint _S10 = params_0->op_code_0;

#line 87
    bool central_r_0;

#line 87
    bool central_c_0;

#line 87
    float d_r_0;

#line 87
    float d_rr_0;

#line 87
    float d_c_0;

#line 87
    float d_cc_0;

#line 87
    float d_rc_0;

    if((params_0->op_code_0) == 0U)
    {

#line 90
        float center_0 = 0.0f;
        bool _S11 = mg_scalar_finite_0(r_2, c_2, _S6, _S7, in_buf_2, &center_0);

#line 91
        if(!_S11)
        {

#line 92
            *(&(out_buf_0)[out4_0]) = nan_v_0;
            *(&(out_buf_0)[out4_0 + 1U]) = nan_v_0;
            *(&(out_buf_0)[out4_0 + 2U]) = nan_v_0;
            *(&(out_buf_0)[out4_0 + 3U]) = 0.0f;
            return;
        }

        float inv_dr_0 = 1.0f / params_0->dr_0;
        float inv_dc_0 = 1.0f / params_0->dc_0;
        float inv_dr2_0 = inv_dr_0 * inv_dr_0;
        float inv_dc2_0 = inv_dc_0 * inv_dc_0;
        float inv_4drdc_0 = 0.25f * inv_dr_0 * inv_dc_0;

        float rm_0 = 0.0f;

#line 105
        float rp_0 = 0.0f;

#line 105
        float cm_0 = 0.0f;

#line 105
        float cp_0 = 0.0f;
        int _S12 = r_2 - int(1);

#line 106
        bool has_rm_0 = mg_scalar_finite_0(_S12, c_2, _S6, _S7, in_buf_2, &rm_0);
        int _S13 = r_2 + int(1);

#line 107
        bool has_rp_0 = mg_scalar_finite_0(_S13, c_2, _S6, _S7, in_buf_2, &rp_0);
        int _S14 = c_2 - int(1);

#line 108
        bool has_cm_0 = mg_scalar_finite_0(r_2, _S14, _S6, _S7, in_buf_2, &cm_0);
        int _S15 = c_2 + int(1);

#line 109
        bool has_cp_0 = mg_scalar_finite_0(r_2, _S15, _S6, _S7, in_buf_2, &cp_0);

#line 114
        if(has_rm_0)
        {

#line 114
            central_r_0 = has_rp_0;

#line 114
        }
        else
        {

#line 114
            central_r_0 = false;

#line 114
        }

#line 114
        if(central_r_0)
        {
            float _S16 = (rp_0 - 2.0f * center_0 + rm_0) * inv_dr2_0;

#line 116
            d_r_0 = 0.5f * (rp_0 - rm_0) * inv_dr_0;

#line 116
            d_rr_0 = _S16;

#line 116
            central_r_0 = true;

#line 114
        }
        else
        {

            if(has_rp_0)
            {

#line 118
                d_r_0 = (rp_0 - center_0) * inv_dr_0;

#line 118
            }
            else
            {

#line 120
                if(has_rm_0)
                {

#line 120
                    d_r_0 = (center_0 - rm_0) * inv_dr_0;

#line 120
                }
                else
                {

#line 120
                    d_r_0 = nan_v_0;

#line 120
                }

#line 118
            }

#line 118
            d_rr_0 = nan_v_0;

#line 118
            central_r_0 = false;

#line 114
        }

#line 127
        if(has_cm_0)
        {

#line 127
            central_c_0 = has_cp_0;

#line 127
        }
        else
        {

#line 127
            central_c_0 = false;

#line 127
        }

#line 127
        if(central_c_0)
        {
            float _S17 = (cp_0 - 2.0f * center_0 + cm_0) * inv_dc2_0;

#line 129
            d_c_0 = 0.5f * (cp_0 - cm_0) * inv_dc_0;

#line 129
            d_cc_0 = _S17;

#line 129
            central_c_0 = true;

#line 127
        }
        else
        {

            if(has_cp_0)
            {

#line 131
                d_c_0 = (cp_0 - center_0) * inv_dc_0;

#line 131
            }
            else
            {

#line 133
                if(has_cm_0)
                {

#line 133
                    d_c_0 = (center_0 - cm_0) * inv_dc_0;

#line 133
                }
                else
                {

#line 133
                    d_c_0 = nan_v_0;

#line 133
                }

#line 131
            }

#line 131
            d_cc_0 = nan_v_0;

#line 131
            central_c_0 = false;

#line 127
        }

#line 137
        float pp_0 = 0.0f;

#line 137
        float pm_0 = 0.0f;

#line 137
        float mp_0 = 0.0f;

#line 137
        float mm_0 = 0.0f;

        bool _S18 = mg_scalar_finite_0(_S13, _S15, _S6, _S7, in_buf_2, &pp_0);

#line 139
        bool has_diag_0;

#line 139
        if(_S18)
        {

#line 140
            bool _S19 = mg_scalar_finite_0(_S13, _S14, _S6, _S7, in_buf_2, &pm_0);

#line 140
            has_diag_0 = _S19;

#line 139
        }
        else
        {

#line 139
            has_diag_0 = false;

#line 139
        }
        if(has_diag_0)
        {

#line 141
            bool _S20 = mg_scalar_finite_0(_S12, _S15, _S6, _S7, in_buf_2, &mp_0);

#line 141
            has_diag_0 = _S20;

#line 140
        }
        else
        {

#line 140
            has_diag_0 = false;

#line 140
        }
        if(has_diag_0)
        {

#line 142
            bool _S21 = mg_scalar_finite_0(_S12, _S14, _S6, _S7, in_buf_2, &mm_0);

#line 142
            has_diag_0 = _S21;

#line 141
        }
        else
        {

#line 141
            has_diag_0 = false;

#line 141
        }

        if(has_diag_0)
        {

#line 143
            d_rc_0 = (pp_0 - pm_0 - mp_0 + mm_0) * inv_4drdc_0;

#line 143
        }
        else
        {

#line 143
            d_rc_0 = nan_v_0;

#line 143
        }

        bool _S22 = (F32_isfinite((d_r_0)));

#line 145
        if(_S22)
        {

#line 145
            has_diag_0 = (F32_isfinite((d_c_0)));

#line 145
        }
        else
        {

#line 145
            has_diag_0 = false;

#line 145
        }

#line 145
        float grad_norm_0;

#line 145
        if(has_diag_0)
        {

#line 145
            grad_norm_0 = (F32_sqrt((d_r_0 * d_r_0 + d_c_0 * d_c_0)));

#line 145
        }
        else
        {

#line 145
            grad_norm_0 = nan_v_0;

#line 145
        }


        if(_S22)
        {

#line 148
            has_diag_0 = (F32_isfinite((d_c_0)));

#line 148
        }
        else
        {

#line 148
            has_diag_0 = false;

#line 148
        }

#line 148
        if(has_diag_0)
        {

#line 148
            has_diag_0 = (F32_isfinite((d_rr_0)));

#line 148
        }
        else
        {

#line 148
            has_diag_0 = false;

#line 148
        }

#line 148
        if(has_diag_0)
        {

#line 148
            has_diag_0 = (F32_isfinite((d_rc_0)));

#line 148
        }
        else
        {

#line 148
            has_diag_0 = false;

#line 148
        }

#line 148
        if(has_diag_0)
        {

#line 148
            has_diag_0 = (F32_isfinite((d_cc_0)));

#line 148
        }
        else
        {

#line 148
            has_diag_0 = false;

#line 148
        }

#line 148
        float gk_0;

#line 148
        float mh_0;

#line 148
        if(has_diag_0)
        {
            float pc2_0 = d_c_0 * d_c_0;
            float _S23 = 1.0f + d_r_0 * d_r_0;

#line 151
            float det_i_0 = _S23 + pc2_0;


            float _S24 = (_S23 * d_cc_0 - 2.0f * d_r_0 * d_c_0 * d_rc_0 + (1.0f + pc2_0) * d_rr_0) / (2.0f * det_i_0 * (F32_sqrt((det_i_0))));

#line 154
            gk_0 = (d_rr_0 * d_cc_0 - d_rc_0 * d_rc_0) / (det_i_0 * det_i_0);

#line 154
            mh_0 = _S24;

#line 148
        }
        else
        {

#line 148
            gk_0 = nan_v_0;

#line 148
            mh_0 = nan_v_0;

#line 148
        }

#line 157
        *(&(out_buf_0)[out4_0]) = gk_0;
        *(&(out_buf_0)[out4_0 + 1U]) = mh_0;
        *(&(out_buf_0)[out4_0 + 2U]) = grad_norm_0;
        float * _S25 = (&(out_buf_0)[out4_0 + 3U]);

#line 160
        if(central_r_0)
        {

#line 160
            central_r_0 = central_c_0;

#line 160
        }
        else
        {

#line 160
            central_r_0 = false;

#line 160
        }

#line 160
        if(central_r_0)
        {

#line 160
            d_r_0 = 1.0f;

#line 160
        }
        else
        {

#line 160
            d_r_0 = 0.0f;

#line 160
        }

#line 160
        *_S25 = d_r_0;
        return;
    }

    bool _S26 = _S10 == 1U;

#line 164
    if(_S26)
    {

#line 164
        central_r_0 = true;

#line 164
    }
    else
    {

#line 164
        central_r_0 = _S10 == 2U;

#line 164
    }

#line 164
    if(central_r_0)
    {

#line 164
        uint _S27 = params_0->dim_1;
        if(!mg_cell_finite_0(r_2, c_2, _S6, _S7, params_0->dim_1, in_buf_2))
        {

#line 166
            *(&(out_buf_0)[out4_0]) = nan_v_0;
            *(&(out_buf_0)[out4_0 + 1U]) = nan_v_0;
            *(&(out_buf_0)[out4_0 + 2U]) = nan_v_0;
            *(&(out_buf_0)[out4_0 + 3U]) = nan_v_0;
            return;
        }

        int _S28 = r_2 - int(1);

#line 173
        bool has_rm_1 = mg_cell_finite_0(_S28, c_2, _S6, _S7, _S27, in_buf_2);
        int _S29 = r_2 + int(1);

#line 174
        bool has_rp_1 = mg_cell_finite_0(_S29, c_2, _S6, _S7, _S27, in_buf_2);
        int _S30 = c_2 - int(1);

#line 175
        bool has_cm_1 = mg_cell_finite_0(r_2, _S30, _S6, _S7, _S27, in_buf_2);
        int _S31 = c_2 + int(1);

#line 176
        bool has_cp_1 = mg_cell_finite_0(r_2, _S31, _S6, _S7, _S27, in_buf_2);

        if(has_rm_1)
        {

#line 178
            central_r_0 = true;

#line 178
        }
        else
        {

#line 178
            central_r_0 = has_rp_1;

#line 178
        }
        if(has_cm_1)
        {

#line 179
            central_c_0 = true;

#line 179
        }
        else
        {

#line 179
            central_c_0 = has_cp_1;

#line 179
        }
        if(!central_r_0)
        {

#line 180
            central_r_0 = true;

#line 180
        }
        else
        {

#line 180
            central_r_0 = !central_c_0;

#line 180
        }

#line 180
        if(central_r_0)
        {

#line 181
            *(&(out_buf_0)[out4_0]) = nan_v_0;
            *(&(out_buf_0)[out4_0 + 1U]) = nan_v_0;
            *(&(out_buf_0)[out4_0 + 2U]) = nan_v_0;
            *(&(out_buf_0)[out4_0 + 3U]) = nan_v_0;
            return;
        }

        float _S32 = 1.0f / params_0->dr_0;
        float _S33 = 1.0f / params_0->dc_0;

        uint _S34 = idx_0 * _S27;
        uint _S35 = uint(c_2);

#line 192
        uint _S36 = (uint((I32_max((_S28), (int(0))))) * _S7 + _S35) * _S27;
        uint _S37 = (uint((I32_min((_S29), (int(_S6) - int(1))))) * _S7 + _S35) * _S27;
        uint _S38 = uint(r_2) * _S7;

#line 194
        uint _S39 = (_S38 + uint((I32_max((_S30), (int(0)))))) * _S27;
        uint _S40 = (_S38 + uint((I32_min((_S31), (int(_S7) - int(1)))))) * _S27;

#line 195
        uint d_1 = 0U;

#line 195
        d_r_0 = 0.0f;

#line 195
        d_rr_0 = 0.0f;

#line 195
        d_c_0 = 0.0f;

#line 200
        for(;;)
        {

#line 200
            if(d_1 < _S27)
            {
            }
            else
            {

#line 200
                break;
            }

#line 200
            float _S41 = __ldg((&(in_buf_2)[_S34 + d_1]));


            if(has_rm_1)
            {

#line 203
                central_r_0 = has_rp_1;

#line 203
            }
            else
            {

#line 203
                central_r_0 = false;

#line 203
            }

#line 203
            if(central_r_0)
            {

#line 203
                float _S42 = __ldg((&(in_buf_2)[_S37 + d_1]));

#line 203
                float _S43 = __ldg((&(in_buf_2)[_S36 + d_1]));

#line 203
                d_cc_0 = 0.5f * (_S42 - _S43) * _S32;

#line 203
            }
            else
            {

#line 205
                if(has_rp_1)
                {

#line 205
                    float _S44 = __ldg((&(in_buf_2)[_S37 + d_1]));

#line 205
                    d_cc_0 = (_S44 - _S41) * _S32;

#line 205
                }
                else
                {

#line 205
                    float _S45 = __ldg((&(in_buf_2)[_S36 + d_1]));

#line 205
                    d_cc_0 = (_S41 - _S45) * _S32;

#line 205
                }

#line 203
            }

#line 212
            if(has_cm_1)
            {

#line 212
                central_c_0 = has_cp_1;

#line 212
            }
            else
            {

#line 212
                central_c_0 = false;

#line 212
            }

#line 212
            if(central_c_0)
            {

#line 212
                float _S46 = __ldg((&(in_buf_2)[_S40 + d_1]));

#line 212
                float _S47 = __ldg((&(in_buf_2)[_S39 + d_1]));

#line 212
                d_rc_0 = 0.5f * (_S46 - _S47) * _S33;

#line 212
            }
            else
            {

#line 214
                if(has_cp_1)
                {

#line 214
                    float _S48 = __ldg((&(in_buf_2)[_S40 + d_1]));

#line 214
                    d_rc_0 = (_S48 - _S41) * _S33;

#line 214
                }
                else
                {

#line 214
                    float _S49 = __ldg((&(in_buf_2)[_S39 + d_1]));

#line 214
                    d_rc_0 = (_S41 - _S49) * _S33;

#line 214
                }

#line 212
            }

#line 220
            float grr_0 = d_r_0 + d_cc_0 * d_cc_0;
            float grc_0 = d_rr_0 + d_cc_0 * d_rc_0;
            float gcc_0 = d_c_0 + d_rc_0 * d_rc_0;

#line 200
            d_1 = d_1 + 1U;

#line 200
            d_r_0 = grr_0;

#line 200
            d_rr_0 = grc_0;

#line 200
            d_c_0 = gcc_0;

#line 200
        }

#line 225
        float area_0 = (F32_sqrt(((F32_max((d_r_0 * d_c_0 - d_rr_0 * d_rr_0), (0.0f))))));
        if(_S26)
        {

#line 227
            *(&(out_buf_0)[out4_0]) = d_r_0;
            *(&(out_buf_0)[out4_0 + 1U]) = d_rr_0;
            *(&(out_buf_0)[out4_0 + 2U]) = d_c_0;
            *(&(out_buf_0)[out4_0 + 3U]) = area_0;

#line 226
        }
        else
        {



            float half_tr_0 = 0.5f * (d_r_0 + d_c_0);
            float half_diff_0 = 0.5f * (d_r_0 - d_c_0);
            float _S50 = (F32_max(((F32_abs((half_diff_0)))), ((F32_abs((d_rr_0))))));

            if(_S50 > 0.0f)
            {

#line 237
                float u_0 = half_diff_0 / _S50;
                float v_0 = d_rr_0 / _S50;

#line 238
                d_cc_0 = _S50 * (F32_sqrt((u_0 * u_0 + v_0 * v_0)));

#line 236
            }
            else
            {

#line 236
                d_cc_0 = 0.0f;

#line 236
            }

#line 241
            float _S51 = (F32_max((half_tr_0 + d_cc_0), (0.0f)));
            float _S52 = (F32_max((half_tr_0 - d_cc_0), (0.0f)));

            if(_S51 > 0.0f)
            {

#line 245
                if(_S52 <= (9.99999997475242708e-07f * _S51))
                {

#line 245
                    d_r_0 = mg_inf_0();

#line 245
                }
                else
                {

#line 245
                    d_r_0 = _S51 / _S52;

#line 245
                }

#line 245
                d_rc_0 = d_r_0;

#line 244
            }
            else
            {

#line 244
                d_rc_0 = nan_v_0;

#line 244
            }


            *(&(out_buf_0)[out4_0]) = area_0;
            *(&(out_buf_0)[out4_0 + 1U]) = _S52;
            *(&(out_buf_0)[out4_0 + 2U]) = _S51;
            *(&(out_buf_0)[out4_0 + 3U]) = d_rc_0;

#line 226
        }

#line 164
    }

#line 253
    return;
}



extern "C" __global__ void versorc_manifold_grid_batch(ManifoldGridPushConstants_0 params_1, StructuredBuffer<float> in_buf_3, RWStructuredBuffer<float> out_buf_1)
{

#line 264
    uint _S53 = (blockIdx * blockDim + threadIdx).x;

#line 264
    ManifoldGridPushConstants_0 _S54 = params_1;

#line 264
    run_manifold_grid_batch_0(_S53, &_S54, in_buf_3, out_buf_1);
    return;
}

