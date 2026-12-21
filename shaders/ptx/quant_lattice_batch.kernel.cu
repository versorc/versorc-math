

#line 15 "versorc_slang/quant_lattice_batch.slang"
static __device__ float round_half_away_0(float v_0)
{

#line 15
    float _S1;
    if(v_0 >= 0.0f)
    {

#line 16
        _S1 = (F32_floor((v_0 + 0.5f)));

#line 16
    }
    else
    {

#line 16
        _S1 = (F32_ceil((v_0 - 0.5f)));

#line 16
    }

#line 16
    return _S1;
}

static __device__ void project_d8_vec_0(FixedArray<float, 8>  * x_0, FixedArray<float, 8>  * out_d_0)
{

#line 26
    float rf_0 = round_half_away_0((*x_0)[int(0)]);

#line 20
    FixedArray<int, 8>  f_0;

#line 27
    int _S2 = int(rf_0);

#line 27
    f_0[int(0)] = _S2;

#line 21
    FixedArray<float, 8>  errs_0;

#line 28
    errs_0[int(0)] = (F32_abs(((*x_0)[int(0)] - rf_0)));

#line 26
    float rf_1 = round_half_away_0((*x_0)[int(1)]);
    int _S3 = int(rf_1);

#line 27
    f_0[int(1)] = _S3;
    errs_0[int(1)] = (F32_abs(((*x_0)[int(1)] - rf_1)));
    int sum_f_0 = _S2 + _S3;

#line 26
    float rf_2 = round_half_away_0((*x_0)[int(2)]);
    int _S4 = int(rf_2);

#line 27
    f_0[int(2)] = _S4;
    errs_0[int(2)] = (F32_abs(((*x_0)[int(2)] - rf_2)));
    int sum_f_1 = sum_f_0 + _S4;

#line 26
    float rf_3 = round_half_away_0((*x_0)[int(3)]);
    int _S5 = int(rf_3);

#line 27
    f_0[int(3)] = _S5;
    errs_0[int(3)] = (F32_abs(((*x_0)[int(3)] - rf_3)));
    int sum_f_2 = sum_f_1 + _S5;

#line 26
    float rf_4 = round_half_away_0((*x_0)[int(4)]);
    int _S6 = int(rf_4);

#line 27
    f_0[int(4)] = _S6;
    errs_0[int(4)] = (F32_abs(((*x_0)[int(4)] - rf_4)));
    int sum_f_3 = sum_f_2 + _S6;

#line 26
    float rf_5 = round_half_away_0((*x_0)[int(5)]);
    int _S7 = int(rf_5);

#line 27
    f_0[int(5)] = _S7;
    errs_0[int(5)] = (F32_abs(((*x_0)[int(5)] - rf_5)));
    int sum_f_4 = sum_f_3 + _S7;

#line 26
    float rf_6 = round_half_away_0((*x_0)[int(6)]);
    int _S8 = int(rf_6);

#line 27
    f_0[int(6)] = _S8;
    errs_0[int(6)] = (F32_abs(((*x_0)[int(6)] - rf_6)));
    int sum_f_5 = sum_f_4 + _S8;

#line 26
    float rf_7 = round_half_away_0((*x_0)[int(7)]);
    int _S9 = int(rf_7);

#line 27
    f_0[int(7)] = _S9;
    errs_0[int(7)] = (F32_abs(((*x_0)[int(7)] - rf_7)));



    if(((sum_f_5 + _S9) & int(1)) != int(0))
    {
        float _S10 = errs_0[int(0)];

#line 34
        float max_err_0;

#line 34
        int max_idx_0;


        if((errs_0[int(1)]) > errs_0[int(0)])
        {

#line 37
            max_err_0 = errs_0[int(1)];

#line 37
            max_idx_0 = int(1);

#line 37
        }
        else
        {

#line 37
            max_err_0 = _S10;

#line 37
            max_idx_0 = int(0);

#line 37
        }

#line 37
        if((errs_0[int(2)]) > max_err_0)
        {

#line 37
            max_err_0 = errs_0[int(2)];

#line 37
            max_idx_0 = int(2);

#line 37
        }
        else
        {

#line 37
        }

#line 37
        if((errs_0[int(3)]) > max_err_0)
        {

#line 37
            max_err_0 = errs_0[int(3)];

#line 37
            max_idx_0 = int(3);

#line 37
        }
        else
        {

#line 37
        }

#line 37
        if((errs_0[int(4)]) > max_err_0)
        {

#line 37
            max_err_0 = errs_0[int(4)];

#line 37
            max_idx_0 = int(4);

#line 37
        }
        else
        {

#line 37
        }

#line 37
        if((errs_0[int(5)]) > max_err_0)
        {

#line 37
            max_err_0 = errs_0[int(5)];

#line 37
            max_idx_0 = int(5);

#line 37
        }
        else
        {

#line 37
        }

#line 37
        if((errs_0[int(6)]) > max_err_0)
        {

#line 37
            max_err_0 = errs_0[int(6)];

#line 37
            max_idx_0 = int(6);

#line 37
        }
        else
        {

#line 37
        }

#line 37
        if((errs_0[int(7)]) > max_err_0)
        {

#line 37
            max_idx_0 = int(7);

#line 37
        }
        else
        {

#line 37
        }

#line 43
        if(((*x_0)[max_idx_0]) >= float(f_0[max_idx_0]))
        {

#line 44
            f_0[max_idx_0] = f_0[max_idx_0] + int(1);

#line 43
        }
        else
        {
            f_0[max_idx_0] = f_0[max_idx_0] - int(1);

#line 43
        }

#line 32
    }

#line 52
    (*out_d_0)[int(0)] = float(f_0[int(0)]);

#line 52
    (*out_d_0)[int(1)] = float(f_0[int(1)]);

#line 52
    (*out_d_0)[int(2)] = float(f_0[int(2)]);

#line 52
    (*out_d_0)[int(3)] = float(f_0[int(3)]);

#line 52
    (*out_d_0)[int(4)] = float(f_0[int(4)]);

#line 52
    (*out_d_0)[int(5)] = float(f_0[int(5)]);

#line 52
    (*out_d_0)[int(6)] = float(f_0[int(6)]);

#line 52
    (*out_d_0)[int(7)] = float(f_0[int(7)]);

    return;
}


#line 8
struct QuantLatticePushConstants_0
{
    uint num_elements_0;
    uint op_code_0;
    uint _pad0_0;
    uint _pad1_0;
};


#line 56
static __device__ void run_quant_lattice_batch_0(uint idx_0, QuantLatticePushConstants_0 * params_0, StructuredBuffer<float> in_buf_0, RWStructuredBuffer<float> out_buf_0)
{

#line 62
    if(idx_0 >= (params_0->num_elements_0))
    {

#line 63
        return;
    }

    uint _S11 = idx_0 * 8U;
    FixedArray<float, 8>  x_1;

#line 67
    float _S12 = __ldg((&(in_buf_0)[_S11]));


    x_1[int(0)] = _S12;

#line 70
    uint _S13 = _S11 + 1U;

#line 70
    float _S14 = __ldg((&(in_buf_0)[_S13]));

#line 70
    x_1[int(1)] = _S14;

#line 70
    uint _S15 = _S11 + 2U;

#line 70
    float _S16 = __ldg((&(in_buf_0)[_S15]));

#line 70
    x_1[int(2)] = _S16;

#line 70
    uint _S17 = _S11 + 3U;

#line 70
    float _S18 = __ldg((&(in_buf_0)[_S17]));

#line 70
    x_1[int(3)] = _S18;

#line 70
    uint _S19 = _S11 + 4U;

#line 70
    float _S20 = __ldg((&(in_buf_0)[_S19]));

#line 70
    x_1[int(4)] = _S20;

#line 70
    uint _S21 = _S11 + 5U;

#line 70
    float _S22 = __ldg((&(in_buf_0)[_S21]));

#line 70
    x_1[int(5)] = _S22;

#line 70
    uint _S23 = _S11 + 6U;

#line 70
    float _S24 = __ldg((&(in_buf_0)[_S23]));

#line 70
    x_1[int(6)] = _S24;

#line 70
    uint _S25 = _S11 + 7U;

#line 70
    float _S26 = __ldg((&(in_buf_0)[_S25]));

#line 70
    x_1[int(7)] = _S26;


    FixedArray<float, 8>  res_0;

#line 73
    uint _S27 = params_0->op_code_0;
    if((params_0->op_code_0) == 0U)
    {

#line 74
        FixedArray<float, 8>  _S28 = x_1;
        FixedArray<float, 8>  p1_0;

#line 75
        project_d8_vec_0(&_S28, &p1_0);
        FixedArray<float, 8>  shifted_0;

#line 81
        shifted_0[int(0)] = x_1[int(0)] - 0.5f;

#line 81
        shifted_0[int(1)] = x_1[int(1)] - 0.5f;

#line 81
        shifted_0[int(2)] = x_1[int(2)] - 0.5f;

#line 81
        shifted_0[int(3)] = x_1[int(3)] - 0.5f;

#line 81
        shifted_0[int(4)] = x_1[int(4)] - 0.5f;

#line 81
        shifted_0[int(5)] = x_1[int(5)] - 0.5f;

#line 81
        shifted_0[int(6)] = x_1[int(6)] - 0.5f;

#line 81
        shifted_0[int(7)] = x_1[int(7)] - 0.5f;

#line 81
        FixedArray<float, 8>  _S29 = shifted_0;

#line 77
        FixedArray<float, 8>  p2_0;

#line 77
        project_d8_vec_0(&_S29, &p2_0);

#line 88
        float _S30 = p2_0[int(0)] + 0.5f;

#line 88
        p2_0[int(0)] = _S30;
        float e1_0 = x_1[int(0)] - p1_0[int(0)];
        float e2_0 = x_1[int(0)] - _S30;
        float _S31 = e1_0 * e1_0;
        float _S32 = e2_0 * e2_0;

#line 88
        float _S33 = p2_0[int(1)] + 0.5f;

#line 88
        p2_0[int(1)] = _S33;
        float e1_1 = x_1[int(1)] - p1_0[int(1)];
        float e2_1 = x_1[int(1)] - _S33;
        float d1_0 = _S31 + e1_1 * e1_1;
        float d2_0 = _S32 + e2_1 * e2_1;

#line 88
        float _S34 = p2_0[int(2)] + 0.5f;

#line 88
        p2_0[int(2)] = _S34;
        float e1_2 = x_1[int(2)] - p1_0[int(2)];
        float e2_2 = x_1[int(2)] - _S34;
        float d1_1 = d1_0 + e1_2 * e1_2;
        float d2_1 = d2_0 + e2_2 * e2_2;

#line 88
        float _S35 = p2_0[int(3)] + 0.5f;

#line 88
        p2_0[int(3)] = _S35;
        float e1_3 = x_1[int(3)] - p1_0[int(3)];
        float e2_3 = x_1[int(3)] - _S35;
        float d1_2 = d1_1 + e1_3 * e1_3;
        float d2_2 = d2_1 + e2_3 * e2_3;

#line 88
        float _S36 = p2_0[int(4)] + 0.5f;

#line 88
        p2_0[int(4)] = _S36;
        float e1_4 = x_1[int(4)] - p1_0[int(4)];
        float e2_4 = x_1[int(4)] - _S36;
        float d1_3 = d1_2 + e1_4 * e1_4;
        float d2_3 = d2_2 + e2_4 * e2_4;

#line 88
        float _S37 = p2_0[int(5)] + 0.5f;

#line 88
        p2_0[int(5)] = _S37;
        float e1_5 = x_1[int(5)] - p1_0[int(5)];
        float e2_5 = x_1[int(5)] - _S37;
        float d1_4 = d1_3 + e1_5 * e1_5;
        float d2_4 = d2_3 + e2_5 * e2_5;

#line 88
        float _S38 = p2_0[int(6)] + 0.5f;

#line 88
        p2_0[int(6)] = _S38;
        float e1_6 = x_1[int(6)] - p1_0[int(6)];
        float e2_6 = x_1[int(6)] - _S38;
        float d1_5 = d1_4 + e1_6 * e1_6;
        float d2_5 = d2_4 + e2_6 * e2_6;

#line 88
        float _S39 = p2_0[int(7)] + 0.5f;

#line 88
        p2_0[int(7)] = _S39;
        float e1_7 = x_1[int(7)] - p1_0[int(7)];
        float e2_7 = x_1[int(7)] - _S39;

#line 96
        bool _S40 = (d1_5 + e1_7 * e1_7) <= (d2_5 + e2_7 * e2_7);

#line 96
        float _S41;

#line 96
        if(_S40)
        {

#line 96
            _S41 = p1_0[int(0)];

#line 96
        }
        else
        {

#line 96
            _S41 = p2_0[int(0)];

#line 96
        }

#line 96
        res_0[int(0)] = _S41;

#line 96
        if(_S40)
        {

#line 96
            _S41 = p1_0[int(1)];

#line 96
        }
        else
        {

#line 96
            _S41 = p2_0[int(1)];

#line 96
        }

#line 96
        res_0[int(1)] = _S41;

#line 96
        if(_S40)
        {

#line 96
            _S41 = p1_0[int(2)];

#line 96
        }
        else
        {

#line 96
            _S41 = p2_0[int(2)];

#line 96
        }

#line 96
        res_0[int(2)] = _S41;

#line 96
        if(_S40)
        {

#line 96
            _S41 = p1_0[int(3)];

#line 96
        }
        else
        {

#line 96
            _S41 = p2_0[int(3)];

#line 96
        }

#line 96
        res_0[int(3)] = _S41;

#line 96
        if(_S40)
        {

#line 96
            _S41 = p1_0[int(4)];

#line 96
        }
        else
        {

#line 96
            _S41 = p2_0[int(4)];

#line 96
        }

#line 96
        res_0[int(4)] = _S41;

#line 96
        if(_S40)
        {

#line 96
            _S41 = p1_0[int(5)];

#line 96
        }
        else
        {

#line 96
            _S41 = p2_0[int(5)];

#line 96
        }

#line 96
        res_0[int(5)] = _S41;

#line 96
        if(_S40)
        {

#line 96
            _S41 = p1_0[int(6)];

#line 96
        }
        else
        {

#line 96
            _S41 = p2_0[int(6)];

#line 96
        }

#line 96
        res_0[int(6)] = _S41;

#line 96
        if(_S40)
        {

#line 96
            _S41 = p1_0[int(7)];

#line 96
        }
        else
        {

#line 96
            _S41 = p2_0[int(7)];

#line 96
        }

#line 96
        res_0[int(7)] = _S41;

#line 74
    }
    else
    {

#line 98
        if(_S27 == 1U)
        {

#line 98
            FixedArray<float, 8>  _S42 = x_1;

#line 98
            project_d8_vec_0(&_S42, &res_0);

#line 98
        }
        else
        {

#line 100
            if(_S27 == 2U)
            {
                FixedArray<float, 8>  t_0;
                float _S43 = x_1[int(0)] + x_1[int(1)];

#line 103
                t_0[int(0)] = _S43;

#line 103
                float _S44 = x_1[int(0)] - x_1[int(1)];

#line 103
                t_0[int(1)] = _S44;
                float _S45 = x_1[int(2)] + x_1[int(3)];

#line 104
                t_0[int(2)] = _S45;

#line 104
                float _S46 = x_1[int(2)] - x_1[int(3)];

#line 104
                t_0[int(3)] = _S46;
                float _S47 = x_1[int(4)] + x_1[int(5)];

#line 105
                t_0[int(4)] = _S47;

#line 105
                float _S48 = x_1[int(4)] - x_1[int(5)];

#line 105
                t_0[int(5)] = _S48;
                float _S49 = x_1[int(6)] + x_1[int(7)];

#line 106
                t_0[int(6)] = _S49;

#line 106
                float _S50 = x_1[int(6)] - x_1[int(7)];

#line 106
                t_0[int(7)] = _S50;

                FixedArray<float, 8>  u_0;
                float _S51 = _S43 + _S45;

#line 109
                u_0[int(0)] = _S51;

#line 109
                float _S52 = _S43 - _S45;

#line 109
                u_0[int(2)] = _S52;
                float _S53 = _S44 + _S46;

#line 110
                u_0[int(1)] = _S53;

#line 110
                float _S54 = _S44 - _S46;

#line 110
                u_0[int(3)] = _S54;
                float _S55 = _S47 + _S49;

#line 111
                u_0[int(4)] = _S55;

#line 111
                float _S56 = _S47 - _S49;

#line 111
                u_0[int(6)] = _S56;
                float _S57 = _S48 + _S50;

#line 112
                u_0[int(5)] = _S57;

#line 112
                float _S58 = _S48 - _S50;

#line 112
                u_0[int(7)] = _S58;

                res_0[int(0)] = _S51 + _S55;

#line 114
                res_0[int(4)] = _S51 - _S55;
                res_0[int(1)] = _S53 + _S57;

#line 115
                res_0[int(5)] = _S53 - _S57;
                res_0[int(2)] = _S52 + _S56;

#line 116
                res_0[int(6)] = _S52 - _S56;
                res_0[int(3)] = _S54 + _S58;

#line 117
                res_0[int(7)] = _S54 - _S58;

#line 100
            }
            else
            {

#line 121
                res_0[int(0)] = 0.0f;

#line 121
                res_0[int(1)] = 0.0f;

#line 121
                res_0[int(2)] = 0.0f;

#line 121
                res_0[int(3)] = 0.0f;

#line 121
                res_0[int(4)] = 0.0f;

#line 121
                res_0[int(5)] = 0.0f;

#line 121
                res_0[int(6)] = 0.0f;

#line 121
                res_0[int(7)] = 0.0f;

#line 100
            }

#line 98
        }

#line 74
    }

#line 127
    *(&(out_buf_0)[_S11]) = res_0[int(0)];

#line 127
    *(&(out_buf_0)[_S13]) = res_0[int(1)];

#line 127
    *(&(out_buf_0)[_S15]) = res_0[int(2)];

#line 127
    *(&(out_buf_0)[_S17]) = res_0[int(3)];

#line 127
    *(&(out_buf_0)[_S19]) = res_0[int(4)];

#line 127
    *(&(out_buf_0)[_S21]) = res_0[int(5)];

#line 127
    *(&(out_buf_0)[_S23]) = res_0[int(6)];

#line 127
    *(&(out_buf_0)[_S25]) = res_0[int(7)];

    return;
}



extern "C" __global__ void versorc_quant_lattice_batch(QuantLatticePushConstants_0 params_1, StructuredBuffer<float> in_buf_1, RWStructuredBuffer<float> out_buf_1)
{

#line 140
    uint _S59 = (blockIdx * blockDim + threadIdx).x;

#line 140
    QuantLatticePushConstants_0 _S60 = params_1;

#line 140
    run_quant_lattice_batch_0(_S59, &_S60, in_buf_1, out_buf_1);
    return;
}

