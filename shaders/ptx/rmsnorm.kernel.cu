

#line 15826 "hlsl.meta.slang"
static __device__ uint WaveGetActiveMask_0(uint _S1)
{

#line 15844
    return _S1;
}


#line 17230
static __device__ float WaveActiveSum_0(float expr_0, uint _S2)
{

#line 17256
    float _S3 = (_waveSum((make_uint4 (WaveGetActiveMask_0(_S2), 0U, 0U, 0U)).x, (expr_0)));

#line 17256
    return _S3;
}


#line 17849
static __device__ bool WaveIsFirstLane_0(uint _S4)
{

#line 17849
    uint _S5 = WaveGetActiveMask_0(_S4);

#line 17864
    bool _S6 = ((((_S5) & -(_S5)) == (WarpMask(1) << _getLaneId())));

#line 17864
    return _S6;
}


#line 13 "versorc_slang/rmsnorm.slang"
__device__ __shared__ FixedArray<float, 32>  s_subgroup_sums_0;


#line 14
__device__ __shared__ float s_inv_rms_0;


#line 6
struct PushConstants_0
{
    uint d_model_0;
    float eps_0;
    uint gamma_offset_f32_0;
    uint _pad1_0;
};



static __device__ void run_rmsnorm_0(uint tid_0, PushConstants_0 * pc_0, StructuredBuffer<float> x_in_0, StructuredBuffer<float> gamma_0, RWStructuredBuffer<float> y_out_0, uint _S7)
{



    uint _S8 = 0U;

#line 21
    uint _S9;

#line 21
    uint _S10 = pc_0->d_model_0;

    bool _S11 = (pc_0->d_model_0) == 0U;

#line 23
    uint _S12 = __ballot_sync(_S7, _S11);

#line 23
    if(_S11)
    {

#line 24
        return;
    }
    else
    {

#line 24
        uint _S13 = __ballot_sync(_S7, true);

#line 24
        _S8 = _S13;

#line 24
    }

#line 24
    uint i_0 = tid_0;

#line 24
    float thread_sum_0 = 0.0f;

#line 24
    uint s_0;

#line 24
    s_0 = _S8;

#line 24
    for(;;)
    {


        bool _S14 = i_0 < _S10;

#line 28
        uint _S15 = __ballot_sync(s_0, _S14);

#line 28
        if(_S14)
        {

#line 28
            uint _S16 = __ballot_sync(s_0, true);

#line 28
        }
        else
        {

#line 28
            uint _S17 = __ballot_sync(s_0, false);

#line 28
            uint _S18 = __ballot_sync(s_0, false);

#line 28
            uint _S19 = __ballot_sync(_S8, true);

#line 28
            _S9 = _S19;

#line 28
            break;
        }

#line 28
        float _S20 = __ldg((&(x_in_0)[i_0]));

        float thread_sum_1 = thread_sum_0 + _S20 * _S20;

#line 30
        uint _S21 = __ballot_sync(s_0, true);

#line 28
        i_0 = i_0 + 128U;

#line 28
        thread_sum_0 = thread_sum_1;

#line 28
        s_0 = _S21;

#line 28
    }

#line 28
    float _S22 = WaveActiveSum_0(thread_sum_0, _S9);

#line 34
    uint lane_count_0 = ((warpSize));
    uint subgroup_id_0 = tid_0 / lane_count_0;

#line 35
    bool _S23 = WaveIsFirstLane_0(_S9);

#line 35
    uint _S24 = __ballot_sync(_S9, _S23);
    if(_S23)
    {

#line 37
        (*&s_subgroup_sums_0)[subgroup_id_0] = _S22;

#line 36
    }


    __syncthreads();

    if(tid_0 == 0U)
    {
        uint _S25 = (128U + lane_count_0 - 1U) / lane_count_0;

#line 43
        s_0 = 0U;

#line 43
        float total_sum_0 = 0.0f;
        for(;;)
        {

#line 44
            if(s_0 < _S25)
            {
            }
            else
            {

#line 44
                break;
            }

#line 45
            float total_sum_1 = total_sum_0 + (*&s_subgroup_sums_0)[s_0];

#line 44
            s_0 = s_0 + 1U;

#line 44
            total_sum_0 = total_sum_1;

#line 44
        }



        *&s_inv_rms_0 = (F32_rsqrt((total_sum_0 / float(_S10) + pc_0->eps_0)));

#line 41
    }

#line 50
    __syncthreads();

    float _S26 = *&s_inv_rms_0;

#line 52
    i_0 = tid_0;
    for(;;)
    {

#line 53
        if(i_0 < _S10)
        {
        }
        else
        {

#line 53
            break;
        }

#line 54
        float * _S27 = (&(y_out_0)[i_0]);

#line 54
        float _S28 = __ldg((&(x_in_0)[i_0]));

#line 54
        float _S29 = _S28 * _S26;

#line 54
        float _S30 = __ldg((&(gamma_0)[pc_0->gamma_offset_f32_0 + i_0]));

#line 54
        *_S27 = _S29 * _S30;

#line 53
        i_0 = i_0 + 128U;

#line 53
    }


    return;
}



extern "C" __global__ void versorc_rmsnorm(PushConstants_0 pc_1, StructuredBuffer<float> x_in_1, StructuredBuffer<float> gamma_1, RWStructuredBuffer<float> y_out_1)
{



    uint _S31 = __ballot_sync(4294967295U, true);

    uint _S32 = threadIdx.x;

#line 68
    PushConstants_0 _S33 = pc_1;

#line 68
    run_rmsnorm_0(_S32, &_S33, x_in_1, gamma_1, y_out_1, _S31);
    return;
}

