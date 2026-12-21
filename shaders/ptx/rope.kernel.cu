

#line 6 "versorc_slang/rope.slang"
struct PushConstants_0
{
    uint pos_0;
    uint n_heads_0;
    uint head_dim_0;
    float rope_theta_0;
    uint is_neox_0;
    uint _pad0_0;
    uint _pad1_0;
    uint _pad2_0;
};


#line 17
static __device__ void run_rope_0(uint gid_0, PushConstants_0 * pc_0, RWStructuredBuffer<float> v_0)
{

#line 17
    uint _S1 = pc_0->head_dim_0;
    uint half_dim_0 = pc_0->head_dim_0 / 2U;


    if(gid_0 >= (pc_0->n_heads_0 * half_dim_0))
    {

#line 22
        return;
    }

    uint h_0 = gid_0 / half_dim_0;
    uint i_0 = gid_0 % half_dim_0;
    uint base_0 = h_0 * _S1;

    uint _S2 = 2U * i_0;
    float theta_0 = float(pc_0->pos_0) * (1.0f / (F32_pow((pc_0->rope_theta_0), (float(_S2) / float(_S1)))));
    float c_0 = (F32_cos((theta_0)));
    float s_0 = (F32_sin((theta_0)));

    if((pc_0->is_neox_0) == 1U)
    {

#line 35
        uint idx_a_0 = base_0 + i_0;
        uint idx_b_0 = idx_a_0 + half_dim_0;
        float * _S3 = (&(v_0)[idx_a_0]);

#line 37
        float a_0 = *_S3;
        float * _S4 = (&(v_0)[idx_b_0]);

#line 38
        float b_0 = *_S4;
        *(&(v_0)[idx_a_0]) = *_S3 * c_0 - *_S4 * s_0;
        *(&(v_0)[idx_b_0]) = a_0 * s_0 + b_0 * c_0;

#line 34
    }
    else
    {

#line 42
        uint idx_a_1 = base_0 + _S2;
        uint idx_b_1 = idx_a_1 + 1U;
        float * _S5 = (&(v_0)[idx_a_1]);

#line 44
        float a_1 = *_S5;
        float * _S6 = (&(v_0)[idx_b_1]);

#line 45
        float b_1 = *_S6;
        *(&(v_0)[idx_a_1]) = *_S5 * c_0 - *_S6 * s_0;
        *(&(v_0)[idx_b_1]) = a_1 * s_0 + b_1 * c_0;

#line 34
    }

#line 49
    return;
}



extern "C" __global__ void versorc_rope(PushConstants_0 pc_1, RWStructuredBuffer<float> v_1)
{



    uint _S7 = (blockIdx * blockDim + threadIdx).x;

#line 59
    PushConstants_0 _S8 = pc_1;

#line 59
    run_rope_0(_S7, &_S8, v_1);
    return;
}

