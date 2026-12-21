

#line 13 "versorc_slang/silu_mul.slang"
static __device__ float silu_0(float x_0)
{

#line 14
    return x_0 / (1.0f + (F32_exp((- x_0))));
}


#line 6
struct PushConstants_0
{
    uint num_elements_0;
    uint _pad0_0;
    uint _pad1_0;
    uint _pad2_0;
};




static __device__ void run_silu_mul_0(uint idx_0, PushConstants_0 * pc_0, StructuredBuffer<float> gate_0, StructuredBuffer<float> up_0, RWStructuredBuffer<float> act_0)
{

#line 24
    if(idx_0 < (pc_0->num_elements_0))
    {

#line 25
        float * _S1 = (&(act_0)[idx_0]);

#line 25
        float _S2 = __ldg((&(gate_0)[idx_0]));

#line 25
        float _S3 = silu_0(_S2);

#line 25
        float _S4 = __ldg((&(up_0)[idx_0]));

#line 25
        *_S1 = _S3 * _S4;

#line 24
    }


    return;
}



extern "C" __global__ void versorc_silu_mul(PushConstants_0 pc_1, StructuredBuffer<float> gate_1, StructuredBuffer<float> up_1, RWStructuredBuffer<float> act_1)
{

#line 39
    uint _S5 = (blockIdx * blockDim + threadIdx).x;

#line 39
    PushConstants_0 _S6 = pc_1;

#line 39
    run_silu_mul_0(_S5, &_S6, gate_1, up_1, act_1);
    return;
}

