

#line 7 "versorc_slang/vec_add.slang"
struct PushConstants_0
{
    uint num_elements_0;
    uint _pad0_0;
    uint _pad1_0;
    uint _pad2_0;
};


#line 14
static __device__ void run_vec_add_0(uint idx_0, PushConstants_0 * pc_0, StructuredBuffer<float> x_0, RWStructuredBuffer<float> y_0)
{

#line 20
    if(idx_0 < (pc_0->num_elements_0))
    {

#line 21
        float * _S1 = (&(y_0)[idx_0]);

#line 21
        float _S2 = __ldg((&(x_0)[idx_0]));

#line 21
        *_S1 = *_S1 + _S2;

#line 20
    }


    return;
}



extern "C" __global__ void versorc_vec_add(PushConstants_0 pc_1, StructuredBuffer<float> x_1, RWStructuredBuffer<float> y_1)
{

#line 34
    uint _S3 = (blockIdx * blockDim + threadIdx).x;

#line 34
    PushConstants_0 _S4 = pc_1;

#line 34
    run_vec_add_0(_S3, &_S4, x_1, y_1);
    return;
}

