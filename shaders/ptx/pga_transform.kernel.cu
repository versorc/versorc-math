

#line 9732 "hlsl.meta.slang"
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


#line 7 "versorc_slang/pga_transform.slang"
struct PgaPushConstants_0
{
    uint num_points_0;
    float motor_s_0;
    float motor_b23_0;
    float motor_b31_0;
    float motor_b12_0;
    float motor_d01_0;
    float motor_d02_0;
    float motor_d03_0;
    float motor_e0123_0;
    uint _pad0_0;
    uint _pad1_0;
    uint _pad2_0;
};


#line 22
static __device__ void run_pga_transform_0(uint idx_0, PgaPushConstants_0 * pc_0, StructuredBuffer<float4 > in_pts_0, RWStructuredBuffer<float4 > out_pts_0)
{

#line 28
    if(idx_0 >= (pc_0->num_points_0))
    {

#line 29
        return;
    }

#line 29
    float4  _S7 = __ldg((&(in_pts_0)[idx_0]));


    float3  p_0 = float3 {_S7.x, _S7.y, _S7.z};


    float3  qv_0 = make_float3 (- pc_0->motor_b23_0, - pc_0->motor_b31_0, - pc_0->motor_b12_0);


    float3  qdv_0 = make_float3 (- pc_0->motor_d01_0, - pc_0->motor_d02_0, - pc_0->motor_d03_0);

    float3  t_rot_0 = make_float3 (2.0f) * cross_0(qv_0, p_0);



    *(&(out_pts_0)[idx_0]) = make_float4 ((p_0 + make_float3 (pc_0->motor_s_0) * t_rot_0 + cross_0(qv_0, t_rot_0) + make_float3 (2.0f) * (make_float3 (- - pc_0->motor_e0123_0) * qv_0 + make_float3 (pc_0->motor_s_0) * qdv_0 - cross_0(qdv_0, qv_0))).x, (p_0 + make_float3 (pc_0->motor_s_0) * t_rot_0 + cross_0(qv_0, t_rot_0) + make_float3 (2.0f) * (make_float3 (- - pc_0->motor_e0123_0) * qv_0 + make_float3 (pc_0->motor_s_0) * qdv_0 - cross_0(qdv_0, qv_0))).y, (p_0 + make_float3 (pc_0->motor_s_0) * t_rot_0 + cross_0(qv_0, t_rot_0) + make_float3 (2.0f) * (make_float3 (- - pc_0->motor_e0123_0) * qv_0 + make_float3 (pc_0->motor_s_0) * qdv_0 - cross_0(qdv_0, qv_0))).z, 1.0f);
    return;
}



extern "C" __global__ void versorc_pga_transform(PgaPushConstants_0 pc_1, StructuredBuffer<float4 > in_pts_1, RWStructuredBuffer<float4 > out_pts_1)
{

#line 56
    uint _S8 = (blockIdx * blockDim + threadIdx).x;

#line 56
    PgaPushConstants_0 _S9 = pc_1;

#line 56
    run_pga_transform_0(_S8, &_S9, in_pts_1, out_pts_1);
    return;
}

