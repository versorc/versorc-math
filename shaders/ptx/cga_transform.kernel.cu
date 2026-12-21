

#line 10374 "hlsl.meta.slang"
static __device__ float dot_0(float3  x_0, float3  y_0)
{

#line 10401
    return x_0.x * y_0.x + x_0.y * y_0.y + x_0.z * y_0.z;
}


#line 7 "versorc_slang/cga_transform.slang"
struct CgaPushConstants_0
{
    uint num_points_0;
    uint op_type_0;
    float sphere_cx_0;
    float sphere_cy_0;
    float sphere_cz_0;
    float sphere_radius_0;
    float param_lambda_0;
    float param_dy_0;
    float param_dz_0;
    uint _pad0_0;
    uint _pad1_0;
    uint _pad2_0;
};


#line 22
static __device__ void run_cga_transform_0(uint idx_0, CgaPushConstants_0 * pc_0, StructuredBuffer<float4 > in_pts_0, RWStructuredBuffer<float4 > out_pts_0)
{

#line 28
    if(idx_0 >= (pc_0->num_points_0))
    {

#line 29
        return;
    }

#line 29
    float4  _S1 = __ldg((&(in_pts_0)[idx_0]));


    float3  p_0 = float3 {_S1.x, _S1.y, _S1.z};
    float3  center_0 = make_float3 (pc_0->sphere_cx_0, pc_0->sphere_cy_0, pc_0->sphere_cz_0);

#line 33
    uint _S2 = pc_0->op_type_0;

    if((pc_0->op_type_0) == 0U)
    {

#line 36
        float3  d_0 = p_0 - center_0;
        float dist_sq_0 = dot_0(d_0, d_0);
        float r_sq_0 = pc_0->sphere_radius_0 * pc_0->sphere_radius_0;
        if(dist_sq_0 > 9.999999960041972e-13f)
        {
            *(&(out_pts_0)[idx_0]) = make_float4 ((center_0 + make_float3 (r_sq_0 / dist_sq_0) * d_0).x, (center_0 + make_float3 (r_sq_0 / dist_sq_0) * d_0).y, (center_0 + make_float3 (r_sq_0 / dist_sq_0) * d_0).z, 1.0f);

#line 39
        }
        else
        {

            *(&(out_pts_0)[idx_0]) = make_float4 (center_0.x, center_0.y, center_0.z, 0.0f);

#line 39
        }

#line 35
    }
    else
    {

#line 45
        if(_S2 == 1U)
        {

#line 46
            *(&(out_pts_0)[idx_0]) = make_float4 ((p_0 * make_float3 (pc_0->param_lambda_0)).x, (p_0 * make_float3 (pc_0->param_lambda_0)).y, (p_0 * make_float3 (pc_0->param_lambda_0)).z, 1.0f);

#line 45
        }
        else
        {

            *(&(out_pts_0)[idx_0]) = make_float4 ((p_0 + make_float3 (pc_0->param_lambda_0, pc_0->param_dy_0, pc_0->param_dz_0)).x, (p_0 + make_float3 (pc_0->param_lambda_0, pc_0->param_dy_0, pc_0->param_dz_0)).y, (p_0 + make_float3 (pc_0->param_lambda_0, pc_0->param_dy_0, pc_0->param_dz_0)).z, 1.0f);

#line 45
        }

#line 35
    }

#line 51
    return;
}



extern "C" __global__ void versorc_cga_transform(CgaPushConstants_0 pc_1, StructuredBuffer<float4 > in_pts_1, RWStructuredBuffer<float4 > out_pts_1)
{

#line 62
    uint _S3 = (blockIdx * blockDim + threadIdx).x;

#line 62
    CgaPushConstants_0 _S4 = pc_1;

#line 62
    run_cga_transform_0(_S3, &_S4, in_pts_1, out_pts_1);
    return;
}

