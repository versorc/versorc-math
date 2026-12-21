

#line 9 "versorc_slang/versorc_ga.slang"
struct Cl3MV_0
{
    FixedArray<float, 8>  c_0;
};


#line 64
static __device__ Cl3MV_0 cl3_geometric_product_0(Cl3MV_0 * a_0, Cl3MV_0 * b_0)
{

#line 65
    Cl3MV_0 res_0;
    (&res_0)->c_0[int(0)] = a_0->c_0[int(0)] * b_0->c_0[int(0)] + a_0->c_0[int(1)] * b_0->c_0[int(1)] + a_0->c_0[int(2)] * b_0->c_0[int(2)] - a_0->c_0[int(3)] * b_0->c_0[int(3)] + a_0->c_0[int(4)] * b_0->c_0[int(4)] - a_0->c_0[int(5)] * b_0->c_0[int(5)] - a_0->c_0[int(6)] * b_0->c_0[int(6)] - a_0->c_0[int(7)] * b_0->c_0[int(7)];
    (&res_0)->c_0[int(1)] = a_0->c_0[int(0)] * b_0->c_0[int(1)] + a_0->c_0[int(1)] * b_0->c_0[int(0)] - a_0->c_0[int(2)] * b_0->c_0[int(3)] + a_0->c_0[int(3)] * b_0->c_0[int(2)] - a_0->c_0[int(4)] * b_0->c_0[int(5)] + a_0->c_0[int(5)] * b_0->c_0[int(4)] - a_0->c_0[int(6)] * b_0->c_0[int(7)] - a_0->c_0[int(7)] * b_0->c_0[int(6)];
    (&res_0)->c_0[int(2)] = a_0->c_0[int(0)] * b_0->c_0[int(2)] + a_0->c_0[int(1)] * b_0->c_0[int(3)] + a_0->c_0[int(2)] * b_0->c_0[int(0)] - a_0->c_0[int(3)] * b_0->c_0[int(1)] - a_0->c_0[int(4)] * b_0->c_0[int(6)] + a_0->c_0[int(5)] * b_0->c_0[int(7)] + a_0->c_0[int(6)] * b_0->c_0[int(4)] + a_0->c_0[int(7)] * b_0->c_0[int(5)];
    (&res_0)->c_0[int(3)] = a_0->c_0[int(0)] * b_0->c_0[int(3)] + a_0->c_0[int(1)] * b_0->c_0[int(2)] - a_0->c_0[int(2)] * b_0->c_0[int(1)] + a_0->c_0[int(3)] * b_0->c_0[int(0)] + a_0->c_0[int(4)] * b_0->c_0[int(7)] - a_0->c_0[int(5)] * b_0->c_0[int(6)] + a_0->c_0[int(6)] * b_0->c_0[int(5)] + a_0->c_0[int(7)] * b_0->c_0[int(4)];
    (&res_0)->c_0[int(4)] = a_0->c_0[int(0)] * b_0->c_0[int(4)] + a_0->c_0[int(1)] * b_0->c_0[int(5)] + a_0->c_0[int(2)] * b_0->c_0[int(6)] - a_0->c_0[int(3)] * b_0->c_0[int(7)] + a_0->c_0[int(4)] * b_0->c_0[int(0)] - a_0->c_0[int(5)] * b_0->c_0[int(1)] - a_0->c_0[int(6)] * b_0->c_0[int(2)] - a_0->c_0[int(7)] * b_0->c_0[int(3)];
    (&res_0)->c_0[int(5)] = a_0->c_0[int(0)] * b_0->c_0[int(5)] + a_0->c_0[int(1)] * b_0->c_0[int(4)] - a_0->c_0[int(2)] * b_0->c_0[int(7)] + a_0->c_0[int(3)] * b_0->c_0[int(6)] - a_0->c_0[int(4)] * b_0->c_0[int(1)] + a_0->c_0[int(5)] * b_0->c_0[int(0)] - a_0->c_0[int(6)] * b_0->c_0[int(3)] - a_0->c_0[int(7)] * b_0->c_0[int(2)];
    (&res_0)->c_0[int(6)] = a_0->c_0[int(0)] * b_0->c_0[int(6)] + a_0->c_0[int(1)] * b_0->c_0[int(7)] + a_0->c_0[int(2)] * b_0->c_0[int(4)] - a_0->c_0[int(3)] * b_0->c_0[int(5)] - a_0->c_0[int(4)] * b_0->c_0[int(2)] + a_0->c_0[int(5)] * b_0->c_0[int(3)] + a_0->c_0[int(6)] * b_0->c_0[int(0)] + a_0->c_0[int(7)] * b_0->c_0[int(1)];
    (&res_0)->c_0[int(7)] = a_0->c_0[int(0)] * b_0->c_0[int(7)] + a_0->c_0[int(1)] * b_0->c_0[int(6)] - a_0->c_0[int(2)] * b_0->c_0[int(5)] + a_0->c_0[int(3)] * b_0->c_0[int(4)] + a_0->c_0[int(4)] * b_0->c_0[int(3)] - a_0->c_0[int(5)] * b_0->c_0[int(2)] + a_0->c_0[int(6)] * b_0->c_0[int(1)] + a_0->c_0[int(7)] * b_0->c_0[int(0)];
    return res_0;
}


static __device__ Cl3MV_0 cl3_wedge_0(Cl3MV_0 * a_1, Cl3MV_0 * b_1)
{

#line 79
    Cl3MV_0 res_1;
    (&res_1)->c_0[int(0)] = a_1->c_0[int(0)] * b_1->c_0[int(0)];
    (&res_1)->c_0[int(1)] = a_1->c_0[int(0)] * b_1->c_0[int(1)] + a_1->c_0[int(1)] * b_1->c_0[int(0)];
    (&res_1)->c_0[int(2)] = a_1->c_0[int(0)] * b_1->c_0[int(2)] + a_1->c_0[int(2)] * b_1->c_0[int(0)];
    (&res_1)->c_0[int(3)] = a_1->c_0[int(0)] * b_1->c_0[int(3)] + a_1->c_0[int(1)] * b_1->c_0[int(2)] - a_1->c_0[int(2)] * b_1->c_0[int(1)] + a_1->c_0[int(3)] * b_1->c_0[int(0)];
    (&res_1)->c_0[int(4)] = a_1->c_0[int(0)] * b_1->c_0[int(4)] + a_1->c_0[int(4)] * b_1->c_0[int(0)];
    (&res_1)->c_0[int(5)] = a_1->c_0[int(0)] * b_1->c_0[int(5)] + a_1->c_0[int(1)] * b_1->c_0[int(4)] - a_1->c_0[int(4)] * b_1->c_0[int(1)] + a_1->c_0[int(5)] * b_1->c_0[int(0)];
    (&res_1)->c_0[int(6)] = a_1->c_0[int(0)] * b_1->c_0[int(6)] + a_1->c_0[int(2)] * b_1->c_0[int(4)] - a_1->c_0[int(4)] * b_1->c_0[int(2)] + a_1->c_0[int(6)] * b_1->c_0[int(0)];
    (&res_1)->c_0[int(7)] = a_1->c_0[int(0)] * b_1->c_0[int(7)] + a_1->c_0[int(1)] * b_1->c_0[int(6)] - a_1->c_0[int(2)] * b_1->c_0[int(5)] + a_1->c_0[int(3)] * b_1->c_0[int(4)] + a_1->c_0[int(4)] * b_1->c_0[int(3)] - a_1->c_0[int(5)] * b_1->c_0[int(2)] + a_1->c_0[int(6)] * b_1->c_0[int(1)] + a_1->c_0[int(7)] * b_1->c_0[int(0)];
    return res_1;
}


static __device__ Cl3MV_0 cl3_left_contraction_0(Cl3MV_0 * a_2, Cl3MV_0 * b_2)
{

#line 93
    Cl3MV_0 res_2;
    (&res_2)->c_0[int(0)] = a_2->c_0[int(0)] * b_2->c_0[int(0)] + a_2->c_0[int(1)] * b_2->c_0[int(1)] + a_2->c_0[int(2)] * b_2->c_0[int(2)] - a_2->c_0[int(3)] * b_2->c_0[int(3)] + a_2->c_0[int(4)] * b_2->c_0[int(4)] - a_2->c_0[int(5)] * b_2->c_0[int(5)] - a_2->c_0[int(6)] * b_2->c_0[int(6)] - a_2->c_0[int(7)] * b_2->c_0[int(7)];
    (&res_2)->c_0[int(1)] = a_2->c_0[int(0)] * b_2->c_0[int(1)] - a_2->c_0[int(2)] * b_2->c_0[int(3)] - a_2->c_0[int(4)] * b_2->c_0[int(5)] - a_2->c_0[int(6)] * b_2->c_0[int(7)];
    (&res_2)->c_0[int(2)] = a_2->c_0[int(0)] * b_2->c_0[int(2)] + a_2->c_0[int(1)] * b_2->c_0[int(3)] - a_2->c_0[int(4)] * b_2->c_0[int(6)] + a_2->c_0[int(5)] * b_2->c_0[int(7)];
    (&res_2)->c_0[int(3)] = a_2->c_0[int(0)] * b_2->c_0[int(3)] + a_2->c_0[int(4)] * b_2->c_0[int(7)];
    (&res_2)->c_0[int(4)] = a_2->c_0[int(0)] * b_2->c_0[int(4)] + a_2->c_0[int(1)] * b_2->c_0[int(5)] + a_2->c_0[int(2)] * b_2->c_0[int(6)] - a_2->c_0[int(3)] * b_2->c_0[int(7)];
    (&res_2)->c_0[int(5)] = a_2->c_0[int(0)] * b_2->c_0[int(5)] - a_2->c_0[int(2)] * b_2->c_0[int(7)];
    (&res_2)->c_0[int(6)] = a_2->c_0[int(0)] * b_2->c_0[int(6)] + a_2->c_0[int(1)] * b_2->c_0[int(7)];
    (&res_2)->c_0[int(7)] = a_2->c_0[int(0)] * b_2->c_0[int(7)];
    return res_2;
}


static __device__ Cl3MV_0 cl3_hestenes_inner_0(Cl3MV_0 * a_3, Cl3MV_0 * b_3)
{

#line 107
    Cl3MV_0 res_3;
    (&res_3)->c_0[int(0)] = a_3->c_0[int(1)] * b_3->c_0[int(1)] + a_3->c_0[int(2)] * b_3->c_0[int(2)] - a_3->c_0[int(3)] * b_3->c_0[int(3)] + a_3->c_0[int(4)] * b_3->c_0[int(4)] - a_3->c_0[int(5)] * b_3->c_0[int(5)] - a_3->c_0[int(6)] * b_3->c_0[int(6)] - a_3->c_0[int(7)] * b_3->c_0[int(7)];
    float _S1 = - a_3->c_0[int(2)];

#line 109
    (&res_3)->c_0[int(1)] = _S1 * b_3->c_0[int(3)] + a_3->c_0[int(3)] * b_3->c_0[int(2)] - a_3->c_0[int(4)] * b_3->c_0[int(5)] + a_3->c_0[int(5)] * b_3->c_0[int(4)] - a_3->c_0[int(6)] * b_3->c_0[int(7)] - a_3->c_0[int(7)] * b_3->c_0[int(6)];
    (&res_3)->c_0[int(2)] = a_3->c_0[int(1)] * b_3->c_0[int(3)] - a_3->c_0[int(3)] * b_3->c_0[int(1)] - a_3->c_0[int(4)] * b_3->c_0[int(6)] + a_3->c_0[int(5)] * b_3->c_0[int(7)] + a_3->c_0[int(6)] * b_3->c_0[int(4)] + a_3->c_0[int(7)] * b_3->c_0[int(5)];
    (&res_3)->c_0[int(3)] = a_3->c_0[int(4)] * b_3->c_0[int(7)] + a_3->c_0[int(7)] * b_3->c_0[int(4)];
    (&res_3)->c_0[int(4)] = a_3->c_0[int(1)] * b_3->c_0[int(5)] + a_3->c_0[int(2)] * b_3->c_0[int(6)] - a_3->c_0[int(3)] * b_3->c_0[int(7)] - a_3->c_0[int(5)] * b_3->c_0[int(1)] - a_3->c_0[int(6)] * b_3->c_0[int(2)] - a_3->c_0[int(7)] * b_3->c_0[int(3)];
    (&res_3)->c_0[int(5)] = _S1 * b_3->c_0[int(7)] - a_3->c_0[int(7)] * b_3->c_0[int(2)];
    (&res_3)->c_0[int(6)] = a_3->c_0[int(1)] * b_3->c_0[int(7)] + a_3->c_0[int(7)] * b_3->c_0[int(1)];
    (&res_3)->c_0[int(7)] = 0.0f;
    return res_3;
}


static __device__ Cl3MV_0 cl3_hodge_dual_0(Cl3MV_0 * a_4)
{

#line 121
    Cl3MV_0 res_4;
    (&res_4)->c_0[int(0)] = a_4->c_0[int(7)];
    (&res_4)->c_0[int(1)] = a_4->c_0[int(6)];
    (&res_4)->c_0[int(2)] = - a_4->c_0[int(5)];
    (&res_4)->c_0[int(3)] = - a_4->c_0[int(4)];
    (&res_4)->c_0[int(4)] = a_4->c_0[int(3)];
    (&res_4)->c_0[int(5)] = a_4->c_0[int(2)];
    (&res_4)->c_0[int(6)] = - a_4->c_0[int(1)];
    (&res_4)->c_0[int(7)] = - a_4->c_0[int(0)];
    return res_4;
}

static __device__ Cl3MV_0 cl3_undual_0(Cl3MV_0 * a_5)
{

#line 134
    Cl3MV_0 res_5;
    (&res_5)->c_0[int(0)] = - a_5->c_0[int(7)];
    (&res_5)->c_0[int(1)] = - a_5->c_0[int(6)];
    (&res_5)->c_0[int(2)] = a_5->c_0[int(5)];
    (&res_5)->c_0[int(3)] = a_5->c_0[int(4)];
    (&res_5)->c_0[int(4)] = - a_5->c_0[int(3)];
    (&res_5)->c_0[int(5)] = - a_5->c_0[int(2)];
    (&res_5)->c_0[int(6)] = a_5->c_0[int(1)];
    (&res_5)->c_0[int(7)] = a_5->c_0[int(0)];
    return res_5;
}

static __device__ Cl3MV_0 cl3_regressive_meet_0(Cl3MV_0 * a_6, Cl3MV_0 * b_4)
{

#line 146
    Cl3MV_0 _S2 = cl3_hodge_dual_0(a_6);

#line 146
    Cl3MV_0 _S3 = cl3_hodge_dual_0(b_4);

#line 146
    Cl3MV_0 _S4 = _S2;

#line 146
    Cl3MV_0 _S5 = _S3;

#line 146
    Cl3MV_0 _S6 = cl3_wedge_0(&_S4, &_S5);

#line 146
    Cl3MV_0 _S7 = _S6;

#line 146
    Cl3MV_0 _S8 = cl3_undual_0(&_S7);



    return _S8;
}


#line 45
static __device__ Cl3MV_0 cl3_sub_0(Cl3MV_0 * a_7, Cl3MV_0 * b_5)
{

#line 46
    Cl3MV_0 res_6;


    (&res_6)->c_0[int(0)] = a_7->c_0[int(0)] - b_5->c_0[int(0)];

#line 49
    (&res_6)->c_0[int(1)] = a_7->c_0[int(1)] - b_5->c_0[int(1)];

#line 49
    (&res_6)->c_0[int(2)] = a_7->c_0[int(2)] - b_5->c_0[int(2)];

#line 49
    (&res_6)->c_0[int(3)] = a_7->c_0[int(3)] - b_5->c_0[int(3)];

#line 49
    (&res_6)->c_0[int(4)] = a_7->c_0[int(4)] - b_5->c_0[int(4)];

#line 49
    (&res_6)->c_0[int(5)] = a_7->c_0[int(5)] - b_5->c_0[int(5)];

#line 49
    (&res_6)->c_0[int(6)] = a_7->c_0[int(6)] - b_5->c_0[int(6)];

#line 49
    (&res_6)->c_0[int(7)] = a_7->c_0[int(7)] - b_5->c_0[int(7)];

    return res_6;
}

static __device__ Cl3MV_0 cl3_scale_0(Cl3MV_0 * a_8, float s_0)
{

#line 55
    Cl3MV_0 res_7;


    (&res_7)->c_0[int(0)] = a_8->c_0[int(0)] * s_0;

#line 58
    (&res_7)->c_0[int(1)] = a_8->c_0[int(1)] * s_0;

#line 58
    (&res_7)->c_0[int(2)] = a_8->c_0[int(2)] * s_0;

#line 58
    (&res_7)->c_0[int(3)] = a_8->c_0[int(3)] * s_0;

#line 58
    (&res_7)->c_0[int(4)] = a_8->c_0[int(4)] * s_0;

#line 58
    (&res_7)->c_0[int(5)] = a_8->c_0[int(5)] * s_0;

#line 58
    (&res_7)->c_0[int(6)] = a_8->c_0[int(6)] * s_0;

#line 58
    (&res_7)->c_0[int(7)] = a_8->c_0[int(7)] * s_0;

    return res_7;
}


#line 198
static __device__ Cl3MV_0 cl3_commutator_0(Cl3MV_0 * a_9, Cl3MV_0 * b_6)
{

#line 198
    Cl3MV_0 _S9 = cl3_geometric_product_0(a_9, b_6);

#line 198
    Cl3MV_0 _S10 = cl3_geometric_product_0(b_6, a_9);

#line 198
    Cl3MV_0 _S11 = _S9;

#line 198
    Cl3MV_0 _S12 = _S10;

#line 198
    Cl3MV_0 _S13 = cl3_sub_0(&_S11, &_S12);

#line 198
    Cl3MV_0 _S14 = _S13;

#line 198
    Cl3MV_0 _S15 = cl3_scale_0(&_S14, 0.5f);


    return _S15;
}


#line 36
static __device__ Cl3MV_0 cl3_add_0(Cl3MV_0 * a_10, Cl3MV_0 * b_7)
{

#line 37
    Cl3MV_0 res_8;


    (&res_8)->c_0[int(0)] = a_10->c_0[int(0)] + b_7->c_0[int(0)];

#line 40
    (&res_8)->c_0[int(1)] = a_10->c_0[int(1)] + b_7->c_0[int(1)];

#line 40
    (&res_8)->c_0[int(2)] = a_10->c_0[int(2)] + b_7->c_0[int(2)];

#line 40
    (&res_8)->c_0[int(3)] = a_10->c_0[int(3)] + b_7->c_0[int(3)];

#line 40
    (&res_8)->c_0[int(4)] = a_10->c_0[int(4)] + b_7->c_0[int(4)];

#line 40
    (&res_8)->c_0[int(5)] = a_10->c_0[int(5)] + b_7->c_0[int(5)];

#line 40
    (&res_8)->c_0[int(6)] = a_10->c_0[int(6)] + b_7->c_0[int(6)];

#line 40
    (&res_8)->c_0[int(7)] = a_10->c_0[int(7)] + b_7->c_0[int(7)];

    return res_8;
}


#line 204
static __device__ Cl3MV_0 cl3_anticommutator_0(Cl3MV_0 * a_11, Cl3MV_0 * b_8)
{

#line 204
    Cl3MV_0 _S16 = cl3_geometric_product_0(a_11, b_8);

#line 204
    Cl3MV_0 _S17 = cl3_geometric_product_0(b_8, a_11);

#line 204
    Cl3MV_0 _S18 = _S16;

#line 204
    Cl3MV_0 _S19 = _S17;

#line 204
    Cl3MV_0 _S20 = cl3_add_0(&_S18, &_S19);

#line 204
    Cl3MV_0 _S21 = _S20;

#line 204
    Cl3MV_0 _S22 = cl3_scale_0(&_S21, 0.5f);


    return _S22;
}


#line 153
static __device__ Cl3MV_0 cl3_reverse_0(Cl3MV_0 * a_12)
{

#line 154
    Cl3MV_0 res_9;
    (&res_9)->c_0[int(0)] = a_12->c_0[int(0)];
    (&res_9)->c_0[int(1)] = a_12->c_0[int(1)];
    (&res_9)->c_0[int(2)] = a_12->c_0[int(2)];
    (&res_9)->c_0[int(3)] = - a_12->c_0[int(3)];
    (&res_9)->c_0[int(4)] = a_12->c_0[int(4)];
    (&res_9)->c_0[int(5)] = - a_12->c_0[int(5)];
    (&res_9)->c_0[int(6)] = - a_12->c_0[int(6)];
    (&res_9)->c_0[int(7)] = - a_12->c_0[int(7)];
    return res_9;
}


#line 192
static __device__ Cl3MV_0 cl3_sandwich_0(Cl3MV_0 * v_0, Cl3MV_0 * x_0)
{

#line 192
    Cl3MV_0 _S23 = cl3_geometric_product_0(v_0, x_0);

#line 192
    Cl3MV_0 _S24 = cl3_reverse_0(v_0);

#line 192
    Cl3MV_0 _S25 = _S23;

#line 192
    Cl3MV_0 _S26 = _S24;

#line 192
    Cl3MV_0 _S27 = cl3_geometric_product_0(&_S25, &_S26);


    return _S27;
}


#line 166
static __device__ Cl3MV_0 cl3_involution_0(Cl3MV_0 * a_13)
{

#line 167
    Cl3MV_0 res_10;
    (&res_10)->c_0[int(0)] = a_13->c_0[int(0)];
    (&res_10)->c_0[int(1)] = - a_13->c_0[int(1)];
    (&res_10)->c_0[int(2)] = - a_13->c_0[int(2)];
    (&res_10)->c_0[int(3)] = a_13->c_0[int(3)];
    (&res_10)->c_0[int(4)] = - a_13->c_0[int(4)];
    (&res_10)->c_0[int(5)] = a_13->c_0[int(5)];
    (&res_10)->c_0[int(6)] = a_13->c_0[int(6)];
    (&res_10)->c_0[int(7)] = - a_13->c_0[int(7)];
    return res_10;
}

static __device__ Cl3MV_0 cl3_conjugation_0(Cl3MV_0 * a_14)
{

#line 180
    Cl3MV_0 res_11;
    (&res_11)->c_0[int(0)] = a_14->c_0[int(0)];
    (&res_11)->c_0[int(1)] = - a_14->c_0[int(1)];
    (&res_11)->c_0[int(2)] = - a_14->c_0[int(2)];
    (&res_11)->c_0[int(3)] = - a_14->c_0[int(3)];
    (&res_11)->c_0[int(4)] = - a_14->c_0[int(4)];
    (&res_11)->c_0[int(5)] = - a_14->c_0[int(5)];
    (&res_11)->c_0[int(6)] = - a_14->c_0[int(6)];
    (&res_11)->c_0[int(7)] = a_14->c_0[int(7)];
    return res_11;
}


#line 13
static __device__ Cl3MV_0 cl3_zero_0()
{

#line 14
    Cl3MV_0 res_12;


    (&res_12)->c_0[int(0)] = 0.0f;

#line 17
    (&res_12)->c_0[int(1)] = 0.0f;

#line 17
    (&res_12)->c_0[int(2)] = 0.0f;

#line 17
    (&res_12)->c_0[int(3)] = 0.0f;

#line 17
    (&res_12)->c_0[int(4)] = 0.0f;

#line 17
    (&res_12)->c_0[int(5)] = 0.0f;

#line 17
    (&res_12)->c_0[int(6)] = 0.0f;

#line 17
    (&res_12)->c_0[int(7)] = 0.0f;

    return res_12;
}


#line 9 "versorc_slang/ga_cl3_batch.slang"
struct BatchPushConstants_0
{
    uint num_elements_0;
    uint op_code_0;
    uint _pad0_0;
    uint _pad1_0;
};


#line 16
static __device__ void run_ga_cl3_batch_0(uint idx_0, BatchPushConstants_0 * params_0, StructuredBuffer<float> a_coords_0, StructuredBuffer<float> b_coords_0, RWStructuredBuffer<float> c_coords_0)
{

#line 23
    if(idx_0 >= (params_0->num_elements_0))
    {

#line 24
        return;
    }

    uint _S28 = idx_0 * 8U;
    Cl3MV_0 a_15;

#line 28
    float _S29 = __ldg((&(a_coords_0)[_S28]));


    (&a_15)->c_0[int(0)] = _S29;

#line 31
    uint _S30 = _S28 + 1U;

#line 31
    float _S31 = __ldg((&(a_coords_0)[_S30]));

#line 31
    (&a_15)->c_0[int(1)] = _S31;

#line 31
    uint _S32 = _S28 + 2U;

#line 31
    float _S33 = __ldg((&(a_coords_0)[_S32]));

#line 31
    (&a_15)->c_0[int(2)] = _S33;

#line 31
    uint _S34 = _S28 + 3U;

#line 31
    float _S35 = __ldg((&(a_coords_0)[_S34]));

#line 31
    (&a_15)->c_0[int(3)] = _S35;

#line 31
    uint _S36 = _S28 + 4U;

#line 31
    float _S37 = __ldg((&(a_coords_0)[_S36]));

#line 31
    (&a_15)->c_0[int(4)] = _S37;

#line 31
    uint _S38 = _S28 + 5U;

#line 31
    float _S39 = __ldg((&(a_coords_0)[_S38]));

#line 31
    (&a_15)->c_0[int(5)] = _S39;

#line 31
    uint _S40 = _S28 + 6U;

#line 31
    float _S41 = __ldg((&(a_coords_0)[_S40]));

#line 31
    (&a_15)->c_0[int(6)] = _S41;

#line 31
    uint _S42 = _S28 + 7U;

#line 31
    float _S43 = __ldg((&(a_coords_0)[_S42]));

#line 31
    (&a_15)->c_0[int(7)] = _S43;


    Cl3MV_0 b_9;

#line 34
    float _S44 = __ldg((&(b_coords_0)[_S28]));


    (&b_9)->c_0[int(0)] = _S44;

#line 37
    float _S45 = __ldg((&(b_coords_0)[_S30]));

#line 37
    (&b_9)->c_0[int(1)] = _S45;

#line 37
    float _S46 = __ldg((&(b_coords_0)[_S32]));

#line 37
    (&b_9)->c_0[int(2)] = _S46;

#line 37
    float _S47 = __ldg((&(b_coords_0)[_S34]));

#line 37
    (&b_9)->c_0[int(3)] = _S47;

#line 37
    float _S48 = __ldg((&(b_coords_0)[_S36]));

#line 37
    (&b_9)->c_0[int(4)] = _S48;

#line 37
    float _S49 = __ldg((&(b_coords_0)[_S38]));

#line 37
    (&b_9)->c_0[int(5)] = _S49;

#line 37
    float _S50 = __ldg((&(b_coords_0)[_S40]));

#line 37
    (&b_9)->c_0[int(6)] = _S50;

#line 37
    float _S51 = __ldg((&(b_coords_0)[_S42]));

#line 37
    (&b_9)->c_0[int(7)] = _S51;

#line 37
    Cl3MV_0 result_0;



    switch(params_0->op_code_0)
    {
    default:
        {

#line 41
            result_0 = cl3_zero_0();

#line 83
            break;
        }
    case 0U:
        {

#line 83
            Cl3MV_0 _S52 = a_15;

#line 83
            Cl3MV_0 _S53 = b_9;

#line 83
            Cl3MV_0 _S54 = cl3_geometric_product_0(&_S52, &_S53);

#line 83
            result_0 = _S54;

#line 44
            break;
        }
    case 1U:
        {

#line 44
            Cl3MV_0 _S55 = a_15;

#line 44
            Cl3MV_0 _S56 = b_9;

#line 44
            Cl3MV_0 _S57 = cl3_wedge_0(&_S55, &_S56);

#line 44
            result_0 = _S57;


            break;
        }
    case 2U:
        {

#line 47
            Cl3MV_0 _S58 = a_15;

#line 47
            Cl3MV_0 _S59 = b_9;

#line 47
            Cl3MV_0 _S60 = cl3_left_contraction_0(&_S58, &_S59);

#line 47
            result_0 = _S60;


            break;
        }
    case 3U:
        {

#line 50
            Cl3MV_0 _S61 = a_15;

#line 50
            Cl3MV_0 _S62 = b_9;

#line 50
            Cl3MV_0 _S63 = cl3_hestenes_inner_0(&_S61, &_S62);

#line 50
            result_0 = _S63;


            break;
        }
    case 4U:
        {

#line 53
            Cl3MV_0 _S64 = a_15;

#line 53
            Cl3MV_0 _S65 = b_9;

#line 53
            Cl3MV_0 _S66 = cl3_regressive_meet_0(&_S64, &_S65);

#line 53
            result_0 = _S66;


            break;
        }
    case 5U:
        {

#line 56
            Cl3MV_0 _S67 = a_15;

#line 56
            Cl3MV_0 _S68 = b_9;

#line 56
            Cl3MV_0 _S69 = cl3_commutator_0(&_S67, &_S68);

#line 56
            result_0 = _S69;


            break;
        }
    case 6U:
        {

#line 59
            Cl3MV_0 _S70 = a_15;

#line 59
            Cl3MV_0 _S71 = b_9;

#line 59
            Cl3MV_0 _S72 = cl3_anticommutator_0(&_S70, &_S71);

#line 59
            result_0 = _S72;


            break;
        }
    case 7U:
        {

#line 62
            Cl3MV_0 _S73 = a_15;

#line 62
            Cl3MV_0 _S74 = b_9;

#line 62
            Cl3MV_0 _S75 = cl3_sandwich_0(&_S73, &_S74);

#line 62
            result_0 = _S75;


            break;
        }
    case 8U:
        {

#line 65
            Cl3MV_0 _S76 = a_15;

#line 65
            Cl3MV_0 _S77 = cl3_hodge_dual_0(&_S76);

#line 65
            result_0 = _S77;


            break;
        }
    case 9U:
        {

#line 68
            Cl3MV_0 _S78 = a_15;

#line 68
            Cl3MV_0 _S79 = cl3_reverse_0(&_S78);

#line 68
            result_0 = _S79;


            break;
        }
    case 10U:
        {

#line 71
            Cl3MV_0 _S80 = a_15;

#line 71
            Cl3MV_0 _S81 = cl3_involution_0(&_S80);

#line 71
            result_0 = _S81;


            break;
        }
    case 11U:
        {

#line 74
            Cl3MV_0 _S82 = a_15;

#line 74
            Cl3MV_0 _S83 = cl3_conjugation_0(&_S82);

#line 74
            result_0 = _S83;


            break;
        }
    case 12U:
        {

#line 77
            Cl3MV_0 _S84 = a_15;

#line 77
            Cl3MV_0 _S85 = cl3_undual_0(&_S84);

#line 77
            result_0 = _S85;


            break;
        }
    }

#line 88
    *(&(c_coords_0)[_S28]) = result_0.c_0[int(0)];

#line 88
    *(&(c_coords_0)[_S30]) = result_0.c_0[int(1)];

#line 88
    *(&(c_coords_0)[_S32]) = result_0.c_0[int(2)];

#line 88
    *(&(c_coords_0)[_S34]) = result_0.c_0[int(3)];

#line 88
    *(&(c_coords_0)[_S36]) = result_0.c_0[int(4)];

#line 88
    *(&(c_coords_0)[_S38]) = result_0.c_0[int(5)];

#line 88
    *(&(c_coords_0)[_S40]) = result_0.c_0[int(6)];

#line 88
    *(&(c_coords_0)[_S42]) = result_0.c_0[int(7)];

    return;
}



extern "C" __global__ void versorc_ga_cl3_batch(BatchPushConstants_0 params_1, StructuredBuffer<float> a_coords_1, StructuredBuffer<float> b_coords_1, RWStructuredBuffer<float> c_coords_1)
{

#line 102
    uint _S86 = (blockIdx * blockDim + threadIdx).x;

#line 102
    BatchPushConstants_0 _S87 = params_1;

#line 102
    run_ga_cl3_batch_0(_S86, &_S87, a_coords_1, b_coords_1, c_coords_1);
    return;
}

