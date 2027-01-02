# ============================================================================
# VERSORC-MATH: LIGHTWEIGHT STATIC PYTHON API & SCRIPT CATALOG
# License: Apache-2.0
# ============================================================================

"""Static text-tree catalog documenting every exported symbol in versorc_math."""

from typing import Optional

_SECTIONS = {
    "gpu": (
        "Universal GPU & CPU-SIMD Dispatch (15 Slang AOT Kernels)",
        [
            (
                "UniversalComputeContext / GpuComputeContext",
                'ctx = vm.UniversalComputeContext.init(backend="auto", warn_on_fallback=True, strict=False)',
                "backend: 'auto' | 'cuda' | 'vulkan' | 'prefer_vulkan' | 'cpu', warn_on_fallback, strict",
                "CUDA (PTX/NVRTC) -> Vulkan (SPIR-V, DEVICE_LOCAL on discrete / zero-copy on UMA) -> CPU-SIMD",
                "Unified compute context with safe dynamic library loading and automatic fallback.",
            ),
            (
                "probe_devices / backend_name / is_gpu_active / capabilities",
                "vm.UniversalComputeContext.probe_devices(); ctx.capabilities()",
                "none",
                "Host probe",
                "Lists discovered CUDA and Vulkan devices, memory tiers, VRAM size, and float64 support.",
            ),
            (
                "dispatch_vec_add",
                "ctx.dispatch_vec_add(a, b)",
                "a: [N] f32, b: [N] f32",
                "CUDA / Vulkan / CPU-SIMD",
                "Elementwise residual addition (a + b) returning VersorBufferF32 [N].",
            ),
            (
                "dispatch_silu_mul",
                "ctx.dispatch_silu_mul(gate, up)",
                "gate: [N] f32, up: [N] f32",
                "CUDA / Vulkan / CPU-SIMD",
                "Fused SwiGLU activation: silu(gate) * up.",
            ),
            (
                "dispatch_rmsnorm",
                "ctx.dispatch_rmsnorm(x, gamma, eps=1e-5)",
                "x: [D] f32, gamma: [D] f32, eps: f32",
                "CUDA / Vulkan / CPU-SIMD",
                "RMS normalization with parallel subgroup/tree reduction.",
            ),
            (
                "dispatch_rope",
                "ctx.dispatch_rope(q, pos, n_heads, head_dim, rope_theta=10000.0, is_neox=True)",
                "q: [n_heads*head_dim] f32, pos: u32, is_neox: bool",
                "CUDA / Vulkan / CPU-SIMD",
                "Rotary Position Embedding (Planar Spinor Bank) in NeoX or interleaved layout.",
            ),
            (
                "dispatch_cl3_batch",
                "ctx.dispatch_cl3_batch(a, b=None, op_code=0)",
                "a: [N, 8], b: [N, 8] (binary), op_code: 0..=12",
                "CUDA / Vulkan / CPU-SIMD",
                "Cl(3,0) batch ops: 0=gp, 1=wedge, 2=left_contract, 3=hestenes, 4=meet, 5=comm, 6=anticomm, 7=sandwich, 8=dual, 9=reverse, 10=involution, 11=conj, 12=undual.",
            ),
            (
                "dispatch_cl2_batch",
                "ctx.dispatch_cl2_batch(a, b=None, op_code=0)",
                "a: [N, 4], b: [N, 4] (op 0..=1), op_code: 0..=4",
                "CUDA / Vulkan / CPU-SIMD",
                "Planar Cl(2,0) batch ops on [s, e1, e2, e12]: 0=gp, 1=wedge, 2=dual, 3=reverse, 4=inverse.",
            ),
            (
                "dispatch_pga_transform",
                "ctx.dispatch_pga_transform(points, motor)",
                "points: [N, 3] f32, motor: PgaMotor",
                "CUDA / Vulkan / CPU-SIMD",
                "3D rigid motor sandwich transform M * p * ~M over point batches.",
            ),
            (
                "dispatch_cga_transform",
                "ctx.dispatch_cga_transform(points, op_type=0, sphere_center=[0,0,0], sphere_radius=1.0, params=[1,0,0])",
                "points: [N, 3] f32, op_type: 0=inv | 1=dilate | 2=translate",
                "CUDA / Vulkan / CPU-SIMD",
                "3D conformal spherical inversion, isotropic dilation, or translation batch.",
            ),
            (
                "dispatch_quat_batch",
                "ctx.dispatch_quat_batch(a, b, op_code=0)",
                "a: [N, 4], b: [N, 4] (op 0,1) or [N, 8] (op 2)",
                "CUDA / Vulkan / CPU-SIMD",
                "Quaternion/DualQuaternion batch: 0=rotate vec3, 1=quat mul, 2=dual_quat transform_point.",
            ),
            (
                "dispatch_poincare_batch / dispatch_poincare_distance",
                "ctx.dispatch_poincare_batch(u, v=None, op_code=0); ctx.dispatch_poincare_distance(u, v)",
                "u: [N, 3], v: [N, 3] (op 0,1,5), op_code: 0..=5",
                "CUDA / Vulkan / CPU-SIMD",
                "Hyperbolic ops: 0=Mobius add, 1=distance, 2=sphere inv, 3=to_klein, 4=to_poincare, 5=Einstein midpoint.",
            ),
            (
                "dispatch_sta_batch",
                "ctx.dispatch_sta_batch(input, op_code=0)",
                "input: [N, 8] f32, op_code: 0=interval_sq | 1=bilinear_covariants",
                "CUDA / Vulkan / CPU-SIMD",
                "Spacetime Algebra Cl(1,3): Minkowski interval/causal flag or Dirac [sigma, omega, j0..jz].",
            ),
            (
                "dispatch_quant_lattice_batch",
                "ctx.dispatch_quant_lattice_batch(input, op_code=0)",
                "input: [N, 8] f32, op_code: 0=E8 | 1=D8 | 2=FWHT8",
                "CUDA / Vulkan / CPU-SIMD",
                "Batch Conway-Sloane E8/D8 nearest-lattice projection or unnormalized 8-pt FWHT.",
            ),
            (
                "dispatch_manifold_grid_batch",
                "ctx.dispatch_manifold_grid_batch(field_f32, rows, cols, dim=1, op_code=0, dr=1.0, dc=1.0)",
                "field_f32: [rows*cols*dim] f32, op_code: 0=K/H | 1=pullback | 2=spectral(cond)",
                "CUDA / Vulkan / CPU-SIMD",
                "NaN-masked 2D curvature (K, H, grad_norm, interior) or induced pullback metric & spectral conditioning.",
            ),
            (
                "dispatch_stat_latent_batch",
                "ctx.dispatch_stat_latent_batch(a, b=None, op_code=0)",
                "a/b: [N, 2] for op 0=Gaussian FR | 1=Cauchy FR, or [n_a, D]/[n_b, D] for op 2=pairwise L2",
                "CUDA / Vulkan / CPU-SIMD",
                "Batched cancellation-free Fisher-Rao distances or O(n_a * n_b * D) Euclidean distance matrix.",
            ),
            (
                "dispatch_spectral_align_batch",
                "ctx.dispatch_spectral_align_batch(a, b, n_a, n_b, param0, param1, alpha, op_code, interp_mode, flags)",
                "op_code: 0=walsh_deploy | 1=dct2_deploy | 2=procrustes_apply | 3=isometry_partials",
                "CUDA / Vulkan / CPU-SIMD",
                "On-demand Walsh-Hadamard / 2D DCT-II spectral deployment, Procrustes alignment apply, and workgroup isometry partials.",
            ),
        ],
    ),
    "ga": (
        "Euclidean & Planar Clifford Algebras (Scalar CPU)",
        [
            (
                "Cl3",
                "e1, e2 = vm.Cl3.e1(), vm.Cl3.e2(); mv = (e1 ^ e2).dual()",
                "coords: [8] f32 (optional) or from_scalar / from_vector / from_buffer",
                "CPU (use dispatch_cl3_batch for GPU)",
                "3D Euclidean Cl(3,0) multivector with gp, wedge, dual, undual, reverse, inverse, sandwich.",
            ),
            (
                "Cl2",
                "z = vm.Cl2.from_scalar(3.0) + vm.Cl2.I() * 4.0; z.inverse()",
                "coords: [4] f32 (optional) or from_scalar / from_vector / from_buffer",
                "CPU (use dispatch_cl2_batch for GPU)",
                "2D planar Cl(2,0) multivector on [s, x, y, e12].",
            ),
        ],
    ),
    "pga": (
        "3D Projective GA & Versors (Scalar CPU)",
        [
            (
                "PgaMotor",
                "m = vm.PgaMotor(translation=[1,2,3], rotation_axis=[0,0,1], angle_rad=0.5)",
                "translation: [3], rotation_axis: [3], angle_rad: f32",
                "CPU (use dispatch_pga_transform for GPU)",
                "Rigid SE(3) motor supporting composition, inverse, sclerp, screw_parameters, transform_point.",
            ),
            (
                "PgaPoint / PgaPlane / PgaLine",
                "p = vm.PgaPoint(1, 2, 3); pl = vm.PgaPlane(0, 0, 1, 0); ln = vm.PgaLine.from_points(p, q)",
                "point: (x, y, z) | plane: (a, b, c, d) | line: from_points",
                "CPU",
                "PGA geometric primitives with distance_to_point, reflect_point, project_point.",
            ),
            (
                "Quaternion / DualQuaternion",
                "q = vm.Quaternion.from_axis_angle([0,0,1], 1.0); dq = vm.DualQuaternion.from_rotation_translation(q, [1,0,0])",
                "axis, angle | q_rot, translation",
                "CPU (use dispatch_quat_batch for GPU)",
                "Unit versor rotation (slerp, rotate_vector) and rigid screw motion (sclerp, transform_point).",
            ),
        ],
    ),
    "cga": (
        "3D Conformal GA Cl(4,1) (Scalar CPU)",
        [
            (
                "CgaPoint / CgaSphere / CgaCircle",
                "s = vm.CgaSphere(0,0,0,2.0); p_inv = s.invert_in_sphere(vm.CgaPoint(4,0,0))",
                "point: (x,y,z) | sphere: (cx,cy,cz,r) | circle: from_sphere_plane(s, n, d)",
                "CPU (use dispatch_cga_transform for GPU)",
                "Conformal points, spherical inversion, distance, circle center/radius/area/circumference.",
            ),
            (
                "CgaConformalMotor",
                "cm = vm.CgaConformalMotor(dilation_factor=2.0); cm.transform_point(p)",
                "translation, rotation_axis, rotation_angle_rad, dilation_factor",
                "CPU (use dispatch_cga_transform for GPU)",
                "Conformal transformations combining translation, rotation, and uniform scaling.",
            ),
        ],
    ),
    "sta": (
        "Spacetime Algebra Cl(1,3) (Scalar CPU)",
        [
            (
                "StaVector / StaSpinor",
                "v = vm.StaVector(2,1,0,0); psi = vm.StaSpinor(scalar=1.0, pseudoscalar=0.5)",
                "StaVector(ct,x,y,z) | StaSpinor(scalar,ex,ey,ez,bx,by,bz,pseudoscalar)",
                "CPU (use dispatch_sta_batch for GPU)",
                "Minkowski interval/proper_time/causality and Dirac bilinear_covariants/lounesto_class.",
            ),
        ],
    ),
    "hyperbolic": (
        "Hyperbolic & Cayley-Klein Geometry (Scalar CPU)",
        [
            (
                "PoincarePoint / PoincarePoint64 / CayleyKleinSpace",
                "p = vm.PoincarePoint([0.1,0.2,0.0]); p64 = vm.PoincarePoint64([1.0-1e-10,0.0]); sp = vm.CayleyKleinSpace.hyperbolic()",
                "methods: norm, norm_sq, lambda_factor, geodesic_distance, mobius_add, exp_map_zero, log_map_zero, exp_map, log_map, geodesic_arc, karcher_mean, karcher_mean_with_report, to_klein, from_klein, einstein_midpoint | ck: distance(a, b) (continuous limit 2*||a-b|| at tau=0)",
                "CPU (use dispatch_poincare_batch for f32 GPU)",
                "Cancellation-free 2*asinh distance, Mobius addition, Klein conversion, Einstein midpoint, and f64 near-boundary support (rel=0.00e0 up to k=12).",
            ),
        ],
    ),
    "quant": (
        "Quantization, Walsh-Hadamard & Lattices (CPU)",
        [
            (
                "DyadicWalshVersor / fwht",
                "h = vm.fwht([1,-2,3,4,-5,6,-7,8]); w = vm.DyadicWalshVersor(dim=64)",
                "x: power-of-2 [N] f32 | dim: power-of-2",
                "CPU-SIMD (use dispatch_quant_lattice_batch op=2 for 8-pt GPU)",
                "Isotropic Fast Walsh-Hadamard transform and seeded randomized rotation.",
            ),
            (
                "Clifford3BitTensor",
                "t = vm.Clifford3BitTensor.from_buffer(weights); y = t.matvec(x)",
                "weights: [rows, cols] f32, seed: u64 (optional)",
                "CPU-SIMD (AVX2 vpermps)",
                "Compressed 3-bit + scale matrix-vector inference kernel with effective_bpw().",
            ),
            (
                "get_e8_roots / project_to_e8 / project_to_d8 / get_lloyd_max_3bit_centroids",
                "roots = vm.get_e8_roots(); q = vm.project_to_e8(vec8)",
                "vec8: [8] f32",
                "CPU (use dispatch_quant_lattice_batch op=0/1 for GPU)",
                "240 E8 roots, Conway-Sloane E8/D8 lattice projections, and 3-bit Lloyd-Max centroids.",
            ),
            (
                "VrcLine64",
                "a = vm.VrcLine64(vals8, masks8); c = a.geo_mul(b)",
                "ctor: (values[8] f64, basis_masks[8] u8), from_f32 | getters: scales, blades, meta | methods: to_f64_list, to_f32_list, geo_mul, wedge, left_contraction, add_same_blade, add_arbitrary_scale, versor_sandwich_unit",
                "CPU (64-byte L1 SoA)",
                "Cache-line aligned Q2.30 Clifford block with i16 power-of-two scale anchors and SWAR blade products.",
            ),
            (
                "VrcQuire64",
                "q = vm.VrcQuire64(); q.accumulate_f64(1e20); q.accumulate_f64(1.0); q.accumulate_f64(-1e20)",
                "ctor: (base_exp=-128) | getters: meta, count, base_exp | methods: accumulate_f64, accumulate_line, merge, to_f64 | static: dot_f32_exact(a, b), dot_f32_exact_checked(a, b), sum_f64_exact(vals), sum_f64_exact_checked(vals)",
                "CPU (448-bit exact integer)",
                "Cancellation-free, order-independent two's-complement super-accumulator.",
            ),
            (
                "Cl3Rotor",
                "r, norm = vm.Cl3Rotor.align_z_to_vec(1.0, 2.0, 3.0); p, d = vm.Cl3Rotor.mopac_pd_from_vec_with_r(1.0, 2.0, 3.0, norm)",
                "ctor: (s=1, b23=0, b31=0, b12=0), align_z_to_vec, align_z_to_unit_vec | methods: compose, renormalize, rotate_vec, to_basis_vectors, to_mopac_p_matrix, to_d_orbital_matrix | static: mopac_p_from_vec_with_r, mopac_pd_from_vec_with_r",
                "CPU (branchless f64)",
                "Trigonometry-free Cl(3,0) alignment rotor emitting orthonormal basis, MOPAC p (3x3), and d-orbital (5x5) matrices.",
            ),
            (
                "solve_sp2_dense",
                "density, diag = vm.solve_sp2_dense(fock, offsets, n_occ)",
                "fock: [N, N] f64 (square, finite), atom_orb_offsets: [A+1] u32 (0..N strictly increasing), n_occ <= N, tau=1e-9, max_iter=40, diff_tol=1e-7, trace_tol=2e-9, parallel=True",
                "CPU (parallel BCSR)",
                "Niklasson SP2 spectral purification wrapper over BCSR sparse algebra returning (density_2d, diagnostics_dict).",
            ),
        ],
    ),
    "manifolds": (
        "Statistical Manifolds, 2D Curvature Grids, Latent Geometry & Workflows (v0.2.5)",
        [
            (
                "stat_manifold",
                "mu, sigma = vm.stat_manifold.exact_moments_auto_scaled(xs, ddof=0); cps = vm.stat_manifold.FisherTrajectory64.changepoint_disjoint(xs, window=16)",
                "GaussianManifoldPoint64, FisherTrajectory64, CauchyManifoldPoint64, ExponentialManifold1D, DiagGaussianManifold64, product_manifold_distance, on_quire_issue='raise'|'report'",
                "CPU (f64, VrcQuire64 + PoincarePoint64)",
                "Information-geometric Fisher-Rao distances, auto-scaled exact moments, disjoint changepoints, Karcher means with convergence reports, and QuirePrecisionError guards.",
            ),
            (
                "manifold_grid",
                "g = vm.manifold_grid.ManifoldGrid2D(z2d); p0 = g.persistence_0d_sublevel(); pb = vm.manifold_grid.pullback_metric_2d(desc3d, include_conditioning=True)",
                "values: (R, C) f64 | descriptors: (R, C, D) f64 | persistence_0d_sublevel/superlevel(4|8) | betti0_curve_1d | inverse_reg",
                "CPU (f64) + GPU batch via dispatch_manifold_grid_batch",
                "NaN-masked discrete gradient/Hessian, Monge-patch K/H curvature, pullback metric + cond(g) + regularized inverse, Elder-rule 0D persistence, 1D Betti-0 curves, and steepest-descent basins.",
            ),
            (
                "latent_geometry",
                "er = vm.latent_geometry.effective_rank_from_activations(x); cka = vm.latent_geometry.linear_cka_unbiased(x, y)",
                "jacobi_symmetric_eigenpairs, randomized_svd_eigenvalues, fast_spectral_ranks, rate_distortion_profile, bures_wasserstein_distance_sq, intrinsic_dim_twonn, analyze_layer_attractors, gromov_delta_hyperbolicity, orthogonal_procrustes, affine_ridge_align, pairwise_isometry_error_exact",
                "CPU (f32/f64, pure Rust)",
                "Scale-invariant spectral rank (Jacobi <=256 / RSVD >256), unbiased HSIC_1 CKA, PSD-checked Bures-Wasserstein, rate-distortion probes, TwoNN, 6 layer attractor invariants, Jacobi-SVD Procrustes, coverage-guarded Affine Ridge alignment (with Procrustes fallback), and VrcQuire64 exact isometry error.",
            ),
            (
                "spectral_field",
                "f = vm.spectral_field.WalshSpectralField64.from_dense_pair(a, b, top_k=16); g = vm.spectral_field.DctSpectralField2D.from_grid_pair(za, zb, 8, 8)",
                "WalshSpectralField64, DctSpectralField2D, select_interp_mode, deploy_at(alpha), eval_point/eval_uv, interp_mode='linear'|'polar_geodesic'|'poincare_geodesic', gpu_pack_f32()",
                "CPU (f64) + GPU f32 (linear/polar only) via dispatch_spectral_align_batch",
                "Deployable truncated Walsh-Hadamard & 2D DCT-II/Chebyshev spectral compressors with honest byte accounting and linear/polar/Poincare geodesic interpolation.",
            ),
            (
                "workflows",
                "rep = vm.workflows.run_study(config_dict)  # CLI: examples/run_manifold_study.py",
                "studies: series_regime_analysis | field_topology_analysis | representation_geometry | distribution_preconditioning | backend=cpu|auto|vulkan|cuda",
                "CPU (zero mandatory deps; lazy NumPy for NPZ)",
                "Schema-validated study orchestration enforcing equal-coverage masks, collinearity/PCA whitening gates, parity splits, unbiased CKA null controls, and explicit Quire reporting.",
            ),
        ],
    ),
    "buffers": (
        "Zero-Copy PEP 3118 Buffers & Visualization",
        [
            (
                "VersorBufferF32 / VersorBufferF64 / VersorBufferI32",
                "arr = np.asarray(buf)  # zero-copy PEP 3118 view",
                "shape, ndim, size, dtype, nbytes, tolist(), tobytes()",
                "Host zero-copy",
                "Contiguous f32/f64/i32 memory buffers compatible with memoryview() and numpy.asarray().",
            ),
            (
                "DeviceBufferF32",
                "d = ctx.upload(arr); ctx.dispatch_silu_mul_device(g, u, d, synchronize=False); ctx.sync()",
                "methods: upload(x), alloc(n), download(), is_on_gpu(), backend_name(), sync(), __cuda_array_interface__ (CUDA only) | 12 dispatch_*_device ops (batched on Vulkan up to 64 ops with synchronize=False)",
                "CUDA / Vulkan VRAM / Host fallback",
                "Persistent buffer for all 14 Slang AOT kernels without per-op host copies; CUDA exposes zero-copy __cuda_array_interface__.",
            ),
            (
                "ganja",
                "payload = vm.ganja.to_ganja_payload(scene)",
                "GanjaScene, to_ganja_json, to_ganja_payload",
                "Host JSON schema",
                "Zero-dependency JSON payload exporter compatible with ganja.js viewers.",
            ),
            (
                "catalog",
                'vm.catalog(section="gpu")',
                "section: optional key, print_tree: bool = True",
                "Host",
                "Prints and returns this static tree (sections: gpu, ga, pga, cga, sta, hyperbolic, quant, manifolds, buffers).",
            ),
            (
                "audit",
                'vm.audit.run_gpu_audit(backends="available", reference="cpu", seed=42, n_random=64)',
                "backends, reference, kernels=None, include_fuzz=True, include_contracts=True, soak_iters=32",
                "CUDA / Vulkan / CPU-SIMD",
                "Runs 60 domain oracles + 12 seeded fuzz checks + contract/NaN/soak tests + JSON baseline diff.",
            ),
        ],
    ),
}


def catalog(section: Optional[str] = None, print_tree: bool = True) -> str:
    """Print and return a lightweight static tree catalog of versorc_math APIs."""
    from . import __version__

    if section is not None:
        key = section.strip().lower()
        if key not in _SECTIONS:
            valid = ", ".join(_SECTIONS.keys())
            raise ValueError(f"Unknown catalog section {section!r}. Valid sections: {valid}")
        items = [(key, _SECTIONS[key])]
    else:
        items = list(_SECTIONS.items())

    lines = [f"versorc_math v{__version__} Method & Backend Catalog"]
    for s_idx, (key, (title, entries)) in enumerate(items):
        is_last_sec = s_idx == len(items) - 1
        sec_branch = "`--" if is_last_sec else "|--"
        sec_cont = "    " if is_last_sec else "|   "
        lines.append(f"{sec_branch} [{key}] {title}")
        for e_idx, (name, usage, params, backend, desc) in enumerate(entries):
            is_last_e = e_idx == len(entries) - 1
            e_branch = "`--" if is_last_e else "|--"
            e_cont = "    " if is_last_e else "|   "
            lines.append(f"{sec_cont}{e_branch} {name}  [{backend}]")
            lines.append(f"{sec_cont}{e_cont}   use   : {usage}")
            lines.append(f"{sec_cont}{e_cont}   params: {params}")
            lines.append(f"{sec_cont}{e_cont}   desc  : {desc}")

    text = "\n".join(lines)
    if print_tree:
        print(text)
    return text
