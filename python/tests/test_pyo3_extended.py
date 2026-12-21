# ============================================================================
# VERSORC-MATH: EXTENDED PYO3 & VULKAN DISPATCH VALIDATION SUITE
# License: Apache-2.0
# ============================================================================

import array
import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import versorc_math as vm
from versorc_math import (
    CayleyKleinSpace,
    Clifford3BitTensor,
    DualQuaternion,
    PgaLine,
    PgaMotor,
    PgaPlane,
    PgaPoint,
    Quaternion,
    VersorBufferF32,
    VersorBufferI32,
    project_to_d8,
    project_to_e8,
)

try:
    import numpy as np  # Optional interop test support only.
    HAS_NUMPY = True
except ImportError:
    np = None
    HAS_NUMPY = False


def assert_vec_close(test_case, actual, expected, abs_tol=1e-5):
    test_case.assertEqual(len(actual), len(expected))
    for i, (a, e) in enumerate(zip(actual, expected)):
        test_case.assertTrue(
            math.isclose(a, e, abs_tol=abs_tol),
            f"Index {i}: expected {e}, got {a}",
        )


class TestExtendedPyo3Bindings(unittest.TestCase):
    def test_pga_entities_python(self):
        p1 = PgaPoint(0.0, 0.0, 3.0)
        self.assertEqual(p1.to_tuple(), (0.0, 0.0, 3.0))
        assert_vec_close(self, p1.to_list(), [0.0, 0.0, 3.0], abs_tol=1e-6)
        buf = p1.to_buffer()
        self.assertIsInstance(buf, VersorBufferF32)
        self.assertEqual(buf.shape, (3,))
        assert_vec_close(self, buf.tolist(), [0.0, 0.0, 3.0], abs_tol=1e-6)
        with memoryview(p1) as view:
            self.assertEqual(view.shape, (3,))
            assert_vec_close(self, view.tolist(), [0.0, 0.0, 3.0], abs_tol=1e-6)

        plane = PgaPlane(0.0, 0.0, 1.0, 0.0)
        self.assertTrue(math.isclose(plane.distance_to_point(p1), 3.0, abs_tol=1e-5))

        p_refl = plane.reflect_point(p1)
        self.assertTrue(math.isclose(p_refl.z, -3.0, abs_tol=1e-5))

        p0 = PgaPoint.origin()
        line = PgaLine.from_points(p0, p1)
        p_proj = line.project_point(PgaPoint(2.0, 0.0, 1.5))
        self.assertTrue(math.isclose(p_proj.x, 0.0, abs_tol=1e-5))
        self.assertTrue(math.isclose(p_proj.z, 1.5, abs_tol=1e-5))

    def test_quaternion_and_dual_quaternion_python(self):
        q = Quaternion.from_axis_angle([0.0, 0.0, 1.0], math.pi / 2.0)
        v_rot = q.rotate_vector([1.0, 0.0, 0.0])
        assert_vec_close(self, v_rot, [0.0, 1.0, 0.0], abs_tol=1e-5)

        dq = DualQuaternion.from_rotation_translation(q, [0.0, 5.0, 0.0])
        pt_trans = dq.transform_point([1.0, 0.0, 0.0])
        assert_vec_close(self, pt_trans, [0.0, 6.0, 0.0], abs_tol=1e-5)

        dq_id = DualQuaternion.from_rotation_translation(Quaternion(), [0.0, 0.0, 0.0])
        dq_mid = dq_id.sclerp(dq, 0.5)
        pt_mid = dq_mid.transform_point([1.0, 0.0, 0.0])
        self.assertTrue(
            math.isclose(pt_mid[1], 2.5 + math.sin(math.pi / 4.0), abs_tol=1e-4)
        )

    def test_cayley_klein_space_python(self):
        ck = CayleyKleinSpace.hyperbolic()
        self.assertTrue(math.isclose(ck.tau, -1.0, abs_tol=1e-5))

        p0 = array.array("f", [0.0, 0.0, 0.0])
        p1 = array.array("f", [0.5, 0.0, 0.0])

        dist = ck.distance(p0, p1)
        self.assertTrue(math.isclose(dist, math.log(3.0), rel_tol=1e-4))
        self.assertTrue(math.isclose(ck.conformal_factor(p0), 2.0, abs_tol=1e-5))

    def test_e8_and_d8_lattice_projection_python(self):
        x = array.array("f", [0.9, 1.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        proj_e8 = project_to_e8(x)
        proj_d8 = project_to_d8(x)

        self.assertIsInstance(proj_e8, VersorBufferF32)
        self.assertIsInstance(proj_d8, VersorBufferI32)
        self.assertEqual(len(proj_d8), 8)
        self.assertEqual(proj_d8[0], 1)
        self.assertEqual(proj_d8[1], 1)
        assert_vec_close(self, proj_e8.tolist(), [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], abs_tol=1e-5)
        self.assertEqual(proj_d8.tolist(), [1, 1, 0, 0, 0, 0, 0, 0])

    def test_clifford_3bit_effective_bpw_and_validation(self):
        rows, cols = 32, 256
        rng = random.Random(7)
        weights = [[rng.gauss(0.0, 1.0) for _ in range(cols)] for _ in range(rows)]
        tensor = Clifford3BitTensor.from_buffer(weights)
        self.assertTrue(math.isclose(tensor.effective_bpw, 4.0, abs_tol=1e-5))
        self.assertEqual(tensor.bytes_per_row, 128)
        self.assertEqual(len(tensor.to_bytes()), rows * 128)

        with self.assertRaises(ValueError):
            Clifford3BitTensor.from_buffer([[1.0] * 64])


class TestVulkanGpuComputeContextPython(unittest.TestCase):
    def setUp(self):
        if not hasattr(vm, "GpuComputeContext"):
            self.skipTest("Built without vulkan feature")
        self.devices = vm.GpuComputeContext.probe_devices()
        if not self.devices:
            self.skipTest("No physical CUDA/Vulkan GPU available in this environment")
        try:
            self.ctx = vm.GpuComputeContext.init("vulkan")
        except Exception as exc:
            self.skipTest(f"Vulkan physical GPU unavailable: {exc}")

    def test_probe_devices_and_core_shaders(self):
        self.assertIsInstance(self.devices, list)
        self.assertGreater(len(self.devices), 0)
        self.assertIn("name", self.devices[0])
        self.assertIn("is_discrete", self.devices[0])

        a = array.array("f", [1.0, 2.0, 3.0, 4.0])
        b = array.array("f", [10.0, 20.0, 30.0, 40.0])
        c = self.ctx.dispatch_vec_add(a, b)
        assert_vec_close(self, c.tolist(), [11.0, 22.0, 33.0, 44.0], abs_tol=1e-5)

        gate = [0.0, 2.0, -2.0, 10.0]
        up = [5.0, 1.0, 1.0, 2.0]
        swiglu = self.ctx.dispatch_silu_mul(gate, up).tolist()
        expected_swiglu = [(g / (1.0 + math.exp(-g))) * u for g, u in zip(gate, up)]
        assert_vec_close(self, swiglu, expected_swiglu, abs_tol=1e-5)

        rng = random.Random(11)
        x = [rng.gauss(0.0, 1.0) for _ in range(512)]
        gamma = [1.0] * 512
        normed = self.ctx.dispatch_rmsnorm(x, gamma, 1e-5).tolist()
        rms = math.sqrt(sum(v * v for v in x) / len(x) + 1e-5)
        expected_normed = [v / rms for v in x]
        assert_vec_close(self, normed, expected_normed, abs_tol=1e-4)

        q = [rng.gauss(0.0, 1.0) for _ in range(4 * 64)]
        rope_out = self.ctx.dispatch_rope(q, 10, 4, 64, 10000.0, True)
        self.assertEqual(rope_out.shape, (4 * 64,))
        self.assertTrue(any(abs(u - v) > 1e-4 for u, v in zip(q, rope_out.tolist())))

    def test_ga_and_hyperbolic_vulkan_dispatchers(self):
        cl = self.ctx.dispatch_cl3_batch(
            [[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            [[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            op_code=0,
        )
        self.assertEqual(cl.shape, (1, 8))
        assert_vec_close(self, cl.tolist()[0], [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], abs_tol=1e-5)

        pb = self.ctx.dispatch_poincare_batch(
            [[0.0, 0.0, 0.0]],
            [[0.5, 0.0, 0.0]],
            op_code=0,
        )
        self.assertEqual(pb.shape, (1, 3))
        assert_vec_close(self, pb.tolist()[0], [0.5, 0.0, 0.0], abs_tol=1e-5)

        pd = self.ctx.dispatch_poincare_distance([[0.0, 0.0, 0.0]], [[0.6, 0.0, 0.0]])
        self.assertEqual(pd.shape, (1,))
        self.assertTrue(math.isclose(pd[0], math.log(4.0), abs_tol=1e-4))

        motor = PgaMotor(translation=[1.0, 2.0, 3.0])
        pg = self.ctx.dispatch_pga_transform([[1.0, 0.0, 0.0]], motor)
        self.assertEqual(pg.shape, (1, 3))
        assert_vec_close(self, pg.tolist()[0], [2.0, 2.0, 3.0], abs_tol=1e-5)

        cg = self.ctx.dispatch_cga_transform([[1.0, 2.0, 3.0]], op_type=1, params=[2.0, 0.0, 0.0])
        self.assertEqual(cg.shape, (1, 3))
        assert_vec_close(self, cg.tolist()[0], [2.0, 4.0, 6.0], abs_tol=1e-5)

    @unittest.skipUnless(HAS_NUMPY, "Optional NumPy GPU buffer test requires numpy installed")
    def test_vulkan_numpy_buffer_interop(self):
        a = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        b = np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float32)
        out = self.ctx.dispatch_vec_add(a, b)
        out_arr = np.asarray(out)
        self.assertTrue(np.shares_memory(out_arr, memoryview(out)))
        np.testing.assert_allclose(out_arr, [1.5, 3.5, 5.5, 7.5], atol=1e-5)


class TestUniversalComputeContextPython(unittest.TestCase):
    def test_alias_and_cpu_fallback_all_kernels(self):
        self.assertIs(vm.UniversalComputeContext, vm.GpuComputeContext)
        cpu = vm.UniversalComputeContext.init("cpu")
        self.assertEqual(cpu.backend_name(), "CPU-SIMD")
        self.assertFalse(cpu.is_gpu_active())
        caps = cpu.capabilities()
        self.assertEqual(caps["backend"], "CPU-SIMD")
        self.assertTrue(caps["supports_float64"])

        a = [float(i) * 0.25 for i in range(129)]
        b = [1.5 - float(i) * 0.1 for i in range(129)]
        gate = [math.sin(i * 0.09) for i in range(129)]
        up = [math.cos(i * 0.07) for i in range(129)]
        x = [math.sin(i * 0.05) for i in range(512)]
        gamma = [0.75 + 0.001 * i for i in range(512)]
        q = [math.sin(i * 0.04) for i in range(4 * 64)]
        cl_a = [[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 8
        cl_b = [[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 8
        u = [[0.1, 0.2, -0.1], [0.0, 0.0, 0.0]]
        v = [[-0.2, 0.1, 0.2], [0.6, 0.0, 0.0]]
        motor = PgaMotor(translation=[1.0, -2.0, 3.0], rotation_axis=[0.0, 0.0, 1.0], angle_rad=0.5)

        ref = {
            "vec_add": cpu.dispatch_vec_add(a, b).tolist(),
            "silu_mul": cpu.dispatch_silu_mul(gate, up).tolist(),
            "rmsnorm": cpu.dispatch_rmsnorm(x, gamma, 1e-5).tolist(),
            "rope": cpu.dispatch_rope(q, 7, 4, 64, 10000.0, True).tolist(),
            "cl3": cpu.dispatch_cl3_batch(cl_a, cl_b, op_code=0).tolist(),
            "poincare": cpu.dispatch_poincare_batch(u, v, op_code=0).tolist(),
            "pdist": cpu.dispatch_poincare_distance(u, v).tolist(),
            "pga": cpu.dispatch_pga_transform(u, motor).tolist(),
            "cga": cpu.dispatch_cga_transform(u, op_type=1, params=[2.5, 0.0, 0.0]).tolist(),
        }

        for backend in ("auto", "cuda", "vulkan"):
            try:
                ctx = vm.UniversalComputeContext.init(backend)
            except ValueError:
                continue
            assert_vec_close(self, ctx.dispatch_vec_add(a, b).tolist(), ref["vec_add"], abs_tol=1e-5)
            assert_vec_close(self, ctx.dispatch_silu_mul(gate, up).tolist(), ref["silu_mul"], abs_tol=1e-5)
            assert_vec_close(self, ctx.dispatch_rmsnorm(x, gamma, 1e-5).tolist(), ref["rmsnorm"], abs_tol=1e-4)
            assert_vec_close(self, ctx.dispatch_rope(q, 7, 4, 64, 10000.0, True).tolist(), ref["rope"], abs_tol=1e-5)
            for row_act, row_ref in zip(ctx.dispatch_cl3_batch(cl_a, cl_b, op_code=0).tolist(), ref["cl3"]):
                assert_vec_close(self, row_act, row_ref, abs_tol=1e-5)
            for row_act, row_ref in zip(ctx.dispatch_poincare_batch(u, v, op_code=0).tolist(), ref["poincare"]):
                assert_vec_close(self, row_act, row_ref, abs_tol=1e-5)
            assert_vec_close(self, ctx.dispatch_poincare_distance(u, v).tolist(), ref["pdist"], abs_tol=1e-4)
            for row_act, row_ref in zip(ctx.dispatch_pga_transform(u, motor).tolist(), ref["pga"]):
                assert_vec_close(self, row_act, row_ref, abs_tol=1e-5)
            for row_act, row_ref in zip(ctx.dispatch_cga_transform(u, op_type=1, params=[2.5, 0.0, 0.0]).tolist(), ref["cga"]):
                assert_vec_close(self, row_act, row_ref, abs_tol=1e-5)

            # New 4 Slang AOT batch kernels: Cl2, Quat/DualQuat, STA, Quant/Lattice
            cl2_a = [[2.0, 1.0, -0.5, 0.25], [1.0, 0.0, 2.0, -1.0]]
            cl2_b = [[0.5, -1.0, 1.5, 0.75], [2.0, 1.0, -0.5, 0.0]]
            for row_act, row_ref in zip(
                ctx.dispatch_cl2_batch(cl2_a, cl2_b, op_code=0).tolist(),
                cpu.dispatch_cl2_batch(cl2_a, cl2_b, op_code=0).tolist(),
            ):
                assert_vec_close(self, row_act, row_ref, abs_tol=1e-5)

            qa = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
            qb = [[math.cos(0.4), 0.0, 0.0, math.sin(0.4)], [1.0, 0.0, 0.0, 0.0]]
            for row_act, row_ref in zip(
                ctx.dispatch_quat_batch(qa, qb, op_code=0).tolist(),
                cpu.dispatch_quat_batch(qa, qb, op_code=0).tolist(),
            ):
                assert_vec_close(self, row_act, row_ref, abs_tol=1e-5)

            dq = [[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0], [1.0, 0.0, 0.0, 0.0, 0.0, -0.5, 0.25, 0.5]]
            for row_act, row_ref in zip(
                ctx.dispatch_quat_batch(qa, dq, op_code=2).tolist(),
                cpu.dispatch_quat_batch(qa, dq, op_code=2).tolist(),
            ):
                assert_vec_close(self, row_act, row_ref, abs_tol=1e-5)

            sta_in = [[2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5]]
            for op in (0, 1):
                for row_act, row_ref in zip(
                    ctx.dispatch_sta_batch(sta_in, op_code=op).tolist(),
                    cpu.dispatch_sta_batch(sta_in, op_code=op).tolist(),
                ):
                    assert_vec_close(self, row_act, row_ref, abs_tol=1e-5)

            ql_in = [[0.3, -0.7, 1.2, 0.9, -1.4, 0.25, 0.8, -0.1]]
            for op in (0, 1, 2):
                for row_act, row_ref in zip(
                    ctx.dispatch_quant_lattice_batch(ql_in, op_code=op).tolist(),
                    cpu.dispatch_quant_lattice_batch(ql_in, op_code=op).tolist(),
                ):
                    assert_vec_close(self, row_act, row_ref, abs_tol=1e-5)

        text = vm.catalog(print_tree=False)
        self.assertIn("dispatch_cl2_batch", text)
        self.assertIn("dispatch_quant_lattice_batch", text)
        gpu_only = vm.catalog(section="gpu", print_tree=False)
        self.assertIn("UniversalComputeContext", gpu_only)
        with self.assertRaises(ValueError):
            vm.catalog(section="nonexistent", print_tree=False)

    def test_gpu_domain_audit_module(self):
        cases = vm.audit.list_audit_cases()
        self.assertEqual(len(cases), 60)
        all_cases = vm.audit.list_audit_cases(include_fuzz=True, include_contracts=True)
        self.assertEqual(len(all_cases), 76)
        report = vm.audit.run_gpu_audit(
            backends="available",
            reference="cpu",
            include_fuzz=True,
            n_random=64,
            seed=42,
            include_contracts=True,
            soak_iters=16,
            print_report=False,
            strict=False,
        )
        self.assertTrue(report.passed, msg=report.format_table())
        self.assertGreaterEqual(len(report.tested_backends), 1)
        data = report.to_dict()
        self.assertEqual(data["failed_checks"], 0)
        diff = vm.audit.compare_audit_reports(data, report)
        self.assertTrue(diff.passed, msg=diff.format_summary())

    def test_persistent_device_buffer_chain_and_aliasing_guard(self):
        for backend in ("cpu", "vulkan", "cuda"):
            try:
                ctx = vm.UniversalComputeContext.init(backend)
            except ValueError:
                continue
            n = 128
            gate = [math.sin(i * 0.05) * 2.0 for i in range(n)]
            up = [math.cos(i * 0.07) * 1.5 for i in range(n)]
            add = [math.sin(i * 0.11) for i in range(n)]
            gamma = [1.0 + 0.1 * math.cos(i * 0.03) for i in range(n)]

            g_d = ctx.upload(gate)
            u_d = ctx.upload(up)
            a_d = ctx.upload(add)
            gm_d = ctx.upload(gamma)
            o_d = ctx.alloc(n)
            rn_d = ctx.alloc(n)

            self.assertEqual(len(o_d), n)
            self.assertEqual(o_d.is_on_gpu(), backend in ("vulkan", "cuda"))
            if backend == "vulkan":
                self.assertIn("Vulkan", o_d.backend_name())

            ctx.dispatch_silu_mul_device(g_d, u_d, o_d, synchronize=False)
            ctx.dispatch_vec_add_device(a_d, o_d, synchronize=False)
            ctx.dispatch_rmsnorm_device(o_d, gm_d, rn_d, eps=1e-5, synchronize=True)

            out_chain = rn_d.download().tolist()
            ref_mid = ctx.dispatch_vec_add(ctx.dispatch_silu_mul(gate, up), add).tolist()
            ref_out = ctx.dispatch_rmsnorm(ref_mid, gamma, 1e-5).tolist()
            assert_vec_close(self, out_chain, ref_out, abs_tol=1e-5)

            # Aliased output buffer must raise ValueError rather than deadlock
            with self.assertRaises(ValueError):
                ctx.dispatch_vec_add_device(o_d, o_d)
            with self.assertRaises(ValueError):
                ctx.dispatch_silu_mul_device(g_d, u_d, g_d)

            # Cl3 persistent batch op
            cl3_a = [[math.sin(i * 0.1 + k * 0.2) for k in range(8)] for i in range(16)]
            cl3_b = [[math.cos(i * 0.1 + k * 0.3) for k in range(8)] for i in range(16)]
            ca_d = ctx.upload([x for row in cl3_a for x in row])
            cb_d = ctx.upload([x for row in cl3_b for x in row])
            co_d = ctx.alloc(16 * 8)
            ctx.dispatch_cl3_batch_device(ca_d, cb_d, co_d, op_code=0, synchronize=True)
            cl3_ref = [x for row in ctx.dispatch_cl3_batch(cl3_a, cl3_b, op_code=0).tolist() for x in row]
            assert_vec_close(self, co_d.download().tolist(), cl3_ref, abs_tol=1e-5)

            # Remaining 8 device-resident Slang AOT kernels
            # 5. rope_device (in-place)
            rope_in = [math.sin(i * 0.09) for i in range(4 * 16)]
            rp_d = ctx.upload(rope_in)
            ctx.dispatch_rope_device(rp_d, pos=13, n_heads=4, head_dim=16, rope_theta=10000.0, is_neox=True, synchronize=True)
            rp_ref = ctx.dispatch_rope(rope_in, 13, 4, 16, 10000.0, True).tolist()
            assert_vec_close(self, rp_d.download().tolist(), rp_ref, abs_tol=1e-5)

            # 6. pga_transform_device ([N*4] xyzw)
            pts3 = [[math.sin(i * 0.13) * 2.0, math.cos(i * 0.17) * 1.5, math.sin(i * 0.21)] for i in range(20)]
            pts4_flat = [v for p in pts3 for v in (p[0], p[1], p[2], 1.0)]
            motor = vm.PgaMotor([1.0, -0.5, 0.25], [0.2, 0.7, -0.5], 0.9)
            p_in_d = ctx.upload(pts4_flat)
            p_out_d = ctx.alloc(len(pts4_flat))
            ctx.dispatch_pga_transform_device(p_in_d, p_out_d, motor, synchronize=True)
            p_ref3 = ctx.dispatch_pga_transform(pts3, motor).tolist()
            p_act4 = p_out_d.download().tolist()
            for idx, r3 in enumerate(p_ref3):
                assert_vec_close(self, p_act4[idx * 4 : idx * 4 + 3], r3, abs_tol=1e-5)

            # 7. cga_transform_device ([N*4] xyzw)
            c_out_d = ctx.alloc(len(pts4_flat))
            ctx.dispatch_cga_transform_device(p_in_d, c_out_d, op_type=0, sphere_center=[0.5, -0.25, 0.75], sphere_radius=2.5, synchronize=True)
            c_ref3 = ctx.dispatch_cga_transform(pts3, 0, [0.5, -0.25, 0.75], 2.5).tolist()
            c_act4 = c_out_d.download().tolist()
            for idx, r3 in enumerate(c_ref3):
                assert_vec_close(self, c_act4[idx * 4 : idx * 4 + 3], r3, abs_tol=1e-5)

            # 8. cl2_batch_device
            cl2_a = [[2.2, 0.3, -0.4, 0.2] for _ in range(12)]
            cl2_b = [[0.5, -0.1, 0.8, -0.3] for _ in range(12)]
            c2a_d = ctx.upload([x for row in cl2_a for x in row])
            c2b_d = ctx.upload([x for row in cl2_b for x in row])
            c2o_d = ctx.alloc(12 * 4)
            ctx.dispatch_cl2_batch_device(c2a_d, c2b_d, c2o_d, op_code=0, synchronize=True)
            c2_ref = [x for row in ctx.dispatch_cl2_batch(cl2_a, cl2_b, op_code=0).tolist() for x in row]
            assert_vec_close(self, c2o_d.download().tolist(), c2_ref, abs_tol=1e-5)

            # 9. quat_batch_device (op=2 dual quaternion)
            qa = [[1.0, -0.5, 0.25, 0.0] for _ in range(10)]
            dq = [[1.0, 0.0, 0.0, 0.0, 0.0, 0.5, -0.25, 0.75] for _ in range(10)]
            qa_d = ctx.upload([x for row in qa for x in row])
            dq_d = ctx.upload([x for row in dq for x in row])
            qo_d = ctx.alloc(10 * 4)
            ctx.dispatch_quat_batch_device(qa_d, dq_d, qo_d, op_code=2, synchronize=True)
            q_ref = [x for row in ctx.dispatch_quat_batch(qa, dq, op_code=2).tolist() for x in row]
            assert_vec_close(self, qo_d.download().tolist(), q_ref, abs_tol=1e-5)

            # 10. poincare_batch_device (op=0 Mobius add)
            pu = [[0.1, -0.2, 0.15] for _ in range(12)]
            pv = [[-0.05, 0.25, -0.1] for _ in range(12)]
            pu_d = ctx.upload([x for row in pu for x in row])
            pv_d = ctx.upload([x for row in pv for x in row])
            po_d = ctx.alloc(12 * 3)
            ctx.dispatch_poincare_batch_device(pu_d, pv_d, po_d, op_code=0, synchronize=True)
            po_ref = [x for row in ctx.dispatch_poincare_batch(pu, pv, op_code=0).tolist() for x in row]
            assert_vec_close(self, po_d.download().tolist(), po_ref, abs_tol=1e-5)

            # 11. sta_batch_device (op=1)
            st_in = [[1.5, 0.3, -0.2, 0.4, 0.1, -0.3, 0.2, 0.5] for _ in range(12)]
            sti_d = ctx.upload([x for row in st_in for x in row])
            sto_d = ctx.alloc(12 * 8)
            ctx.dispatch_sta_batch_device(sti_d, sto_d, op_code=1, synchronize=True)
            st_ref = [x for row in ctx.dispatch_sta_batch(st_in, op_code=1).tolist() for x in row]
            assert_vec_close(self, sto_d.download().tolist(), st_ref, abs_tol=1e-5)

            # 12. quant_lattice_batch_device (op=0 E8)
            ql_in = [[0.3, -0.7, 1.2, 0.9, -1.4, 0.25, 0.8, -0.1] for _ in range(12)]
            qli_d = ctx.upload([x for row in ql_in for x in row])
            qlo_d = ctx.alloc(12 * 8)
            ctx.dispatch_quant_lattice_batch_device(qli_d, qlo_d, op_code=0, synchronize=True)
            ql_ref = [x for row in ctx.dispatch_quant_lattice_batch(ql_in, op_code=0).tolist() for x in row]
            assert_vec_close(self, qlo_d.download().tolist(), ql_ref, abs_tol=1e-5)

            # __cuda_array_interface__ contract
            if backend == "cuda":
                cai = o_d.__cuda_array_interface__
                self.assertEqual(cai["shape"], (n,))
                self.assertEqual(cai["typestr"], "<f4")
                self.assertEqual(cai["version"], 3)
                self.assertGreater(cai["data"][0], 0)
            else:
                with self.assertRaises(AttributeError):
                    _ = o_d.__cuda_array_interface__

        # Backward-compatible CgaPoint | Sequence[float] input
        sph = vm.CgaSphere(0.0, 0.0, 0.0, 2.0)
        p_obj = vm.CgaPoint(4.0, 0.0, 0.0)
        assert_vec_close(
            self,
            sph.invert_in_sphere(p_obj).to_euclidean(),
            sph.invert_in_sphere([4.0, 0.0, 0.0]).to_euclidean(),
            abs_tol=1e-6,
        )
        cm = vm.CgaConformalMotor.from_translation(1.0, -2.0, 3.0)
        assert_vec_close(
            self,
            cm.transform_point(p_obj).to_euclidean(),
            cm.transform_point([4.0, 0.0, 0.0]).to_euclidean(),
            abs_tol=1e-6,
        )

    def test_low_level_vrc_rotor_and_sp2_bindings(self):
        # 1. VrcLine64 encode/decode + geometric/wedge/contraction/add/sandwich
        a = vm.VrcLine64([1.0, 2.0, 3.0, -4.0, 0.5, -0.25, 1.5, 0.0], [1, 2, 4, 0, 1, 2, 4, 0])
        b = vm.VrcLine64([2.0, -1.0, 0.5, 1.0, 0.25, 0.5, -1.0, 0.0], [2, 1, 4, 0, 2, 1, 4, 0])
        assert_vec_close(self, a.to_f64_list(), [1.0, 2.0, 3.0, -4.0, 0.5, -0.25, 1.5, 0.0], abs_tol=1e-8)
        self.assertEqual(len(a.scales), 8)
        self.assertEqual(len(a.blades), 8)
        self.assertEqual(len(a.meta), 8)
        a32 = vm.VrcLine64.from_f32([1.0, -2.0, 0.5, 0.25, 0.0, 3.0, -1.5, 4.0], [0, 1, 2, 4, 0, 1, 2, 4])
        assert_vec_close(self, a32.to_f32_list(), [1.0, -2.0, 0.5, 0.25, 0.0, 3.0, -1.5, 4.0], abs_tol=1e-6)
        gp = a.geo_mul(b)
        self.assertEqual(len(gp.to_f64_list()), 8)
        self.assertEqual(gp.blades[0] & 0x0F, 3)  # e1 * e2 = e12
        self.assertTrue(math.isclose(gp.to_f64_list()[0], 2.0, abs_tol=1e-8))
        wd = a.wedge(b)
        self.assertEqual(len(wd.to_f64_list()), 8)
        lc = a.left_contraction(b)
        self.assertEqual(len(lc.to_f64_list()), 8)
        sa = a.add_same_blade(a)
        assert_vec_close(self, sa.to_f64_list(), [2.0 * v for v in a.to_f64_list()], abs_tol=1e-8)
        arb = a.add_arbitrary_scale(vm.VrcLine64([0.5, 0.25, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1, 2, 4, 0, 1, 2, 4, 0]))
        self.assertTrue(math.isclose(arb.to_f64_list()[0], 1.5, abs_tol=1e-8))
        unit_r = vm.VrcLine64([1.0] * 8, [0] * 8)
        assert_vec_close(self, unit_r.versor_sandwich_unit(a).to_f64_list(), a.to_f64_list(), abs_tol=1e-8)

        # 2. VrcQuire64 exact cancellation & merge
        q = vm.VrcQuire64()
        q.accumulate_f64(1.0e20)
        q.accumulate_f64(1.0)
        q.accumulate_f64(-1.0e20)
        self.assertEqual(q.to_f64(), 1.0)
        self.assertEqual(q.count, 3)
        self.assertEqual(q.base_exp, -128)
        q2 = vm.VrcQuire64()
        q2.accumulate_line(vm.VrcLine64([0.5, -0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0] * 8))
        q.merge(q2)
        self.assertEqual(q.to_f64(), 1.25)
        self.assertEqual(vm.VrcQuire64.sum_f64_exact([1.0e18, 2.5, -1.0e18]), 2.5)
        dot_val = vm.VrcQuire64.dot_f32_exact(
            array.array("f", [1.0e6, 1.0, -1.0e6]),
            array.array("f", [1.0e6, 2.0, 1.0e6]),
        )
        self.assertEqual(dot_val, 2.0)
        with self.assertRaises(ValueError):
            q.merge(vm.VrcQuire64(base_exp=-64))
        with self.assertRaises(ValueError):
            vm.VrcQuire64.dot_f32_exact([1.0, 2.0], [1.0])

        # 3. Cl3Rotor alignment, composition, orthogonality, MOPAC p/d matrices
        rotor, norm = vm.Cl3Rotor.align_z_to_vec(1.0, 2.0, 2.0)
        self.assertTrue(math.isclose(norm, 3.0, abs_tol=1e-12))
        z_rot = rotor.rotate_vec([0.0, 0.0, 1.0])
        assert_vec_close(self, z_rot, [1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0], abs_tol=1e-12)
        r_unit = vm.Cl3Rotor.align_z_to_unit_vec(0.0, 0.0, -1.0)
        assert_vec_close(self, r_unit.rotate_vec([0.0, 0.0, 1.0]), [0.0, 0.0, -1.0], abs_tol=1e-12)
        composed = rotor.compose(r_unit)
        composed.renormalize()
        r_norm2 = composed.s**2 + composed.b23**2 + composed.b31**2 + composed.b12**2
        self.assertTrue(math.isclose(r_norm2, 1.0, abs_tol=1e-12))
        basis = rotor.to_basis_vectors()
        for i in range(3):
            for j in range(3):
                dot = sum(basis[i][k] * basis[j][k] for k in range(3))
                self.assertTrue(math.isclose(dot, 1.0 if i == j else 0.0, abs_tol=1e-12))
        p_mat = rotor.to_mopac_p_matrix()
        p_fast = vm.Cl3Rotor.mopac_p_from_vec_with_r(1.0, 2.0, 2.0, 3.0)
        for row_a, row_b in zip(p_mat, p_fast):
            assert_vec_close(self, row_a, row_b, abs_tol=1e-12)
        d_mat = rotor.to_d_orbital_matrix()
        p_pd, d_pd = vm.Cl3Rotor.mopac_pd_from_vec_with_r(1.0, 2.0, 2.0, 3.0)
        self.assertEqual(len(d_mat), 5)
        for row_a, row_b in zip(p_mat, p_pd):
            assert_vec_close(self, row_a, row_b, abs_tol=1e-12)
        for row_a, row_b in zip(d_mat, d_pd):
            assert_vec_close(self, row_a, row_b, abs_tol=1e-12)

        # 4. solve_sp2_dense on a symmetric block-diagonal matrix (exact closed-shell trace & idempotency)
        n = 6
        offsets = [0, 3, 6]
        fock = [[0.0] * n for _ in range(n)]
        for i in range(n):
            fock[i][i] = -10.0 if i % 2 == 0 else 4.0
        for b in (0, 3):
            fock[b][b + 1] = fock[b + 1][b] = 0.25
            fock[b + 1][b + 2] = fock[b + 2][b + 1] = -0.15
        density, diag = vm.solve_sp2_dense(fock, offsets, n_occ=3, tau=1e-10, max_iter=40, diff_tol=1e-10, trace_tol=1e-10)
        self.assertTrue(diag["converged"])
        self.assertEqual(len(density), n)
        trace = sum(density[i][i] for i in range(n))
        self.assertTrue(math.isclose(trace, 6.0, abs_tol=1e-9))
        # P^2 == 2 * P for closed-shell density
        for i in range(n):
            for j in range(n):
                p2_ij = sum(density[i][k] * density[k][j] for k in range(n))
                self.assertTrue(math.isclose(p2_ij, 2.0 * density[i][j], abs_tol=1e-8))
        with self.assertRaises(ValueError):
            vm.solve_sp2_dense([[1.0, 0.0], [0.0, 1.0]], [0, 1, 3], n_occ=1)
        with self.assertRaises(ValueError):
            vm.solve_sp2_dense([[1.0, float("nan")], [0.0, 1.0]], [0, 2], n_occ=1)

    def test_poincare64_cayley_klein_continuity_and_cga_plane_sign(self):
        # 1. PoincarePoint64 preserves near-boundary precision up to k = 12 (beyond f32 clamp)
        v = vm.PoincarePoint64([0.0, 0.35])
        u = vm.PoincarePoint64([1.0 - 1e-10, 0.0])
        d_f64 = u.geodesic_distance(v)
        self.assertTrue(math.isfinite(d_f64) and d_f64 > 23.0)
        m = u.mobius_add(v)
        self.assertLess(m.norm(), 1.0)
        # Roundtrip Klein conversion (in Klein coords 1 - ||k|| ~ (1 - ||u||)^2 / 2, ~12 digits lost at 1-1e-6 in f64)
        u_klein = vm.PoincarePoint64([1.0 - 1e-5, 0.0])
        u_rt = vm.PoincarePoint64.from_klein(u_klein.to_klein())
        self.assertTrue(math.isclose(u_rt.coords[0], u_klein.coords[0], rel_tol=1e-10))
        # At 1 - 1e-10, to_klein -> from_klein saturates safely inside ||x|| < 1
        self.assertLess(vm.PoincarePoint64.from_klein(u.to_klein()).norm(), 1.0)
        mid = vm.PoincarePoint64.einstein_midpoint([vm.PoincarePoint64([0.0, 0.0]), v], [1.0, 1.0])
        self.assertEqual(mid.dim(), 2)
        self.assertGreater(mid.coords[1], 0.0)

        # 2. CayleyKleinSpace geodesic_distance continuous across |tau| = 1e-7 (matches lambda_0 = 2)
        p0, p1 = [0.1, 0.0, 0.0], [0.2, 0.0, 0.0]
        d_euc = vm.CayleyKleinSpace.euclidean().distance(p0, p1)
        self.assertTrue(math.isclose(d_euc, 0.2, abs_tol=1e-6))
        self.assertTrue(math.isclose(vm.CayleyKleinSpace(-2e-7).distance(p0, p1), d_euc, abs_tol=1e-4))
        self.assertTrue(math.isclose(vm.CayleyKleinSpace(2e-7).distance(p0, p1), d_euc, abs_tol=1e-4))

        # 3. CgaCircle.from_sphere_plane obeys n.x - d = 0 (plane z = +3 has d = +3)
        sph = vm.CgaSphere(0.0, 0.0, 0.0, 5.0)
        circle = vm.CgaCircle.from_sphere_plane(sph, [0.0, 0.0, 1.0], 3.0)
        assert_vec_close(self, circle.center, [0.0, 0.0, 3.0], abs_tol=1e-5)
        self.assertTrue(math.isclose(circle.radius, 4.0, abs_tol=1e-5))


if __name__ == "__main__":
    unittest.main()
