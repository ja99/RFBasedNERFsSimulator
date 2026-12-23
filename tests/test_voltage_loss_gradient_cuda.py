"""CPU vs CUDA equivalence, central-difference, and contract tests for voltage_loss_gradient."""

from pathlib import Path
import shutil
import unittest
from unittest.mock import patch

import numpy as np
import torch

from Acquisition import AcquisitionConfig
from BatchFDTD import record_batch, voltage_loss_gradient


def _cuda_skip_reason():
    if not torch.cuda.is_available():
        return "CUDA is unavailable"
    if shutil.which("nvcc") is not None:
        return None
    from torch.utils.cpp_extension import CUDA_HOME
    candidate = Path(CUDA_HOME or "/usr/local/cuda") / "bin" / "nvcc"
    if candidate.is_file():
        return None
    return "nvcc is unavailable for CUDA kernel compilation"


_CUDA_SKIP = _cuda_skip_reason()


def _rel_error(actual, reference):
    denom = np.linalg.norm(reference)
    if denom == 0:
        return float(np.max(np.abs(actual - reference)))
    return float(np.linalg.norm(actual - reference) / denom)


class VoltageLossGradientContractTests(unittest.TestCase):
    def setUp(self):
        self.cfg = AcquisitionConfig(
            grid_shape=(18, 20, 19), pml_thickness=2, standoff_cells=2,
            elements_per_side=2, grid_spacing_m=.00625, pitch_cells=2, samples_per_shot=48,
        )
        self.eps = np.ones(self.cfg.grid_shape, dtype=np.float64)
        self.sig = np.zeros_like(self.eps)
        self.eps[10:14, 6:14, 6:13] = 3.4
        self.sig[10:14, 6:14, 6:13] = .05
        self.xyz = np.array([[11, 9, 9], [12, 11, 10], [10, 7, 8]])
        self.target = np.random.default_rng(7).normal(size=(4, self.cfg.samples_per_shot))

    def test_default_device_matches_explicit_cpu(self):
        for dtype in ("float32", "float64"):
            default_out = voltage_loss_gradient(self.cfg, self.eps, self.sig, self.xyz, self.target, dtype=dtype)
            cpu_out = voltage_loss_gradient(
                self.cfg, self.eps, self.sig, self.xyz, self.target, dtype=dtype, device="cpu"
            )
            for a, b in zip(default_out, cpu_out):
                self.assertIsInstance(a, np.ndarray)
                self.assertEqual(a.shape, b.shape)
                self.assertEqual(a.dtype, b.dtype)
                np.testing.assert_array_equal(a, b)

    def test_invalid_device_rejected(self):
        with self.assertRaisesRegex(ValueError, "CPU and CUDA"):
            voltage_loss_gradient(self.cfg, self.eps, self.sig, self.xyz, self.target, device="meta")

    def test_missing_cuda_raises_runtime_error(self):
        with patch("BatchFDTD.torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                voltage_loss_gradient(self.cfg, self.eps, self.sig, self.xyz, self.target, device="cuda")


@unittest.skipIf(_CUDA_SKIP is not None, _CUDA_SKIP or "")
class VoltageLossGradientCudaTests(unittest.TestCase):
    def setUp(self):
        self.cfg = AcquisitionConfig(
            grid_shape=(20, 22, 21), pml_thickness=3,
            grid_spacing_m=.00625, pitch_cells=2, samples_per_shot=96,
        )
        self.eps = np.ones(self.cfg.grid_shape, dtype=np.float64)
        self.sig = np.zeros_like(self.eps)
        self.eps[12:16, 5:18, 5:17] = 3.2
        self.sig[12:16, 5:18, 5:17] = .041
        # Include interior, interface, and near-PML voxels.
        self.xyz = np.array([
            [13, 9, 11],
            [14, 14, 10],
            [12, 8, 6],
            [16, 4, 4],
            [11, 18, 17],
        ])
        rng = np.random.default_rng(123)
        self.target = rng.normal(size=(16, self.cfg.samples_per_shot))

    def _assert_cpu_cuda_match(self, cfg, eps, sig, xyz, target, *, angle=(0., 0.),
                               dtype="float64", tol=1e-12):
        v_cpu, ge_cpu, gs_cpu = voltage_loss_gradient(
            cfg, eps, sig, xyz, target, angle=angle, dtype=dtype, device="cpu"
        )
        v_gpu, ge_gpu, gs_gpu = voltage_loss_gradient(
            cfg, eps, sig, xyz, target, angle=angle, dtype=dtype, device="cuda"
        )
        for name, gpu, cpu in (("voltage", v_gpu, v_cpu), ("grad_eps", ge_gpu, ge_cpu),
                               ("grad_sig", gs_gpu, gs_cpu)):
            with self.subTest(output=name, dtype=dtype, angle=angle):
                self.assertIsInstance(gpu, np.ndarray)
                self.assertEqual(gpu.shape, cpu.shape)
                self.assertEqual(gpu.dtype, cpu.dtype)
                self.assertLess(_rel_error(gpu, cpu), tol)

    def test_broadside_cpu_cuda_equivalence_float64_and_float32(self):
        self._assert_cpu_cuda_match(self.cfg, self.eps, self.sig, self.xyz, self.target,
                                    angle=(0., 0.), dtype="float64", tol=1e-12)
        self._assert_cpu_cuda_match(self.cfg, self.eps, self.sig, self.xyz, self.target,
                                    angle=(0., 0.), dtype="float32", tol=2e-5)

    def test_steered_and_rectangular_grid_cpu_cuda_equivalence(self):
        cfg = AcquisitionConfig(
            grid_shape=(17, 19, 23), pml_thickness=3, standoff_cells=2,
            elements_per_side=2, pitch_cells=3, grid_spacing_m=.00625, samples_per_shot=72,
        )
        eps = np.ones(cfg.grid_shape, dtype=np.float64)
        sig = np.zeros_like(eps)
        eps[9:13, 6:14, 7:16] = 4.7
        sig[9:13, 6:14, 7:16] = .12
        xyz = np.array([[10, 8, 12], [11, 13, 15], [13, 4, 19], [9, 15, 4]])
        target = np.random.default_rng(19).normal(size=(4, cfg.samples_per_shot))
        self._assert_cpu_cuda_match(cfg, eps, sig, xyz, target, angle=(15., -10.),
                                    dtype="float64", tol=1e-12)
        self._assert_cpu_cuda_match(cfg, eps, sig, xyz, target, angle=(15., -10.),
                                    dtype="float32", tol=2e-5)

    def test_pml_thickness_zero_one_two_cpu_cuda_equivalence(self):
        rng = np.random.default_rng(31)
        for pml in (0, 1, 2):
            cfg = AcquisitionConfig(
                grid_shape=(16, 18, 19), pml_thickness=pml, standoff_cells=2,
                elements_per_side=2, pitch_cells=2, grid_spacing_m=.00625, samples_per_shot=56,
            )
            eps = np.ones(cfg.grid_shape, dtype=np.float64)
            sig = np.zeros_like(eps)
            eps[9:13, 5:13, 6:14] = 2.8
            sig[9:13, 5:13, 6:14] = .03
            xyz = np.array([[10, 7, 9], [11, 12, 13], [max(pml, 9), pml, cfg.grid_shape[2] - pml - 1]])
            target = rng.normal(size=(4, cfg.samples_per_shot))
            with self.subTest(pml_thickness=pml):
                self._assert_cpu_cuda_match(cfg, eps, sig, xyz, target, angle=(0., 0.),
                                            dtype="float64", tol=1e-12)

    def test_cuda_broadside_matches_central_differences(self):
        angle = (0., 0.)
        pts = self.xyz[:3]
        e = np.stack([self.eps] * (1 + 4 * len(pts)))
        s = np.stack([self.sig] * (1 + 4 * len(pts)))
        for i, point in enumerate(pts):
            for j, sign in enumerate((1, -1)):
                e[(2 * i + 1 + j, *point)] += sign * 1e-4
                s[(2 * i + 1 + 2 * len(pts) + j, *point)] += sign * 1e-5
        raw = record_batch(self.cfg, e, s, device="cuda", dtype="float64", angles=(angle,))[:, :, 0]
        de = (raw[1:1 + 2 * len(pts):2] - raw[2:1 + 2 * len(pts):2]) / 2e-4
        ds = (raw[1 + 2 * len(pts)::2] - raw[2 + 2 * len(pts)::2]) / 2e-5
        target = raw[0] + np.random.default_rng(42).normal(size=raw[0].shape)
        for dtype, tol in (("float64", 1e-5), ("float32", 2e-4)):
            v, ge, gs = voltage_loss_gradient(
                self.cfg, self.eps, self.sig, pts, target, angle=angle, dtype=dtype, device="cuda"
            )
            with self.subTest(dtype=dtype):
                self.assertLess(_rel_error(v, raw[0]), tol)
                self.assertLess(_rel_error(ge, ((raw[0] - target) * de).sum((1, 2))), tol)
                self.assertLess(_rel_error(gs, ((raw[0] - target) * ds).sum((1, 2))), tol)

    def test_single_and_duplicate_points_match_cpu(self):
        for xyz in (self.xyz[:1], np.array([self.xyz[0], self.xyz[1], self.xyz[0]])):
            with self.subTest(n_points=len(xyz)):
                self._assert_cpu_cuda_match(self.cfg, self.eps, self.sig, xyz, self.target,
                                            angle=(0., 0.), dtype="float64", tol=1e-12)

    def test_cuda_rejects_invalid_inputs(self):
        bad_eps = self.eps.copy()
        bad_eps[0, 10, 10] = 2.0
        with self.assertRaisesRegex(ValueError, "PML"):
            voltage_loss_gradient(self.cfg, bad_eps, self.sig, self.xyz, self.target, device="cuda")
        with self.assertRaises(ValueError):
            voltage_loss_gradient(self.cfg, self.eps, self.sig, self.xyz, np.zeros((2, 3)), device="cuda")
        with self.assertRaises(ValueError):
            voltage_loss_gradient(self.cfg, self.eps, -self.sig - 1.0, self.xyz, self.target, device="cuda")


if __name__ == "__main__":
    unittest.main()
