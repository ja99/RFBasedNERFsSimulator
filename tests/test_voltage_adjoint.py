"""Adjoint consistency checks with distinct materials, steering and lossy boundaries."""
import unittest

import numpy as np

from Acquisition import AcquisitionConfig
from BatchFDTD import record_batch, voltage_jacobian, voltage_loss_gradient


class AdjointTests(unittest.TestCase):
    def setUp(self):
        self.cfg = AcquisitionConfig(grid_shape=(20, 22, 21), pml_thickness=3,
                                     grid_spacing_m=.00625, pitch_cells=2, samples_per_shot=96)
        self.eps = np.ones(self.cfg.grid_shape)
        self.sig = self.eps*0
        self.eps[12:16, 5:18, 5:17] = 3.2
        self.sig[12:16, 5:18, 5:17] = .041
        self.xyz = np.array([[13, 9, 11], [14, 14, 10], [12, 8, 6]])

    def test_jacobian_and_loss_agree_with_forward_differences(self):
        angle = (15., 0.)
        e = np.stack([self.eps]*13)
        s = np.stack([self.sig]*13)
        for i, point in enumerate(self.xyz):
            for j, sign in enumerate((1, -1)):
                e[(2*i+1+j, *point)] += sign*1.e-4
                s[(2*i+7+j, *point)] += sign*1.e-5
        raw = record_batch(self.cfg, e, s, device='cpu', dtype='float64', angles=(angle,))[:, :, 0]
        de = (raw[1:7:2]-raw[2:7:2])/2.e-4
        ds = (raw[7::2]-raw[8::2])/2.e-5
        target = raw[0] + np.random.default_rng(42).normal(size=raw[0].shape)
        for precision, tol in [('float64', 1.e-5), ('float32', 2.e-4)]:
            v, jac = voltage_jacobian(self.cfg, self.eps, self.sig, self.xyz, angle=angle, dtype=precision,
                                      receiver_batch=6, sigma_per_epsilon=.021)
            u, ge, gs = voltage_loss_gradient(self.cfg, self.eps, self.sig, self.xyz, target,
                                              angle=angle, dtype=precision)
            np.testing.assert_array_equal(u, v)
            for x, y in [(v, raw[0]), (jac.transpose(2, 0, 1), de+.021*ds),
                         (ge, ((raw[0]-target)*de).sum((1, 2))), (gs, ((raw[0]-target)*ds).sum((1, 2)))]:
                self.assertLess(np.linalg.norm(x-y)/np.linalg.norm(y), tol)

    def test_reject_invalid_cell_and_bad_target(self):
        for xyz in ([[2, 4, 4]], [[20, 3, 5]], [], [[3.5, 6, 9]]):
            with self.assertRaises(ValueError):
                voltage_jacobian(self.cfg, self.eps, self.sig, xyz)
        with self.assertRaises(ValueError):
            voltage_loss_gradient(self.cfg, self.eps, self.sig, self.xyz, np.zeros((2, 3)))
