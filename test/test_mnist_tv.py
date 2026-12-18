import unittest

import torch
import torch.nn.functional as F

from examples.MNIST.models.TV import TVReconstructor, total_variation
from examples.MNIST.utils import DS_for_matrix, DS_nonlinear


class TestTV(unittest.TestCase):
    def test_tv_values_and_gradients(self):
        x = torch.ones(5, 5, dtype=torch.float64, requires_grad=True)
        self.assertAlmostEqual(total_variation(x).item(), 0)
        self.assertTrue(torch.isfinite(torch.autograd.grad(total_variation(x), x)[0]).all())
        x = torch.rand(5, 5, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(total_variation, (x,)))
        torch.testing.assert_close(total_variation(x), total_variation(x.T))

    def test_reconstruct_both_operators(self):
        hr = torch.zeros(28, 28)
        hr[6:22, 10:17] = 0.9
        for op in [DS_for_matrix, DS_nonlinear]:
            with self.subTest(operator=op):
                y = op(hr)
                y_before = y.clone()
                initial = F.interpolate(y[None, None], (28, 28), mode='bilinear',
                                        align_corners=False)[0, 0]
                solver = TVReconstructor(op, iterations=150)
                result = solver(y)
                self.assertEqual(result.shape, hr.shape)
                self.assertFalse(result.requires_grad)
                self.assertTrue(torch.isfinite(result).all())
                self.assertTrue((result >= 0).all() and (result <= 1).all())
                self.assertLess(solver.objective(result, y)[0], solver.objective(initial, y)[0])
                self.assertLess((result-hr).square().mean(), (initial-hr).square().mean())
                torch.testing.assert_close(y, y_before)

    def test_identity_and_invalid_operator(self):
        y = torch.full((28, 28), 0.4, dtype=torch.float64)
        solver = TVReconstructor(lambda x: x, iterations=5)
        torch.testing.assert_close(solver(y), y)
        with self.assertRaisesRegex(ValueError, 'autograd'):
            TVReconstructor(lambda x: x.detach(), iterations=1)(y)
        with self.assertRaisesRegex(ValueError, 'LR shape'):
            TVReconstructor(lambda x: x[:2], iterations=1)(y)
