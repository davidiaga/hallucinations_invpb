"""Gradient and compatibility checks for the MNIST degradation operators."""

import numpy as np
import unittest
import torch
from scipy.ndimage import gaussian_filter
from skimage.measure import block_reduce

from examples.MNIST.utils import (
    DS_for_matrix,
    DS_op_3_28_10,
    downsample_bilateral,
    downsample_gaussian_meanpool,
)


def check_gaussian_matches_original(shape, factor):
    x = torch.rand(shape, dtype=torch.float64, generator=torch.Generator().manual_seed(7))
    expected = block_reduce(
        gaussian_filter(x.numpy(), sigma=factor, mode="reflect"),
        block_size=(factor, factor), func=np.mean,
    )
    np.testing.assert_allclose(downsample_gaussian_meanpool(x, factor).numpy(), expected, atol=1e-12)
    np.testing.assert_allclose(downsample_gaussian_meanpool(x.numpy(), factor), expected, atol=1e-12)


def check_gradients_match_finite_differences(operator):
    x = torch.rand((28, 28), dtype=torch.float64, generator=torch.Generator().manual_seed(9))
    if operator is DS_op_3_28_10:
        x = x.flatten()
    x.requires_grad_()
    assert torch.autograd.gradcheck(operator, (x,), fast_mode=True, atol=1e-5, rtol=1e-3)
    operator(x).square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0


def check_bilateral_reference_and_nonlinearity():
    x = torch.rand((28, 28), dtype=torch.float64, generator=torch.Generator().manual_seed(3))
    # Independent pixel-by-pixel reference for the normalized bilateral sum.
    sigma_color = 0.1
    padded = np.pad(x.numpy(), 5, mode="reflect")
    yy, xx = np.mgrid[-5:6, -5:6]
    spatial = np.exp(-(xx**2 + yy**2) / (2 * 1.5**2))
    expected = np.empty((28, 28))
    for row in range(28):
        for col in range(28):
            patch = padded[row:row + 11, col:col + 11]
            weights = spatial * np.exp(-0.5 * ((patch - x[row, col].item()) / sigma_color)**2)
            expected[row, col] = (weights * patch).sum() / weights.sum()
    filtered = downsample_bilateral(x, output_size=(28, 28), sigma_color=sigma_color)
    np.testing.assert_allclose(filtered.numpy(), expected, atol=1e-12)
    y = downsample_bilateral(x)
    assert y.shape == (12, 12) and y.dtype == x.dtype
    assert not torch.allclose(downsample_bilateral(0.5 * x), 0.5 * y)


def check_dtype_shape_and_constant_image(operator):
    x = torch.full((28, 28), 0.5, requires_grad=True)
    y = operator(x)
    assert y.shape == (12, 12) and y.dtype == x.dtype and y.device == x.device
    torch.testing.assert_close(y, torch.full_like(y, 0.5))
    y.sum().backward()
    assert torch.isfinite(x.grad).all()
    if operator is downsample_bilateral:
        torch.testing.assert_close(operator(x.unsqueeze(0)), y.unsqueeze(0))


class TestMNISTDownsampling(unittest.TestCase):
    def test_gaussian_matches_original(self):
        for shape, factor in [((28, 28), 3), ((36, 36), 3), ((7, 9), 2)]:
            with self.subTest(shape=shape, factor=factor):
                check_gaussian_matches_original(shape, factor)

    def test_gradients(self):
        for operator in [downsample_bilateral, DS_for_matrix, DS_op_3_28_10]:
            with self.subTest(operator=operator):
                check_gradients_match_finite_differences(operator)

    def test_bilateral_reference(self):
        check_bilateral_reference_and_nonlinearity()

    def test_constant_images(self):
        for operator in [downsample_bilateral, DS_for_matrix]:
            with self.subTest(operator=operator):
                check_dtype_shape_and_constant_image(operator)
