"""Autograd TV reconstruction with an arbitrary differentiable forward operator.

ROF-style isotropic TV; see https://doi.org/10.5201/ipol.2012.g-tvdc.
This is a Torch implementation of the objective, not the paper's split-Bregman
solver. Projected Adam also supports nonlinear forward operators.
"""

import math
import torch
import torch.nn.functional as F


def total_variation(x, epsilon=1e-3):
    """Mean smoothed isotropic TV, with zero outward differences at boundaries.

    sqrt(dx**2 + dy**2 + epsilon**2) - epsilon smooths the norm at zero.
    Unlike squared-gradient regularization, this approximates the TV L1 norm.
    """
    if x.ndim != 2 or epsilon <= 0:
        raise ValueError("TV expects a 2D image and positive epsilon")
    dx = F.pad(x[:, 1:] - x[:, :-1], (0, 1))
    dy = F.pad(x[1:, :] - x[:-1, :], (0, 0, 0, 1))
    return (torch.sqrt(dx.square() + dy.square() + epsilon**2) - epsilon).mean()


class TVReconstructor:
    """Solve min_{0 <= x <= 1} 0.5*mean((A(x)-y)**2) + lambda_tv*TV(x).

    forward_operator is REQUIRED: a tensor-to-tensor callable, operating on
    unnormalized intensities, mapping one (H,W) HR image to the LR image.
    PIL/ToTensor dataset transforms are not suitable here. No HR target is used.
    Both LR data and the optimization variable use [0,1] intensity units.
    The nonlinear case is nonconvex: a global optimum is not guaranteed.
    Returns the best objective iterate, detached; the optimizer is not unrolled
    for differentiation through the reconstruction itself.
    """

    def __init__(self, forward_operator, lambda_tv=1e-4, hr_size=(28, 28),
                 iterations=800, learning_rate=0.03, tv_epsilon=1e-3):
        if not callable(forward_operator):
            raise TypeError("forward_operator must be callable")
        if not math.isfinite(lambda_tv) or lambda_tv < 0:
            raise ValueError("lambda_tv must be finite and nonnegative")
        if iterations < 1 or learning_rate <= 0 or tv_epsilon <= 0:
            raise ValueError("iterations, learning_rate and tv_epsilon must be positive")
        self.forward_operator = forward_operator
        self.lambda_tv = lambda_tv
        self.hr_size = tuple(hr_size)
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.tv_epsilon = tv_epsilon
        self.history = []

    def objective(self, x, observation):
        prediction = self.forward_operator(x)
        if not isinstance(prediction, torch.Tensor) or prediction.shape != observation.shape:
            raise ValueError("forward_operator must return a tensor matching the LR shape")
        if torch.is_grad_enabled() and x.requires_grad and not prediction.requires_grad:
            raise ValueError("forward_operator detached the image from autograd")
        fidelity = 0.5 * (prediction - observation).square().mean()
        tv = total_variation(x, self.tv_epsilon)
        return fidelity + self.lambda_tv * tv, fidelity, tv

    @torch.enable_grad()
    def __call__(self, observation, initial=None):
        if observation.ndim != 2 or not observation.is_floating_point():
            raise ValueError("observation must be a floating-point 2D tensor")
        if not torch.isfinite(observation).all():
            raise ValueError("observation must be finite")
        y = observation.detach()
        if initial is None:
            initial = F.interpolate(y[None, None], size=self.hr_size,
                                    mode="bilinear", align_corners=False)[0, 0]
        if tuple(initial.shape) != self.hr_size:
            raise ValueError("initial image must match hr_size")
        x = initial.detach().to(y).clone().clamp(0, 1).requires_grad_(True)
        optimizer = torch.optim.Adam([x], lr=self.learning_rate)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.iterations, eta_min=self.learning_rate * 0.01)
        self.history = []
        best_loss = float("inf")
        best_image = x.detach().clone()
        for step in range(self.iterations + 1):
            loss, fidelity, tv = self.objective(x, y)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite reconstruction objective")
            value = loss.item()
            self.history.append({"loss": value, "fidelity": fidelity.item(), "tv": tv.item()})
            if value < best_loss:
                best_loss = value
                best_image = x.detach().clone()
            if step == self.iterations:
                break
            optimizer.zero_grad()
            # Only differentiate the image, not parameters of a supplied model.
            x.grad, = torch.autograd.grad(loss, x)
            if not torch.isfinite(x.grad).all():
                raise RuntimeError("Nonfinite reconstruction gradient")
            optimizer.step()
            with torch.no_grad():
                x.clamp_(0, 1)
            scheduler.step()
        return best_image
