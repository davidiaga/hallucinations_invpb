# Total variation super-resolution

`TVReconstructor(forward_operator, ...)` reconstructs one 28×28 image from a
12×12 observation, without training or checkpoints. The required operator maps
a floating-point HR tensor to an LR tensor and must preserve autograd. Use
`DS_for_matrix` or `DS_nonlinear` from MNIST utils; do not pass a PIL dataset
transform containing `ToTensor`. The latter operator is also shared by the
nonlinear dataset transform, keeping its bilateral parameters consistent.

```python
from examples.MNIST.models.TV import TVReconstructor
from examples.MNIST.utils import DS_nonlinear

# lr is a 2D tensor in unnormalized [0,1] intensity units.
reconstruct = TVReconstructor(DS_nonlinear, lambda_tv=1e-4)
sr = reconstruct(lr)
```

## Objective and optimization

The objective is `0.5 * mean((A(x) - y)**2) + lambda_tv * TV_epsilon(x)`,
subject to `0 <= x <= 1`. TV is the mean over HR pixels of
`sqrt(dx**2 + dy**2 + epsilon**2) - epsilon`, with forward differences and
zero outward differences on the last row/column. The default epsilon is 0.001.
This is smoothed **isotropic** TV, not squared-gradient regularization.

Torch Adam optimizes the HR pixels through the supplied forward operator,
with projection to [0,1] after each step and cosine learning-rate decay.
Initialization is bilinear interpolation of the LR image. The lowest-objective
iterate is returned, and `history` records loss, fidelity and TV for every
iterate. Defaults are 800 iterations and learning rate 0.03. Increase iterations
and compare final objectives when assessing convergence. The result is detached;
this solver does not differentiate through the optimization trajectory.

The linear case has a convex objective. The bilateral case is generally
nonconvex, so initialization matters and global optimality is not guaranteed.
For noisy data, squared error represents a Gaussian-noise likelihood; Poisson
observations may require a different fidelity term.

## Lambda and references

The formulation follows ROF-style TV restoration, as described in
[Getreuer, TV Deconvolution using Split Bregman (2012)](https://doi.org/10.5201/ipol.2012.g-tvdc).
That article provides an established implementation for linear convolution.
Here the objective is implemented directly in Torch and optimized with Adam
to support the supplied nonlinear degradation; this is not a port of its
split-Bregman solver. [Kornia's TV example](https://kornia.readthedocs.io/en/latest/get-started/differentiability.html)
also demonstrates optimizing image pixels with autograd and Adam, but uses
anisotropic TV with a different reduction convention.

Neither reference establishes an optimal lambda for this MNIST 28→12 setup.
Start with **0.0001** and sweep **0.00001, 0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01** on held-out
training/validation digits, separately for each operator and noise level.
These are proposed experimental values, not paper-reported MNIST optima.
Larger lambda favors flatter images and may erase thin strokes.

These values assume [0,1] images and the exact mean-based objective above.
For `0.5 * sum(error**2) + lambda_sum * sum(TV)`, the equivalent coefficient is
`lambda_sum = lambda_tv * 144 / 784`. Getreuer instead places lambda on the
fidelity term, so its direction and numerical scale differ. Dataset-normalized
images must be converted back with `image * 0.3081 + 0.1307` before using this
example. Do not copy lambda values from unrelated loss conventions directly.

Experiments 2 and 3 in the [MNIST notebook](../../playground.ipynb) compare TV
with the nonlinear VDSR checkpoints. Both decoders use the same LR observation.
VDSR receives normalized data and TV receives the corresponding intensities.
The HR reference is used to generate observations and assess reconstructions.

## The two requested baseline papers

- [Jagatap and Hegde (NeurIPS 2019), Algorithmic Guarantees for Inverse Imaging with Untrained Network Priors](https://papers.nips.cc/paper/2019/file/831b342d8a83408e5960e9b0c5f31f0c-Paper.pdf),
  section 6.1, uses TVAL3 on MNIST with Gaussian compressed-sensing matrices.
  This is not a spatial super-resolution experiment; the main paper refers
  implementation details to its appendix. We do not infer a transferable TV
  coefficient from that comparison.
- [Duff, Campbell and Ehrhardt, Regularising Inverse Problems with Generative Machine Learning Models](https://link.springer.com/article/10.1007/s10851-023-01162-x),
  sections 5.1–5.2, uses primal–dual hybrid gradient for TV. Its MNIST compressed
  sensing experiment uses 150 measurements and Gaussian noise sigma=0.05;
  regularization parameters are selected by PSNR on 20 images, with evaluation
  on another 100. This supports tuning per problem, not a universal lambda.

Our solver uses a smoothed TV objective and projected Adam to accommodate both
forward operators. It does not reproduce TVAL3 or the paper's PDHG algorithm.

A small local sanity sweep used MNIST training indices 0–4, noiseless observations
and 500 Adam iterations. It used earlier bilateral parameters
(`sigma_color=1.3`, `sigma_spatial=3.0`). The notebook now uses 1.5 and 4,
respectively. The table gives mean HR MSE for the earlier sweep.

| lambda_tv | Linear | Nonlinear |
| --- | --- | --- |
| 0.0001 | 0.01656 | 0.00419 |
| 0.0003 | 0.02006 | 0.00530 |
| 0.001 | 0.02685 | 0.00953 |
| 0.003 | 0.03413 | 0.01966 |

This motivates the default 0.0001, but five digits and a finite iteration budget
are insufficient to establish an optimum. In particular, smaller coefficients
were not included in this initial sweep; expand the grid and validation set.
