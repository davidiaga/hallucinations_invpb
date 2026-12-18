# On Hallucinations in Inverse Problems: Fundamental Limits and Computable Bounds

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)

This repository contains the experiments for [the paper](https://arxiv.org/abs/2605.13146) on
[MNIST super-resolution](#mnist-super-resolution), [MRI acceleration](#mri-acceleration) and
[Sentinel-2 super-resolution](#sentinel-2-super-resolution). The distance and kernel size routines in
[`src/accuracy_bounds`](src/accuracy_bounds) build on [AccuracyBounds](https://github.com/nm19000/AccuracyBounds).

## Get the code

```bash
git clone https://github.com/davidiaga/hallucinations_invpb.git
cd hallucinations_invpb
git rev-parse HEAD
```

Run the shell commands below from this directory. The original experiments used Python 3.10.12.
The commands use Bash or Zsh and a separate virtual environment per application. Run `deactivate`
before switching environments. Sentinel-2 uses different PyTorch and NumPy versions.

## MNIST super-resolution

### Run the pretrained example

```bash
python3.10 -m venv .venv/mnist
source .venv/mnist/bin/activate
python -m pip install --upgrade pip
python -m pip install -r examples/MNIST/requirements.txt jupyterlab
python -m jupyter lab examples/MNIST/playground.ipynb
```

Open [the notebook](examples/MNIST/playground.ipynb), select the environment's Python kernel and
choose **Restart Kernel and Run All Cells**. The first run downloads MNIST through torchvision.
To reuse a download, set `data_dir` in the setup cell to the directory containing `MNIST/raw/`.
The default is `examples/MNIST/MNIST_data/`. Both CPU and CUDA are supported.
The notebook and trainer work without the local files `playground.py` and `config_MNIST.py`.

**Check the first result.** Only experiment 4 runs by default. It uses test image 0, the
`nonlinear_eps06` checkpoint and 50 seeded perturbations. Look for
`MNIST_data/results/Hall_def/MNIST_nonlinear/metrics.csv` under `examples/MNIST/`.
In a CPU check with seed 0 (Python 3.15.2, PyTorch 2.15.0, torchvision 0.29.2, NumPy 2.5.4),
all 50 predictions were retained and the HR–SR distance was about 0.208.
The notebook also saves five PNGs when at least one prediction qualifies.
Each rerun appends rows to the CSV and replaces PNGs with the same names. Set a fresh
`results_dir` before comparing runs.

The [MNIST requirements](examples/MNIST/requirements.txt) install the local package with `-e .`
and pin the scientific stack for Python 3.10. For a newer Python without wheels for those pins,
use a fresh environment and install `python -m pip install -e . torchvision matplotlib scikit-image jupyterlab`.
Record the resolved versions when reporting results.

### Forward operators and decoders

Every sample starts with a 28 × 28 high-resolution (HR) digit. Both operators produce a 12 × 12
low-resolution (LR) observation. The decoders return a 28 × 28 super-resolved (SR) estimate.
[The transforms](examples/MNIST/utils.py) use MNIST normalization `(x - 0.1307) / 0.3081`.

| Operator | Dataset transform | Operations in order |
| --- | --- | --- |
| Linear | `transform_DS` | Normalize, reflect-pad by 4 pixels per side, Gaussian blur with σ = 3, then 3 × 3 mean pooling with stride 3. |
| Nonlinear | `transform_DS_nonlinear` | Bilateral filtering on [0, 1] intensities with `sigma_color=1.5` and `sigma_spatial=4`, antialiased bilinear resizing, then normalization. |

- **VDSR** takes normalized LR observations, upsamples them by bilinear interpolation and applies
  the [network](examples/MNIST/models/VDSR/model.py). Poisson noise is added after normalization and
  before upsampling. Its level sets the root mean square of the L2 noise norm across draws.
- **Total variation (TV)** reconstructs each image independently without training. Convert the
  same LR draw back to intensity units with `lr * 0.3081 + 0.1307`. The [TV decoder](examples/MNIST/models/TV/README.md)
  minimizes half the mean squared observation error plus `1e-4` times the mean smoothed isotropic TV.
  Experiments 2 and 3 use `TVReconstructor(DS_nonlinear, lambda_tv=1e-4)`, bilinear initialization,
  800 projected Adam steps and an initial learning rate of 0.03. The nonlinear objective can have local minima.

### Choose a checkpoint

The notebook's `VDSR_RUNS` maps each key to a folder under
[`examples/MNIST/models/checkpoints/VDSR/`](examples/MNIST/models/checkpoints/VDSR).
It loads `<folder>/models/model_best.pth`. Each row identifies the operator and noise used for training.

| Forward operator | Training noise | Notebook key | Folder |
| --- | --- | --- | --- |
| Nonlinear | None | `nonlinear_noiseless` | `nonlinear_134_noiseless` |
| Nonlinear | Poisson 0.3 | `nonlinear_eps03` | `nonlinear_134_noisedot3` |
| Nonlinear | Poisson 0.6 | `nonlinear_eps06` | `nonlinear_134_noisedot6` |
| Linear | None | `noiseless` | `ckp` |
| Linear | Poisson 0.3 | `eps03` | `ckp_poisson_digi143` |
| Linear | Poisson 0.6 | `eps06` | `ckp_bigpoisson_digi143` |
| Linear | Poisson 0.6, all digits | `all_digits_eps06` | `ckp_bigpoisson` |

For experiments 4–7, set `lr_transform = transform_DS` to select the linear operator, the linear
`eps06` run and a separate `results/linear/` directory. To change only the predictor in 4 and 6,
set `run_name` to the desired folder or use a key such as `VDSR_RUNS["nonlinear_eps03"]`.
Rerun the setup cells after changing settings or replacing weights. Experiments 1–3 always use nonlinear LR images.

### Reproduce the notebook experiments

Change the desired experiment's `if False:` to `if True:`. Disable experiment 4
if you only want another section. Run the notebook from the top. Test indices are zero-based.
The two comparisons use indices 18, 27, 87, 76 and 90. Set `save_fig = False` in either comparison
to show its panels inline instead of saving individual PNGs.

| Section | Inputs and settings | Output under `data_dir/results/` or in the notebook |
| --- | --- | --- |
| 1. Estimate noise radii | 1,000 Poisson draws per training image at level 0.6. Change `noise_level` to repeat at 0.3. | Histograms and quantiles of L2 noise norms. This leaves the configured radii unchanged. |
| 2. Compare noiseless inputs | Same noiseless LR input for TV and all three nonlinear VDSR runs. | `Hall_Examples/MNIST_nonlinear/` |
| 3. Compare noisy inputs | TV and the matching VDSR run share each input at levels 0, 0.3 and 0.6. | The same directory, with input noise in the filenames. |
| 4. Verify the hallucination definition | Set `verification_indices = example_indices` to extend the default check. | `Hall_def/MNIST_nonlinear/` with metrics and reference, reconstruction, mean, variability and region-of-interest images. |
| 5. Compute LR distances | All 60,000 training images in dataset order, L2 distance below `epsilon_max = 0.75`. | `distsYY_MNIST_all_eps075.npz` |
| 6. Explore closest pairs | Read section 5's sparse matrix and select distinct pairs with different labels. | Up to 26 LR, HR and SR comparisons in increasing LR distance. |
| 7. Compute kernel size | Read section 5's matrix, threshold at the chosen radius and compute HR L1 distances for pairs sharing a feasible observation. | `distsXX_MNISTalls_eps0715.pt` at level 0.6, or `distsXX_MNISTalls_eps0358.pt` at 0.3. The displayed maximum is divided by 28². |

**Noise settings differ by experiment.** Section 4 perturbs the original LR image at
`0.25 × noise_level` (0.15 by default). It measures mean absolute errors in a region defined from HR.
It retains a prediction if it is closer to the original SR than to HR. The CSV records the largest
retained distance to SR (`eta_min`), the smallest distance to HR including the original SR (`eta_max`),
the retained count and the original HR–SR distance. Both bounds are blank if no prediction qualifies.

Section 7 uses the fixed radius 0.358 for level 0.3 or 0.715 for level 0.6.
Run **5 before 6 or 7**. The two analyses are independent. Repeat 5 if you change the data order,
forward operator or `epsilon_max`. Keep `epsilon_max` above the required radius.
The full noise study uses 60 million draws and the full LR matrix involves 3.6 billion comparisons.
Run these sections separately if memory is limited.

### Train VDSR from scratch

Training is optional. This example excludes digits 1, 3 and 4 and adds Poisson noise at level 0.6.
Use a new `--ckp_name` for every run. The default name `ckp` is also a bundled checkpoint.

```bash
python examples/MNIST/models/VDSR/trainer.py \
  --data_dir examples/MNIST/MNIST_data --ckp_name my_nonlinear_06 \
  --non_linear --remove_digits '[1, 3, 4]' --noise_type poisson --noise_level 0.6 \
  --seed 0 --num_workers 0
```

- For level 0.3, change `--noise_level` and the run name. For noiseless training, omit both noise flags.
  Omit `--non_linear` for the linear operator and `--remove_digits` to keep all digits.
- The [trainer](examples/MNIST/models/VDSR/trainer.py) splits the 60,000 training indices at 70%
  before removing digits from both partitions. The first 42,000 indices supply training examples
  and the last 18,000 supply validation examples. The 10,000 test images remain separate.
- Defaults are 300 epochs, batch size 16, Adam with learning rate `2e-4`, L1 loss, 64 filters,
  20 residual blocks and four data workers. Run `python examples/MNIST/models/VDSR/trainer.py --help`
  for other options. The example fixes the seed and uses a single loading process.
- The trainer writes `models/model_best.pth` (highest validation PSNR), `models/model_latest.pth`
  and `plots/` inside the run folder. A local `config_MNIST.py` can override the trainer's default
  data and code directories. Set `run_name = "my_nonlinear_06"` in the notebook to evaluate this run.
  If you change `--n_filters` or `--n_resblocks`, set the matching `num_filters` or `num_resblocks`
  in `model_options`.

For comparisons with the supplied models, use the bundled weights. A new training run can differ
with the seed, worker count, hardware and library versions. Record the Git revision, Python version,
`python -m pip freeze`, device, checkpoint, seed and notebook settings alongside each result.
The following command checks the operators and TV solver without downloading data.

```bash
python -m unittest discover -s test -p 'test_mnist*.py' -v
```

## MRI acceleration

```bash
python3.10 -m venv .venv/mri
source .venv/mri/bin/activate
python -m pip install --upgrade pip
python -m pip install -r examples/MRI_code/requirements.txt jupyterlab
python -m jupyter lab examples/MRI_code/playground.ipynb
```

1. Download the [fastMRI](https://fastmri.med.nyu.edu/) multicoil brain validation data into
   `<data_folder>/brain/multicoil_val/`. Create `brain/SC_processed_test/` and
   `brain/SC_processed_subds_test/` under the same data root.
2. In [the MRI notebook](examples/MRI_code/playground.ipynb), replace the local paths, including
   `data_folder`, `subds_folder` and the JSON output paths. Run **Get dataset information and save
   Single Coil Brain MRI data** to produce 320 × 320 single-coil HDF5 files.
   Use an empty output directory on the first run. The preprocessing cell creates datasets named
   `x` and `k_mes` in each file.
3. Download the [fastMRI brain U-Net weights](https://github.com/facebookresearch/fastMRI/tree/main/fastmri_examples/unet)
   and set `model_folder` in [`load_model`](examples/MRI_code/utils.py) to the directory containing
   `brain_leaderboard_state_dict.pt`.
4. Run **Bounds sharpness assessment**. Its first cell saves slices 0 and 1 of each scan as
   `scan<N>_sl0.npy` and `scan<N>_sl1.npy`. Keep the same scan order when comparing results.
   The defaults are SNR 50, acceleration factor 8 and 22 central bands.

For interactive detail pasting, set the data, slice and polygon paths in
[`det_pasting.py`](examples/MRI_code/det_pasting.py). For anomaly pasting, set the paths in
[`anomaly_pasting.py`](examples/MRI_code/anomaly_pasting.py) to the processed scans,
[`annotation_info_v0.json`](examples/MRI_code/info_files/annotation_info_v0.json) and
[`ROI_annotations/`](examples/MRI_code/info_files/ROI_annotations). Save each corresponding
anomalous slice as `idx_<index>.npy` in `anomalous_folder`, using its zero-based position in
`slicelist` to match the ROI file. Run the desired script in a graphical session.

```bash
python examples/MRI_code/det_pasting.py
python examples/MRI_code/anomaly_pasting.py
```

## Sentinel-2 super-resolution

```bash
python3.10 -m venv .venv/s2
source .venv/s2/bin/activate
python -m pip install --upgrade pip
python -m pip install -r examples/S2_SR/requirements.txt jupyterlab
python -m jupyter lab examples/S2_SR/playground.ipynb
```

1. Download [OpenSR-test](https://huggingface.co/datasets/isp-uv-es/opensr-test). Use the layout
   `cross_processed/<subset>/<image_id>/{hr_res,lr_res,sr_res}.tif`, with subsets `naip`,
   `spain_crops`, `spain_urban` and `spot`. The patch analysis also expects `DSHR_res.tif` in
   each image directory. Generate it from `hr_res.tif` with `apply_upsampling(hr, scale=4)` and
   `save_into_tiff` from [`utils.py`](examples/S2_SR/utils.py).
2. In [the Sentinel-2 notebook](examples/S2_SR/playground.ipynb), set `dataset_folder`,
   `folder_drawing_pairs`, `data_patch_path`, `weights_folder_path` and the result paths.
   The supplied [example pairs](examples/S2_SR/data) include reconstructions. To repeat inference,
   point the 10 m model loader to `opensr_10m_v4_v6.ckpt`. The notebook uses 10 predictions.
3. For new detail pairs, set `dset_folder` in [`op_testing.py`](examples/S2_SR/op_testing.py).
   Enable `computeDS` and `compute_P_null` on the first run. The script writes `DS_op_32.npz` and
   `P_null_32.npy` in the working directory. Point subsequent loads in both scripts at those files.
   Set `dataset_folder` and create `folder_drawing_pairs` for [`det_pasting.py`](examples/S2_SR/det_pasting.py).

```bash
python examples/S2_SR/op_testing.py
python examples/S2_SR/det_pasting.py
```

For the optional kernel size calculation, use the same dataset root and an existing output
directory. The example uses 16 × 16 HR patches, 4 × 4 LR patches, L1 in HR space, L2 in LR
space and a noise level of 4000. Set the notebook's matrix paths to the resulting
`feas_app_LL_PS16_NL4000.npz` and `distsXX_LL_PS16_NL4000.npz`.

```bash
mkdir -p results/s2
python examples/S2_SR/Kernelsize_computations.py \
  --data_path /path/to/cross_processed --save_folder results/s2 \
  --patch_size 16 --noise_level 4000 --batch_size 1000
```

## Citing Our Work

If you use this repository in your research, please cite the paper.

```bibtex
@misc{iagaru2026hallucinationsinverseproblemsfundamental,
      title={On Hallucinations in Inverse Problems: Fundamental Limits and Provable Assessment Methods},
      author={David Iagaru and Nina M. Gottschling and Anders C. Hansen and Josselin Garnier},
      year={2026},
      eprint={2605.13146},
      archivePrefix={arXiv},
      primaryClass={stat.ML},
      url={https://arxiv.org/abs/2605.13146},
}
```

---

## License

This project is licensed under the **MIT License** – see [LICENSE](LICENSE) for details.

---

## Contact

For questions or feedback, please open an issue or contact <david.iagaru@polytechnique.edu>.
