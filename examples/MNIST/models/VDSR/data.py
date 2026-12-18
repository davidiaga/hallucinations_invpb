from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision import datasets

from examples.MNIST.utils import gaussian_noise, poisson_noise, transform, transform_DS, transform_DS_nonlinear


def process_MNIST_VDSR_batch(batch):
    """Upsample a batch of LR images to the single-channel VDSR input."""
    return F.interpolate(batch.unsqueeze(1), size=(28, 28), mode="bilinear",
                         align_corners=False).float()


def prepare_training_image(img, noise_type, noise_level):
    lr = torch.as_tensor(transform_DS(img))
    if noise_level and noise_type == "gauss":
        lr = gaussian_noise(lr, noise_level)
    elif noise_level and noise_type == "poisson":
        lr = poisson_noise(lr, noise_level)
    return process_MNIST_VDSR_batch(lr.unsqueeze(0))[0]

def prepare_training_image_nonlinear(img, noise_type, noise_level):
    lr = torch.as_tensor(transform_DS_nonlinear(img))
    if noise_level and noise_type == "gauss":
        lr = gaussian_noise(lr, noise_level)
    elif noise_level and noise_type == "poisson":
        lr = poisson_noise(lr, noise_level)
    return process_MNIST_VDSR_batch(lr.unsqueeze(0))[0]


def transform_HRDS(noise_type=None, noise_level=0.3):
    return partial(prepare_training_image, noise_type=noise_type, noise_level=noise_level)

def transform_HRDS_nonlinear(noise_type=None, noise_level=0.3):
    return partial(prepare_training_image_nonlinear, noise_type=noise_type, noise_level=noise_level)



class PairedMNIST(datasets.MNIST):
    @property
    def raw_folder(self):
        # Share the playground's download and also accept the older PairedMNIST cache.
        standard = Path(self.root) / "MNIST" / "raw"
        legacy = Path(super().raw_folder)
        return str(legacy if legacy.is_dir() and not standard.is_dir() else standard)

    def __init__(self, root, transform_Y=transform_HRDS(), download=True):
        super().__init__(root=root, train=True, download=download)
        self.transform_Y = transform_Y

    def __getitem__(self, index):
        img = self.data[index].numpy()
        return self.transform_Y(img), transform(img)
