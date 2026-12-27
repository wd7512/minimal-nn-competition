"""MNIST + Fashion-MNIST benchmark: one model classifies both full datasets."""

from minimal_nn_competition.benchmarks.common.image_classification import (
    ImageClassificationBenchmark,
)
from minimal_nn_competition.benchmarks.fashion_mnist import download_fashion_mnist
from minimal_nn_competition.benchmarks.mnist import download_mnist


class MnistPlusFashionBenchmark(ImageClassificationBenchmark):
    name = "mnist-plus-fashion"
    display_name = "MNIST + Fashion-MNIST"
    expected_samples = 140_000


def download_mnist_plus_fashion(destination, force=False):
    """Concatenate the MNIST and Fashion-MNIST caches, keeping both sets of 0-9 labels."""
    import torch

    cache_path = destination / "mnist-plus-fashion.pt"
    if cache_path.is_file() and not force:
        return cache_path
    sources = [
        torch.load(download(destination, force=force), map_location="cpu", weights_only=True)
        for download in (download_mnist, download_fashion_mnist)
    ]
    inputs, labels = (torch.cat(parts) for parts in zip(*sources, strict=True))
    torch.save((inputs, labels), cache_path)
    return cache_path
