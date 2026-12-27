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
    output_size = 20


def download_mnist_plus_fashion(destination, force=False):
    """Join both caches: MNIST keeps labels 0-9, Fashion-MNIST labels become 10-19."""
    import torch

    cache_path = destination / "mnist-plus-fashion.pt"
    if cache_path.is_file() and not force:
        return cache_path
    (digits, digit_labels), (clothes, clothes_labels) = (
        torch.load(download(destination, force=force), map_location="cpu", weights_only=True)
        for download in (download_mnist, download_fashion_mnist)
    )
    labels = torch.cat((digit_labels, clothes_labels + 10))
    torch.save((torch.cat((digits, clothes)), labels), cache_path)
    return cache_path
