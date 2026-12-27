from pathlib import Path

import pytest
import torch

from minimal_nn_competition.__main__ import main
from minimal_nn_competition.benchmarks import mnist_plus_fashion
from minimal_nn_competition.benchmarks.registry import create_benchmark
from minimal_nn_competition.model.entry import Submission


@pytest.fixture
def sources(tmp_path: Path, monkeypatch) -> Path:
    """Write one-image MNIST and Fashion-MNIST caches and stub their downloads."""
    for name, value in (("mnist", 3), ("fashion_mnist", 7)):
        path = tmp_path / f"{name}.pt"
        torch.save((torch.full((1, 784), value, dtype=torch.uint8), torch.tensor([value])), path)
        monkeypatch.setattr(
            mnist_plus_fashion, f"download_{name}", lambda destination, force=False, path=path: path
        )
    return tmp_path


def test_download_joins_both_datasets_with_distinct_labels(sources: Path, capsys) -> None:
    assert main(["download-mnist-plus-fashion", "--output", str(sources)]) == 0
    cache = sources / "mnist-plus-fashion.pt"
    assert capsys.readouterr().out.strip() == str(cache)
    inputs, labels = torch.load(cache, weights_only=True)
    assert inputs.dtype == torch.uint8
    assert inputs[:, 0].tolist() == [3, 7]
    assert labels.tolist() == [3, 17]


def test_download_reuses_cache_unless_forced(sources: Path) -> None:
    cache = sources / "mnist-plus-fashion.pt"
    cache.write_bytes(b"cached")
    assert mnist_plus_fashion.download_mnist_plus_fashion(sources) == cache
    assert cache.read_bytes() == b"cached"
    mnist_plus_fashion.download_mnist_plus_fashion(sources, force=True)
    assert len(torch.load(cache, weights_only=True)[1]) == 2


def test_example_trains_loads_and_requires_the_full_dataset(sources: Path) -> None:
    cache = mnist_plus_fashion.download_mnist_plus_fashion(sources)
    output = sources / "example"
    command = ["train-mnist-plus-fashion", "--data-path", str(cache), "--output", str(output)]
    assert main([*command, "--epochs", "1", "--device", "cpu"]) == 0
    submission = Submission.from_directory(output)
    assert submission.config.output_size == 20
    benchmark = create_benchmark("mnist-plus-fashion", data_path=cache, expected_samples=2)
    _, _, details = benchmark.evaluate(benchmark.load_submission(submission))
    assert details["samples"] == 2
    benchmark = create_benchmark("mnist-plus-fashion", data_path=cache)
    assert benchmark.expected_samples == 140_000
    with pytest.raises(ValueError, match="140000"):
        benchmark.evaluate(benchmark.load_submission(submission))
