"""Benchmark-aware scoring for one submission."""

from __future__ import annotations

import multiprocessing
from pathlib import Path

from minimal_nn_competition.benchmarks.registry import create_benchmark
from minimal_nn_competition.leaderboard import load_results, save_results
from minimal_nn_competition.model.entry import Submission, SubmissionError
from minimal_nn_competition.runner.entry import evaluate_submission


def score_submission(directory: Path, data_root: Path):
    submission = Submission.from_directory(directory)
    kwargs = {}
    if submission.config.benchmark == "mnist":
        from minimal_nn_competition.benchmarks.mnist import download_mnist

        kwargs["data_path"] = download_mnist(data_root)
    elif submission.config.benchmark == "fashion-mnist":
        from minimal_nn_competition.benchmarks.fashion_mnist import (
            download_fashion_mnist,
        )

        kwargs["data_path"] = download_fashion_mnist(data_root)
    elif submission.config.benchmark == "mnist-plus-fashion":
        from minimal_nn_competition.benchmarks.mnist_plus_fashion import (
            download_mnist_plus_fashion,
        )

        kwargs["data_path"] = download_mnist_plus_fashion(data_root)
    elif submission.config.benchmark in ("mnist-shuffled", "fashion-mnist-shuffled"):
        from minimal_nn_competition.benchmarks.shuffled_mnist import download_shuffled_dataset

        kwargs["data_path"] = download_shuffled_dataset(submission.config.benchmark, data_root)
    benchmark = create_benchmark(submission.config.benchmark, **kwargs)
    return evaluate_submission(submission, benchmark)


def result_key(result) -> tuple[str, str]:
    """Return the stable identity of a leaderboard row."""
    return result.benchmark, result.submission


def upsert_result(path: Path, result) -> None:
    """Replace only the matching benchmark/submission pair, preserving other rows."""
    results = load_results(path) if path.exists() else []
    key = result_key(result)
    results = [item for item in results if result_key(item) != key]
    results.append(result)
    save_results(path, results)


def _score_worker(connection, directory, data_root):
    try:
        result = score_submission(Path(directory), Path(data_root))
        connection.send(("ok", result))
    except BaseException as exc:  # Report any child failure to the parent process.
        connection.send(("error", repr(exc)))
    finally:
        connection.close()


def score_submission_process(
    directory,
    data_root,
    *,
    timeout=600,
):
    """Evaluate a submission in a disposable, timeout-bounded child process."""
    ctx = multiprocessing.get_context("spawn")
    receiver, sender = ctx.Pipe(duplex=False)
    process = ctx.Process(
        target=_score_worker,
        args=(sender, str(directory), str(data_root)),
        daemon=True,
    )
    process.start()
    sender.close()
    try:
        # Drain the result before joining: trajectory hashes can exceed the pipe buffer.
        if not receiver.poll(timeout):
            raise SubmissionError(f"Scoring timed out after {timeout} seconds")
        try:
            status, payload = receiver.recv()
        except EOFError as exc:
            raise SubmissionError("Scoring process exited without a result") from exc
    finally:
        receiver.close()
        process.join(1)
        if process.is_alive():
            process.terminate()
            process.join(5)
            if process.is_alive():
                process.kill()
                process.join(5)
    if status == "error":
        raise SubmissionError(f"Scoring failed in isolated process: {payload}")
    return payload
