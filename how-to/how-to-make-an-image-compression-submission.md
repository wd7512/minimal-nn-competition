# How to make an Image compression submission

The Image compression group contains three image-classification benchmarks: MNIST,
Fashion-MNIST, and MNIST + Fashion-MNIST (both in one model). All use 784 flattened pixel inputs; the first two
have 10 outputs and the combined one has 20. The score
is the fraction of all 70,000 examples (the official 60,000 training and 10,000
test images combined) classified correctly; a submission passes at `1.0` — every
example. There is no held-out split.

Use `models/mnist/<name>/` for MNIST, `models/fashion-mnist/<name>/` for
Fashion-MNIST, and `models/mnist-plus-fashion/<name>/` for both.

`mnist-plus-fashion` joins the two datasets: 140,000 images with 20 classes.
Outputs 0-9 are the MNIST digits and 10-19 are the Fashion-MNIST labels plus 10.
Everything else below applies as for the other two; set
`"benchmark": "mnist-plus-fashion"` and `"output_size": 20`.

## 1. Create the submission

Open a pull request against the `submission` branch with exactly two files:

```text
models/<benchmark>/<name>/config.json
models/<benchmark>/<name>/model.pt
```

The directory name is the submission slug shown on the leaderboard.

## 2. Write `config.json`

MNIST:

```json
{
  "benchmark": "mnist",
  "name": "example",
  "author": "example author",
  "architecture": "mlp",
  "input_size": 784,
  "output_size": 10,
  "hidden_sizes": [64],
  "activation": "relu",
  "normalisation": false,
  "description": "A small MNIST classifier."
}
```

Fashion-MNIST:

```json
{
  "benchmark": "fashion-mnist",
  "name": "example",
  "author": "example author",
  "architecture": "mlp",
  "input_size": 784,
  "output_size": 10,
  "hidden_sizes": [64],
  "activation": "relu",
  "normalisation": false,
  "description": "A small Fashion-MNIST classifier."
}
```

- `name` and `author` are required and shown on the leaderboard.
- `description` is optional and is not shown on the site.
- `architecture` is `mlp`.
- `input_size` must be `784` and `output_size` must be `10`
  (`20` for `mnist-plus-fashion`).
- `normalisation` is optional and defaults to `false`.

Declare `hidden_sizes` and `activation`; omit `hidden_sizes` for a single layer.

Set `"normalisation": true` to divide pixels by 255 before evaluation. The
setting must match how the model was trained. The checked-in examples use raw
`0-255` pixels.

## 3. Save `model.pt`

`model.pt` must be a PyTorch state dict. The evaluator loads it with
`weights_only=True`; it does not execute arbitrary Python submitted with the
checkpoint. All tensors in the state dict must use `float32`.

Checkpoint keys are those of `torch.nn.Sequential` (`0.weight`, `0.bias`,
`2.weight`, ...), with ReLU layers between linear layers. A single-layer model
has `hidden_sizes: []` and only `0.weight` and `0.bias`.

## 4. Evaluate locally

Download the official dataset, then evaluate the example:

```bash
uv sync --dev --locked
uv run mnnc download-mnist --output data
uv run mnnc evaluate mnist models/mnist/example
```

For Fashion-MNIST:

```bash
uv run mnnc download-fashion-mnist --output data
uv run mnnc evaluate fashion-mnist models/fashion-mnist/example
```

For MNIST + Fashion-MNIST:

```bash
uv run mnnc download-mnist-plus-fashion --output data
uv run mnnc evaluate mnist-plus-fashion models/mnist-plus-fashion/example
```

The downloads write single `data/mnist.pt` and `data/fashion-mnist.pt` caches
with all 70,000 examples. The caches store raw `(inputs, labels)` tensors, with
inputs flattened to 784 values. The evaluator rejects caches that do not contain
exactly 70,000 samples (140,000 for the combined cache).

## Scoring

Every benchmark evaluates its full dataset. Train on the same data you are
scored on and fit every example exactly. The score is the fraction classified
correctly, so a passing submission scores `1.0` (shown as `100.00%` on the
site). Results rank passing submissions before failing submissions, then by
descending score and ascending parameter count.

## Train the examples

The checked-in examples can be trained locally:

```bash
uv run mnnc download-mnist --output data
uv run mnnc train-mnist
uv run mnnc download-fashion-mnist --output data
uv run mnnc train-fashion-mnist
uv run mnnc download-mnist-plus-fashion --output data
uv run mnnc train-mnist-plus-fashion
```

Training uses Apple MPS automatically when available and takes only a few
minutes. The examples train on all 70,000 examples using raw `0-255` pixels;
pass `--normalise` to train a normalised variant instead.

## 5. Open the pull request

Fork this repository on GitHub first. Clone your fork, then add the upstream
remote once:

```bash
git remote add upstream https://github.com/wd7512/minimal-nn-competition.git
git fetch upstream
git switch -c submit/<name> upstream/submission
```

`origin` stays your fork; push the branch there:

```bash
git push -u origin submit/<name>
```

Open a pull request targeting the upstream `submission` branch. Keep
`config.json` and `model.pt` as the only changed files. See
[How to validate a submission](how-to-validate-a-submission.md) for the
review flow.

Submissions of at most 120,000 parameters to any image board (MNIST, Fashion-MNIST, MNIST + Fashion-MNIST and the shuffled variants of both) get a "Try the model" page: draw an image and the model runs in your browser, beside its first-layer weights.
