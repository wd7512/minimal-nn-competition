"""Train a small MNIST + Fashion-MNIST classifier and write a submission."""

from functools import partial

from minimal_nn_competition.examples.classifier_submission import train_classifier

train = partial(train_classifier, benchmark="mnist-plus-fashion", output_size=20)
