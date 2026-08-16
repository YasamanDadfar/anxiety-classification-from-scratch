import numpy as np
import pytest

from src.logistic_regression import (
    sigmoid,
    binary_cross_entropy,
    LogisticRegressionScratch,
)


def test_sigmoid_output_range():
    z = np.array([-10, 0, 10])

    output = sigmoid(z)

    assert np.all(output >= 0)
    assert np.all(output <= 1)


def test_sigmoid_at_zero():
    assert np.isclose(sigmoid(0), 0.5)


def test_binary_cross_entropy_is_non_negative():
    y_true = np.array([0, 1, 1, 0])
    y_prob = np.array([0.1, 0.9, 0.8, 0.2])

    loss = binary_cross_entropy(
        y_true,
        y_prob,
    )

    assert loss >= 0


def test_model_learns_simple_dataset():
    X = np.array([
        [0],
        [1],
        [2],
        [3],
        [4],
        [5],
    ])

    y = np.array([
        0,
        0,
        0,
        1,
        1,
        1,
    ])

    model = LogisticRegressionScratch(
        learning_rate=0.1,
        n_iterations=2000,
    )

    model.fit(X, y)

    predictions = model.predict(X)

    accuracy = np.mean(
        predictions == y
    )

    assert accuracy >= 0.8


def test_loss_decreases_during_training():
    X = np.array([
        [0],
        [1],
        [2],
        [3],
        [4],
        [5],
    ])

    y = np.array([
        0,
        0,
        0,
        1,
        1,
        1,
    ])

    model = LogisticRegressionScratch(
        learning_rate=0.1,
        n_iterations=500,
    )

    model.fit(X, y)

    assert (
        model.cost_history_[-1]
        < model.cost_history_[0]
    )


def test_predict_proba_shape():
    X = np.array([
        [0],
        [1],
        [2],
        [3],
    ])

    y = np.array([
        0,
        0,
        1,
        1,
    ])

    model = LogisticRegressionScratch(
        learning_rate=0.1,
        n_iterations=500,
    )

    model.fit(X, y)

    probabilities = model.predict_proba(X)

    assert probabilities.shape == (4, 2)


def test_predict_before_fit_raises_error():
    model = LogisticRegressionScratch()

    X = np.array([
        [1],
        [2],
    ])

    with pytest.raises(RuntimeError):
        model.predict(X)