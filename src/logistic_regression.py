import numpy as np


def sigmoid(z):
    """
    Apply the sigmoid activation function.

    Parameters
    ----------
    z : array-like
        Linear model output.

    Returns
    -------
    np.ndarray
        Values between 0 and 1.
    """
    z = np.asarray(z, dtype=float)

    # Prevent numerical overflow in exp()
    z = np.clip(z, -500, 500)

    return 1.0 / (1.0 + np.exp(-z))


def binary_cross_entropy(y_true, y_prob, eps=1e-12):
    """
    Compute binary cross-entropy loss.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)

    # Prevent log(0)
    y_prob = np.clip(y_prob, eps, 1 - eps)

    return -np.mean(
        y_true * np.log(y_prob)
        + (1 - y_true) * np.log(1 - y_prob)
    )


class LogisticRegressionScratch:
    """
    Binary Logistic Regression implemented from scratch
    using gradient descent.
    """

    def __init__(
        self,
        learning_rate=0.1,
        n_iterations=2000,
        threshold=0.5,
        verbose=False,
        print_every=100,
    ):
        if learning_rate <= 0:
            raise ValueError("learning_rate must be greater than 0.")

        if n_iterations <= 0:
            raise ValueError("n_iterations must be greater than 0.")

        if not 0 < threshold < 1:
            raise ValueError("threshold must be between 0 and 1.")

        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.threshold = threshold
        self.verbose = verbose
        self.print_every = print_every

        self.weights_ = None
        self.bias_ = None
        self.cost_history_ = []

    def fit(self, X, y):
        """
        Train the logistic regression model using gradient descent.
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        if X.ndim != 2:
            raise ValueError("X must be a 2-dimensional array.")

        if len(X) != len(y):
            raise ValueError("X and y must contain the same number of samples.")

        if not np.all(np.isin(y, [0, 1])):
            raise ValueError("y must contain only binary labels: 0 and 1.")

        n_samples, n_features = X.shape

        # Initialize parameters
        self.weights_ = np.zeros(n_features)
        self.bias_ = 0.0
        self.cost_history_ = []

        for iteration in range(self.n_iterations):

            # Linear combination
            linear_output = X @ self.weights_ + self.bias_

            # Predicted probability
            y_prob = sigmoid(linear_output)

            # Compute cost before parameter update
            cost = binary_cross_entropy(y, y_prob)
            self.cost_history_.append(cost)

            # Compute gradients
            error = y_prob - y

            gradient_w = (X.T @ error) / n_samples
            gradient_b = np.mean(error)

            # Update parameters
            self.weights_ -= self.learning_rate * gradient_w
            self.bias_ -= self.learning_rate * gradient_b

            if (
                self.verbose
                and iteration % self.print_every == 0
            ):
                print(
                    f"Iteration {iteration:4d} | "
                    f"Cost: {cost:.6f}"
                )

        return self

    def predict_proba(self, X):
        """
        Predict class probabilities.

        Returns
        -------
        np.ndarray
            Two columns:
            [:, 0] -> probability of class 0
            [:, 1] -> probability of class 1
        """
        self._check_fitted()

        X = np.asarray(X, dtype=float)

        positive_prob = sigmoid(
            X @ self.weights_ + self.bias_
        )

        negative_prob = 1 - positive_prob

        return np.column_stack(
            (negative_prob, positive_prob)
        )

    def predict(self, X):
        """
        Predict binary class labels.
        """
        positive_prob = self.predict_proba(X)[:, 1]

        return (
            positive_prob >= self.threshold
        ).astype(int)

    def _check_fitted(self):
        if self.weights_ is None or self.bias_ is None:
            raise RuntimeError(
                "Model has not been fitted yet. "
                "Call fit() before prediction."
            )