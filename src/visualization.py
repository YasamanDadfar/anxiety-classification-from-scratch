import numpy as np
import matplotlib.pyplot as plt


def plot_decision_boundary(
    model,
    scaler,
    X_raw,
    y,
    feature_names,
    title,
    ax=None,
    grid_points=300,
):
    """
    Plot the decision boundary of a binary classifier
    using two input features.

    Parameters
    ----------
    model : estimator
        Fitted classifier with a predict() method.

    scaler : fitted transformer
        Transformer used to scale the two selected features.

    X_raw : array-like, shape (n_samples, 2)
        Feature values in their original scale.

    y : array-like
        Binary target labels.

    feature_names : list[str]
        Names of the two selected features.

    title : str
        Plot title.

    ax : matplotlib.axes.Axes, optional
        Axis on which to draw the plot.

    grid_points : int
        Number of points along each grid dimension.
    """

    X_raw = np.asarray(X_raw)
    y = np.asarray(y)

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 6))

    # Define plotting range using original feature scale
    x_min = X_raw[:, 0].min() - 0.5
    x_max = X_raw[:, 0].max() + 0.5

    y_min = X_raw[:, 1].min() - 0.5
    y_max = X_raw[:, 1].max() + 0.5

    # Create grid
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, grid_points),
        np.linspace(y_min, y_max, grid_points),
    )

    grid_raw = np.column_stack([
        xx.ravel(),
        yy.ravel(),
    ])

    # Apply the same scaling used during training
    grid_scaled = scaler.transform(grid_raw)

    # Predict every point on the grid
    predictions = model.predict(
        grid_scaled
    ).reshape(xx.shape)

    # Decision regions
    ax.contourf(
        xx,
        yy,
        predictions,
        alpha=0.25,
        cmap="coolwarm",
    )

    # Original observations
    ax.scatter(
        X_raw[:, 0],
        X_raw[:, 1],
        c=y,
        cmap="coolwarm",
        edgecolor="black",
        alpha=0.65,
    )

    ax.set_xlabel(feature_names[0])
    ax.set_ylabel(feature_names[1])
    ax.set_title(title)

    return ax