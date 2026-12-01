import numpy as np

def build_design_matrix(x):
    n = len(x)
    return np.column_stack([np.ones(n), x])

def compute_predictions(X, w):
    z = X @ w
    return 1 / (1 + np.exp(-z))

def compute_cost(y, y_pred):
    return -1 * np.mean(y * np.log(y_pred) +  (1 - y) * np.log(1 - y_pred))

def compute_gradients(X, y, w):
    n = len(y)

    y_pred = compute_predictions(X, w)
    error = y_pred - y

    dw = X.T @ error / n

    return dw

def gradient_descent(x, y, learning_rate, epochs):
    X = build_design_matrix(x)
    w = np.zeros(2)
    cost_history = []

    for i in range(epochs):
        y_pred = compute_predictions(X, w)
        J = compute_cost(y, y_pred)
        cost_history.append(J)

        dw = compute_gradients(X, y, w)

        w = w - learning_rate * dw

    return w, cost_history


if __name__ == "__main__":
    from data import generate_classification_data
    from logistic_regression import gradient_descent as scalar_gradient_descent

    x, y = generate_classification_data()

    w, cost_history = gradient_descent(x, y, learning_rate = 0.1, epochs = 1000)
    b0, b1, _ = scalar_gradient_descent(x, y, learning_rate = 0.1, epochs = 1000)

    print(f"Matrix form: b0 = {w[0]:.5f}, b1 = {w[1]:.5f}")
    print(f"v0 scalar:   b0 = {b0:.5f}, b1 = {b1:.5f}")
    print(f"Difference:  b0 = {abs(w[0] - b0):.2e}, b1 = {abs(w[1] - b1):.2e}")
