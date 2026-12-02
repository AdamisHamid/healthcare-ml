import numpy as np
from neural_network import init_params, forward, compute_cost, backward

def cost_at(X, y, params):
    _, y_pred = forward(X, *params)
    return compute_cost(y, y_pred)

def numerical_gradient(X, y, params, index, epsilon = 1e-5):
    # Central difference for every entry of params[index]
    params = [np.array(p, dtype = float) for p in params]
    theta = params[index]
    grad = np.zeros_like(theta)

    for position in np.ndindex(theta.shape):
        original = theta[position]

        theta[position] = original + epsilon
        J_plus = cost_at(X, y, params)

        theta[position] = original - epsilon
        J_minus = cost_at(X, y, params)

        theta[position] = original
        grad[position] = (J_plus - J_minus) / (2 * epsilon)

    return grad

def relative_error(a, b):
    numerator = np.abs(a - b)
    denominator = np.abs(a) + np.abs(b)
    return np.max(np.where(denominator == 0, 0, numerator / np.maximum(denominator, 1e-300)))


if __name__ == "__main__":
    np.random.seed(0)
    n, n_inputs, h = 5, 2, 3

    X = np.random.normal(0, 1, (n, n_inputs))
    y = np.random.randint(0, 2, n).astype(float)
    params = init_params(n_inputs, h, seed = 1)

    A1, y_pred = forward(X, *params)
    backprop = backward(X, y, A1, y_pred, params[2])

    names = ["W1", "b1", "w2", "b2"]
    for index, name in enumerate(names):
        numerical = numerical_gradient(X, y, params, index)
        error = relative_error(np.array(backprop[index]), numerical)
        status = "OK" if error < 1e-7 else "CHECK"
        print(f"{name:<3} max relative error = {error:.2e}   {status}")
