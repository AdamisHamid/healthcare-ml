import numpy as np

def standardise(X):
    mean = np.mean(X, axis = 0)
    std = np.std(X, axis = 0)
    return (X - mean) / std

def init_params(n_inputs, h, seed = 67):
    np.random.seed(seed)

    # Xavier initialisation: random, so hidden units start different (see Part 4)
    W1 = np.random.normal(0, np.sqrt(2 / (n_inputs + h)), (n_inputs, h))
    b1 = np.zeros(h)
    w2 = np.random.normal(0, np.sqrt(2 / (h + 1)), h)
    b2 = 0.0

    return W1, b1, w2, b2

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def forward(X, W1, b1, w2, b2):
    Z1 = X @ W1 + b1
    A1 = np.tanh(Z1)
    z2 = A1 @ w2 + b2
    y_pred = sigmoid(z2)

    return A1, y_pred

def compute_cost(y, y_pred):
    return -1 * np.mean(y * np.log(y_pred) +  (1 - y) * np.log(1 - y_pred))

def backward(X, y, A1, y_pred, w2):
    n = len(y)

    dz2 = (y_pred - y) / n
    dw2 = A1.T @ dz2
    db2 = np.sum(dz2)

    dA1 = np.outer(dz2, w2)
    dZ1 = dA1 * (1 - A1**2)

    dW1 = X.T @ dZ1
    db1 = np.sum(dZ1, axis = 0)

    return dW1, db1, dw2, db2

def gradient_descent(X, y, h, learning_rate, epochs, seed = 67):
    W1, b1, w2, b2 = init_params(X.shape[1], h, seed)
    cost_history = []

    for i in range(epochs):
        A1, y_pred = forward(X, W1, b1, w2, b2)
        J = compute_cost(y, y_pred)
        cost_history.append(J)

        dW1, db1, dw2, db2 = backward(X, y, A1, y_pred, w2)

        W1 = W1 - learning_rate * dW1
        b1 = b1 - learning_rate * db1
        w2 = w2 - learning_rate * dw2
        b2 = b2 - learning_rate * db2

    return (W1, b1, w2, b2), cost_history


if __name__ == "__main__":
    # Smoke test on the v0 classification data (1 input). Real experiments are step 10.
    from data import generate_classification_data

    x, y = generate_classification_data()
    X = standardise(x.reshape(-1, 1))

    params, cost_history = gradient_descent(X, y, h = 4, learning_rate = 0.5, epochs = 2000)
    _, y_pred = forward(X, *params)
    accuracy = np.mean((y_pred >= 0.5) == y)

    print(f"Cost: {cost_history[0]:.4f} at epoch 0, {cost_history[-1]:.4f} at epoch {len(cost_history) - 1}")
    print(f"Training accuracy: {accuracy:.3f}")
