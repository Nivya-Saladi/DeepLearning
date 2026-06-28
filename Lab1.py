import numpy as np

def train_perceptron(X, y, lr=0.1, epochs=10):
    weights = np.zeros(X.shape[1])
    bias = 0
    for _ in range(epochs):
        for i in range(len(X)):
            linear_output = np.dot(X[i], weights) + bias
            y_pred = 1 if linear_output >= 0 else 0
            update = lr * (y[i] - y_pred)
            weights += update * X[i]
            bias += update

    return weights, bias

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([0, 0, 0, 1])
weights, bias = train_perceptron(X, y)

print("Final Weights:", weights)
print("Final Bias:", bias)

print("\n AND Gate Predictions:")
for x in X:
    linear_output = np.dot(x, weights) + bias
    prediction = 1 if linear_output >= 0 else 0
    print(x, "->", prediction)
