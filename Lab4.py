import numpy as np
from itertools import product
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam

X = np.array([
    [0,0],
    [0,1],
    [1,0],
    [1,1]
], dtype=np.float32)

y = np.array([
    [0],
    [1],
    [1],
    [0]
], dtype=np.float32)

learning_rates = [0.001, 0.01]
hidden_units = [4, 8]
batch_sizes = [1, 2]
dropout_rates = [0.0, 0.2]

all_combinations = list(product(
    learning_rates,
    hidden_units,
    batch_sizes,
    dropout_rates
))

grid = [
    all_combinations[0],
    all_combinations[3],
    all_combinations[6],
    all_combinations[10],
    all_combinations[15]
]

print("{:<6}{:<8}{:<10}{:<10}{:<10}{:<12}{:<12}".format(
    "Trial","LR","Hidden","Batch","Dropout","Loss","Accuracy"))

best_loss = float("inf")
best_acc = 0
best_params = None

for trial, (lr, hidden, batch, dropout) in enumerate(grid, start=1):

    model = Sequential([
        Dense(hidden, activation='relu', input_shape=(2,)),
        Dropout(dropout),
        Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    history = model.fit(
        X,
        y,
        epochs=300,
        batch_size=batch,
        verbose=0
    )

    loss, acc = model.evaluate(X, y, verbose=0)

    print("{:<6}{:<8}{:<10}{:<10}{:<10}{:<12.4f}{:<12.4f}".format(
        trial,
        lr,
        hidden,
        batch,
        dropout,
        loss,
        acc
    ))

    if acc > best_acc or (acc == best_acc and loss < best_loss):
        best_acc = acc
        best_loss = loss
        best_params = (lr, hidden, batch, dropout)

print("\nBest Hyperparameter Combination")
print("--------------------------------")
print("Learning Rate :", best_params[0])
print("Hidden Units  :", best_params[1])
print("Batch Size    :", best_params[2])
print("Dropout       :", best_params[3])
print("Training Loss :", best_loss)
print("Accuracy      :", best_acc)
