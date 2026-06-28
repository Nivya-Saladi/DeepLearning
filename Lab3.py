import numpy as np
import tensorflow as tf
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

experiments = [
    {"lr":0.01, "hidden":4,  "batch":1, "dropout":0.0},
    {"lr":0.01, "hidden":8,  "batch":2, "dropout":0.2},
    {"lr":0.001,"hidden":8,  "batch":1, "dropout":0.0},
    {"lr":0.001,"hidden":16, "batch":2, "dropout":0.3},
    {"lr":0.005,"hidden":12, "batch":4, "dropout":0.2}
]

print("{:<6}{:<8}{:<12}{:<10}{:<12}{:<12}".format(
    "Trial","LR","Hidden","Batch","Loss","Accuracy"))

for i, exp in enumerate(experiments, start=1):
    model = Sequential([
        Dense(exp["hidden"], activation='relu', input_shape=(2,)),
        Dropout(exp["dropout"]),
        Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer=Adam(learning_rate=exp["lr"]),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    history = model.fit(
        X, y,
        epochs=300,
        batch_size=exp["batch"],
        verbose=0
    )

    loss, acc = model.evaluate(X, y, verbose=0)
    print("{:<6}{:<8}{:<12}{:<10}{:<12.4f}{:<12.4f}".format(
        i,
        exp["lr"],
        exp["hidden"],
        exp["batch"],
        loss,
        acc
    ))
