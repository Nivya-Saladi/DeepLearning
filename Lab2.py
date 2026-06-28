import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=np.float32)

y = np.array([
    [0],
    [1],
    [1],
    [0]
], dtype=np.float32)

model = Sequential([
    Dense(4, input_dim=2, activation='relu'),   
    Dense(1, activation='sigmoid')             
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.fit(X, y, epochs=500, verbose=0)
loss, accuracy = model.evaluate(X, y, verbose=0)
print("Accuracy:", accuracy)

print("\nXOR Predictions:")
predictions = model.predict(X)
for i in range(len(X)):
    print(f"{X[i]} -> {round(predictions[i][0])} ({predictions[i][0]:.4f})")
