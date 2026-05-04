# STEP 1: Import libraries
import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt

# STEP 2: Load the MNIST dataset (built into Keras)
# x = pixel images, y = correct digit labels (0-9)
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
# x_train shape: (60000, 28, 28)  |  x_test shape: (10000, 28, 28)

# STEP 3: Preprocess - normalise pixel values from 0-255 to 0-1
# Neural networks train faster and more stably with small input values
x_train = x_train / 255.0
x_test  = x_test  / 255.0

# Flatten each 28x28 image into a 1D vector of 784 values
x_train = x_train.reshape(-1, 784)   # Shape: (60000, 784)
x_test  = x_test.reshape(-1, 784)    # Shape: (10000, 784)

# STEP 4: Build the Neural Network
model = keras.Sequential([
    keras.layers.Input(shape=(784,)),       # 784 input neurons (one per pixel)
    keras.layers.Dense(128, activation='relu'),  # Hidden layer 1: 128 neurons
    keras.layers.Dropout(0.2),              # Dropout prevents overfitting
    keras.layers.Dense(64, activation='relu'),   # Hidden layer 2: 64 neurons
    keras.layers.Dense(10, activation='softmax') # Output: 10 classes (0-9)
])
# relu: passes positive values, zeros out negatives - learns non-linear patterns
# softmax: converts raw scores to probabilities summing to 1.0

# STEP 5: Compile - configure the learning procedure
model.compile(
    optimizer='adam',                         # Adaptive learning rate optimiser
    loss='sparse_categorical_crossentropy',   # Loss for integer class labels
    metrics=['accuracy']                      # Track % correct predictions
)

# STEP 6: Train the model
# epochs=10: the model sees all 60,000 training images 10 times
# batch_size=32: weights updated after every 32 images (mini-batch GD)
history = model.fit(
    x_train, y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.1,  # 10% of training data used for validation
    verbose=1
)

# STEP 7: Evaluate on unseen test data
test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f'Test Accuracy: {test_accuracy * 100:.2f}%')  # Expected: ~97-98%

# STEP 8: Make a prediction on a single image
predictions = model.predict(x_test[:1])
print(f'Predicted digit: {np.argmax(predictions[0])}')
print(f'Actual digit:    {y_test[0]}')
