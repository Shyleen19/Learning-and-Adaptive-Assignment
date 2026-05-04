import tensorflow as tf
from tensorflow import keras
import numpy as np

# ── STEP 1: Load and preprocess data ─────────────────────────
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Normalise pixel values from [0,255] to [0,1]
x_train, x_test = x_train / 255.0, x_test / 255.0

# Flatten 28x28 images into 1D vectors of 784 values
x_train = x_train.reshape(-1, 784)
x_test  = x_test.reshape(-1, 784)

# ── STEP 2: Build the MLP architecture ───────────────────────
# Layer structure: Input(784) -> Dense(256) -> Dense(128) -> Dense(64) -> Output(10)
model = keras.Sequential([
    keras.layers.Input(shape=(784,)),

    # Hidden Layer 1: 256 neurons, ReLU activation
    # Learns low-level features (edges, strokes)
    keras.layers.Dense(256, activation='relu'),
    keras.layers.BatchNormalization(),   # Stabilises training
    keras.layers.Dropout(0.3),           # Prevents overfitting

    # Hidden Layer 2: 128 neurons
    # Learns mid-level combinations of features
    keras.layers.Dense(128, activation='relu'),
    keras.layers.BatchNormalization(),
    keras.layers.Dropout(0.2),

    # Hidden Layer 3: 64 neurons
    # Learns high-level abstract representations
    keras.layers.Dense(64, activation='relu'),

    # Output Layer: 10 neurons (one per digit class 0-9)
    # Softmax converts raw scores to class probabilities
    keras.layers.Dense(10, activation='softmax')
])

# ── STEP 3: Compile ──────────────────────────────────────────
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()

# ── STEP 4: Train ────────────────────────────────────────────
# Early stopping halts training when validation loss stops improving
early_stop = keras.callbacks.EarlyStopping(
    monitor='val_loss', patience=3, restore_best_weights=True
)

history = model.fit(
    x_train, y_train,
    epochs=20,
    batch_size=64,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=1
)

# ── STEP 5: Evaluate ─────────────────────────────────────────
loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f'Test Accuracy: {accuracy * 100:.2f}%')  # Expected: ~98%

# ── STEP 6: Predict ──────────────────────────────────────────
predictions = model.predict(x_test[:5])
for i in range(5):
    pred  = np.argmax(predictions[i])
    conf  = predictions[i][pred] * 100
    print(f'Image {i+1}: Predicted={pred}, Actual={y_test[i]}, Confidence={conf:.1f}%')
