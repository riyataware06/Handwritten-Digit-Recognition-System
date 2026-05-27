# Install TensorFlow first:
# pip install tensorflow matplotlib

import tensorflow as tf
import matplotlib.pyplot as plt

# Load dataset
mnist = tf.keras.datasets.mnist

(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalize data
x_train = x_train / 255.0
x_test = x_test / 255.0

# Build Neural Network
model = tf.keras.models.Sequential([
    tf.keras.layers.Flatten(input_shape=(28, 28)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])

# Compile model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train model
model.fit(x_train, y_train, epochs=5)

# Test accuracy
test_loss, test_acc = model.evaluate(x_test, y_test)

print("Test Accuracy:", test_acc)

# Predict one image
prediction = model.predict(x_test)

print("Predicted Digit:", prediction[0].argmax())

# Display image
plt.imshow(x_test[0], cmap='gray')
plt.title("Predicted Digit: " + str(prediction[0].argmax()))
plt.show()