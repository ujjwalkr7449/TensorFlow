import tensorflow as tf

x = tf.constant([[1, 2], [3, 4]])

print(x)
print(x.shape)
print(x.ndim)
print(x.dtype)
x = tf.Variable([1.0, 2.0, 3.0])

x.assign([4.0, 5.0, 6.0])
"""tf.Variable is used for values that need to be 
updated during training, such as neural network weights and biases
tf.constant
    ↓
Value normally doesn't change

tf.Variable
    ↓
Value can be updated"""
w = tf.Variable(2.0)

w.assign(5.0)

print(w)

from tensorflow import keras
from tensorflow.keras import layers

model = keras.Sequential([
    layers.Dense(128, activation="relu"),
    layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax")
])
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)