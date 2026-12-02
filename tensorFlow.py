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

"""Optimizer
Model के weights update करता है।

Examples:
SGD
Adam
RMSprop

Loss
Prediction कितनी गलत है, यह measure करता है।
Metrics
Model की performance measure करती हैं।"""


#fit() — बहुत common
model.fit(    x_train,    y_train,    epochs=10,    batch_size=32)


'''तुम्हें समझना चाहिए:
epochs
batch_size
validation_data
steps_per_epoch

Epoch
पूरे training dataset पर model का एक complete pass.
Batch size
एक बार में model को कितने samples दिए जा रहे हैं।'''

#Activation Functions
#ReLU
f(x) = max(0, x)

#Use:
activation="relu"


'''Sigmoid
Output generally:
0 → 1

Binary classification में common.'''

"""Softmax
Multiple classes के लिए probability distribution देता है।

Example:
Cat       0.10
Dog       0.75
Horse     0.15"""

model = keras.Sequential([
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dense(10, activation="softmax")
])

base_model = tf.keras.applications.MobileNetV2(
    weights="imagenet",
    include_top=False
)
dataset = tf.data.Dataset.from_tensor_slices(
    (x_train, y_train)
)

dataset = dataset.shuffle(1000)
dataset = dataset.batch(32)
dataset = dataset.prefetch(tf.data.AUTOTUNE)

#🔥 12. Training Callbacks

"""EarlyStopping
ModelCheckpoint
ReduceLROnPlateau
TensorBoard"""
callback = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3
)
"""EarlyStopping stops training when the monitored validation metric stops 
improving, helping reduce overfitting and unnecessary training."""
#🔥 13. Model Saving & Loading
model.save("model.keras")
model = tf.keras.models.load_model("model.keras")

#🔥 14. Model Evaluation
model.evaluate(x_test, y_test)
model.predict(x_test)

#🔥 15. Overfitting
"""Overfitting happens when a model performs very well on training data but poorly on unseen data.

Solutions:
Dropout
Regularization
Data Augmentation
Early Stopping
More Data
Transfer Learning"""

#🔥 16. GPU
print(tf.config.list_physical_devices("GPU"))
"""Question:
Why do we use GPU in deep learning?

Answer:
GPUs can perform many numerical operations in parallel, making them well suited for deep-learning workload"""
#🔥 17. TensorFlow Automatic Differentiation
with tf.GradientTape() as tape:
    y = x ** 2

dy_dx = tape.gradient(y, x)
'''
What is tf.GradientTape()?


tf.GradientTape records operations so TensorFlow can automatically compute gradients for differentiation.'''

#🔥 18. Custom Training Loop
with tf.GradientTape() as tape:

    predictions = model(x)

    loss = loss_function(y, predictions)

gradients = tape.gradient(
    loss,
    model.trainable_variables
)

optimizer.apply_gradients(
    zip(gradients, model.trainable_variables)
)

"""19. NLP / Transformers
Tokenization
Embedding
Sequence
Attention
Transformer
Encoder
Decoder
Self-Attention"""