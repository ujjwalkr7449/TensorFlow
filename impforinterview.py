#Tensor  properties 
import tensorflow as tf

x = tf.constant([[1, 2], [3, 4]])

print(x)
print(x.shape)
print(x.dtype)
print(tf.rank(x))


#Tensor operations
a = tf.constant([[1, 2], [3, 4]])
b = tf.constant([[5, 6], [7, 8]])

result = tf.matmul(a, b)

print(result)

#Matrix Multiplication
a = tf.constant([[1, 2], [3, 4]])
b = tf.constant([[5, 6], [7, 8]])

result = tf.matmul(a, b)

print(result)
#ReLU, Sigmoid, Softmax\
x = tf.constant([-2.0, 0.0, 2.0])

print(tf.nn.relu(x))
print(tf.nn.sigmoid(x))
print(tf.nn.softmax(x))

#tf.Variable
x = tf.Variable(10.0)

x.assign(20.0)
print(x)

x.assign_add(5.0)
print(x)
#GradientTape
import tensorflow as tf

x = tf.Variable(3.0)

with tf.GradientTape() as tape:
    y = x ** 2

gradient = tape.gradient(y, x)

print(gradient)


#Simple Neural Network
import tensorflow as tf

model = tf.keras.Sequential([
    tf.keras.layers.Dense(10, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

#Model tarin do 
model.fit(X_train, y_train, epochs=10, batch_size=32)
#Evaluate the model
model.evaluate(X_test, y_test)
#predict the output
predictions = model.predict(X_test)

