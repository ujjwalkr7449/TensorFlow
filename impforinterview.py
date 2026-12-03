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