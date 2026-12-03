#Tensor  properties 
import tensorflow as tf

x = tf.constant([[1, 2], [3, 4]])

print(x)
print(x.shape)
print(x.dtype)
print(tf.rank(x))