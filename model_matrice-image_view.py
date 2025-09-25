import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt

#Chargement du jeu de donn es MNIST
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

print(x_train.shape)       # dimensions
print(y_train.shape)       # dimensions des labels

print(x_train[0])          # affiche la 1ère image (matrice 28x28)
print(y_train[0])

plt.imshow(x_train[0].reshape(28,28), cmap="gray")
plt.title(f"Label: {y_train[0]}")
plt.show()