import matplotlib.pyplot as plt
from tensorflow import keras

# Chargement du dataset
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Taille de la grille (par ex. 3x3 = 9 images)
rows, cols = 3, 3
plt.figure(figsize=(6, 6))

for i in range(rows * cols):
    plt.subplot(rows, cols, i + 1)  # position du subplot
    plt.imshow(x_train[i], cmap="gray")  # afficher l'image en niveaux de gris
    plt.title(f"Label: {y_train[i]}")    # afficher le chiffre correspondant
    plt.axis("off")                      # pas d’axes pour plus de clarté

plt.tight_layout()
plt.show()
