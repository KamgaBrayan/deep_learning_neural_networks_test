import json
from tensorflow.keras.datasets import mnist

# Charger le dataset MNIST
(_, _), (x_test, y_test) = mnist.load_data()

# Choisir un échantillon (ici, la première image)
index = 2
image = x_test[index]
label = y_test[index]

# Normalisation (à adapter selon ton modèle)
image = image / 255.0

# Aplatir l'image 28x28 en 784 valeurs
flat_image = image.flatten().tolist()

# Créer un dictionnaire pour JSON
data = {"image": flat_image}

# Sauvegarder dans un fichier test.json
with open("test.json", "w") as f:
    json.dump(data, f)

print(f"✅ test.json generated successfully! (Label = {label})")
