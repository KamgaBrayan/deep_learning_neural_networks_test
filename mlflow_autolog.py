import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import numpy as np
import mlflow
import mlflow.tensorflow
import os

# Activer l’autolog de MLflow (suit automatiquement params, metrics, modèle, etc.)
mlflow.tensorflow.autolog(log_models=True)

# Chargement du dataset MNIST
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Normalisation des données
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Redimensionnement des images pour les réseaux fully-connected
x_train = x_train.reshape(60000, 784)
x_test = x_test.reshape(10000, 784)

# Hyperparamètres
EPOCHS = 5
BATCH_SIZE = 128
DROPOUT_RATE = 0.2

# === Début de l’expérience MLflow ===
with mlflow.start_run():

    # Enregistrement manuel des hyperparamètres
    mlflow.log_param("epochs", EPOCHS)
    mlflow.log_param("batch_size", BATCH_SIZE)
    mlflow.log_param("dropout_rate", DROPOUT_RATE)

    # Construction du modèle
    model = keras.Sequential([
        keras.layers.Dense(512, activation='relu', input_shape=(784,)),
        keras.layers.Dropout(DROPOUT_RATE),
        keras.layers.Dense(10, activation='softmax')
    ])

    # Compilation du modèle
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Entraînement avec validation et enregistrement de l’historique
    history = model.fit(
        x_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        verbose=2
    )

    # Évaluation sur le test set
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Précision sur les données de test: {test_acc:.4f}")

    # Logging manuel d’une métrique finale
    mlflow.log_metric("test_accuracy", test_acc)

    # === Sauvegarde d’artefacts ===
    os.makedirs("artefacts", exist_ok=True)

    # 1) Sauvegarde du modèle
    model.save("artefacts/mnist_model.h5")
    mlflow.log_artifact("artefacts/mnist_model.h5")

    # 2) Sauvegarde des courbes d’apprentissage
    plt.figure(figsize=(8, 5))
    plt.plot(history.history["accuracy"], label="train acc")
    plt.plot(history.history["val_accuracy"], label="val acc")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.title("Courbe d’accuracy")
    plot_path = "artefacts/training_accuracy.png"
    plt.savefig(plot_path)
    mlflow.log_artifact(plot_path)
    plt.close()

    # 3) Sauvegarde des requirements
    with open("artefacts/requirements.txt", "w") as f:
        f.write("tensorflow\nmlflow\nmatplotlib\nnumpy\n")
    mlflow.log_artifact("artefacts/requirements.txt")
