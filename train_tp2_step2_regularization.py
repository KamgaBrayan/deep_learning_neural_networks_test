import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
import mlflow
import mlflow.tensorflow

# === CONFIGURATION ===
EPOCHS = 15
BATCH_SIZE = 128
L2_LAMBDA = 0.001
DROPOUT_RATE = 0.3

mlflow.tensorflow.autolog()

# === LOAD DATA ===
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

x_train = x_train.reshape(-1, 784)
x_test = x_test.reshape(-1, 784)

# === MLflow RUN ===
with mlflow.start_run():
    mlflow.log_param("epochs", EPOCHS)
    mlflow.log_param("batch_size", BATCH_SIZE)
    mlflow.log_param("l2_lambda", L2_LAMBDA)
    mlflow.log_param("dropout_rate", DROPOUT_RATE)

    # === MODEL ===
    model = keras.Sequential([
        keras.layers.Dense(512, activation='relu', input_shape=(784,),
                           kernel_regularizer=keras.regularizers.l2(L2_LAMBDA)),
        keras.layers.Dropout(DROPOUT_RATE),
        keras.layers.Dense(256, activation='relu',
                           kernel_regularizer=keras.regularizers.l2(L2_LAMBDA)),
        keras.layers.Dropout(DROPOUT_RATE),
        keras.layers.Dense(10, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # === TRAINING ===
    history = model.fit(
        x_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1
    )

    # === EVALUATION ===
    test_loss, test_acc = model.evaluate(x_test, y_test)
    print(f"✅ Test Accuracy with Regularization: {test_acc:.4f}")

    # === PLOTS ===
    plt.figure(figsize=(10,4))

    plt.subplot(1,2,1)
    plt.plot(history.history['accuracy'], label='Train acc')
    plt.plot(history.history['val_accuracy'], label='Val acc')
    plt.title('Accuracy evolution (Regularized)')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.subplot(1,2,2)
    plt.plot(history.history['loss'], label='Train loss')
    plt.plot(history.history['val_loss'], label='Val loss')
    plt.title('Loss evolution (Regularized)')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.savefig("regularized_training_curves.png")
    plt.show()

    # === SAVE MODEL ===
    model.save("mnist_tp2_regularized.h5")
    mlflow.log_artifact("regularized_training_curves.png")
    print("📦 Model and plots saved successfully.")
