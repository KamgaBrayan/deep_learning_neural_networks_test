import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
import mlflow
import mlflow.tensorflow

# === CONFIGURATION ===
EPOCHS = 10
BATCH_SIZE = 128
L2_LAMBDA = 0.001
DROPOUT_RATE = 0.3
OPTIMIZERS = {
    "SGD": keras.optimizers.SGD(learning_rate=0.01, momentum=0.9),
    "RMSprop": keras.optimizers.RMSprop(learning_rate=0.001),
    "Adam": keras.optimizers.Adam(learning_rate=0.001)
}

mlflow.set_tracking_uri("file:./mlruns")
mlflow.tensorflow.autolog()

# === LOAD DATA ===
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
x_train = x_train.reshape(-1, 784)
x_test = x_test.reshape(-1, 784)

# === LOOP OVER OPTIMIZERS ===
for opt_name, optimizer in OPTIMIZERS.items():
    with mlflow.start_run(run_name=f"{opt_name}_experiment"):
        print(f"\n🚀 Training with optimizer: {opt_name}")

        # Log parameters
        mlflow.log_param("optimizer", opt_name)
        mlflow.log_param("epochs", EPOCHS)
        mlflow.log_param("batch_size", BATCH_SIZE)
        mlflow.log_param("l2_lambda", L2_LAMBDA)
        mlflow.log_param("dropout_rate", DROPOUT_RATE)

        # Model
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
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        # Training
        history = model.fit(
            x_train, y_train,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            validation_split=0.1,
            verbose=1
        )

        # Evaluation
        test_loss, test_acc = model.evaluate(x_test, y_test)
        print(f"✅ {opt_name} Test Accuracy: {test_acc:.4f}")
        mlflow.log_metric("test_accuracy", test_acc)

        # Save training curve
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.plot(history.history['accuracy'], label='Train acc')
        plt.plot(history.history['val_accuracy'], label='Val acc')
        plt.title(f'{opt_name} - Accuracy evolution')
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(history.history['loss'], label='Train loss')
        plt.plot(history.history['val_loss'], label='Val loss')
        plt.title(f'{opt_name} - Loss evolution')
        plt.legend()

        plt.tight_layout()
        plt.savefig(f"{opt_name}_training_curves.png")
        plt.close()
        mlflow.log_artifact(f"{opt_name}_training_curves.png")

        # Save model
        model.save(f"mnist_tp2_{opt_name}.h5")
        mlflow.log_artifact(f"mnist_tp2_{opt_name}.h5")

print("\n✅ All optimizers trained successfully. Check mlflow ui for comparison.")
