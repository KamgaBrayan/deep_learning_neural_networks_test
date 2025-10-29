import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
import mlflow
import mlflow.tensorflow

# === CONFIG ===
EPOCHS = 10
L2_LAMBDA = 0.001
DROPOUT_RATE = 0.3
LEARNING_RATES = [0.01, 0.001, 0.0005]
BATCH_SIZES = [64, 128]

mlflow.set_tracking_uri("file:./mlruns")
mlflow.tensorflow.autolog()

# === LOAD DATA ===
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
x_train = x_train.reshape(-1, 784)
x_test = x_test.reshape(-1, 784)

# === LOOP OVER HYPERPARAMETERS ===
for lr in LEARNING_RATES:
    for batch_size in BATCH_SIZES:
        with mlflow.start_run(run_name=f"BN_lr{lr}_bs{batch_size}"):
            print(f"\n🚀 Training with learning_rate={lr}, batch_size={batch_size}")

            # Log parameters
            mlflow.log_param("learning_rate", lr)
            mlflow.log_param("batch_size", batch_size)
            mlflow.log_param("l2_lambda", L2_LAMBDA)
            mlflow.log_param("dropout_rate", DROPOUT_RATE)

            # Model with Batch Normalization
            model = keras.Sequential([
                keras.layers.Dense(512, input_shape=(784,), activation='relu',
                                   kernel_regularizer=keras.regularizers.l2(L2_LAMBDA)),
                keras.layers.BatchNormalization(),
                keras.layers.Dropout(DROPOUT_RATE),
                
                keras.layers.Dense(256, activation='relu',
                                   kernel_regularizer=keras.regularizers.l2(L2_LAMBDA)),
                keras.layers.BatchNormalization(),
                keras.layers.Dropout(DROPOUT_RATE),

                keras.layers.Dense(10, activation='softmax')
            ])

            optimizer = keras.optimizers.Adam(learning_rate=lr)

            model.compile(
                optimizer=optimizer,
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy']
            )

            # Training
            history = model.fit(
                x_train, y_train,
                epochs=EPOCHS,
                batch_size=batch_size,
                validation_split=0.1,
                verbose=1
            )

            # Evaluation
            test_loss, test_acc = model.evaluate(x_test, y_test)
            print(f"✅ Test Accuracy: {test_acc:.4f}")
            mlflow.log_metric("test_accuracy", test_acc)

            # Save curves
            plt.figure(figsize=(10, 4))
            plt.subplot(1, 2, 1)
            plt.plot(history.history['accuracy'], label='Train acc')
            plt.plot(history.history['val_accuracy'], label='Val acc')
            plt.title(f'lr={lr}, bs={batch_size} - Accuracy')
            plt.legend()

            plt.subplot(1, 2, 2)
            plt.plot(history.history['loss'], label='Train loss')
            plt.plot(history.history['val_loss'], label='Val loss')
            plt.title(f'lr={lr}, bs={batch_size} - Loss')
            plt.legend()

            plt.tight_layout()
            filename = f"BN_lr{lr}_bs{batch_size}_curves.png"
            plt.savefig(filename)
            plt.close()
            mlflow.log_artifact(filename)

            # Save model
            model.save(f"mnist_BN_lr{lr}_bs{batch_size}.h5")
            mlflow.log_artifact(f"mnist_BN_lr{lr}_bs{batch_size}.h5")

print("\n✅ All BN experiments done. Check MLflow UI for comparison.")
