import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
import mlflow
import os

# === CONFIG ===
MODEL_PATH = "mnist_BN_lr0.001_bs64.h5"  # adjust if needed
mlflow.set_tracking_uri("file:./mlruns")

# === LOAD MODEL AND DATA ===
print("🔹 Loading model and data...")
model = keras.models.load_model(MODEL_PATH)
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

x_test = x_test.astype("float32") / 255.0
x_test_flat = x_test.reshape(-1, 784)

# === MAKE PREDICTIONS ===
predictions = model.predict(x_test_flat)
predicted_classes = np.argmax(predictions, axis=1)

# === IDENTIFY MISCLASSIFIED IMAGES ===
misclassified_indices = np.where(predicted_classes != y_test)[0]
correct_indices = np.where(predicted_classes == y_test)[0]

print(f"✅ Correct predictions: {len(correct_indices)}")
print(f"❌ Misclassified samples: {len(misclassified_indices)}")

# === VISUALIZE SOME EXAMPLES ===
def plot_examples(indices, title, filename):
    plt.figure(figsize=(10, 6))
    for i, idx in enumerate(indices[:12]):
        plt.subplot(3, 4, i + 1)
        plt.imshow(x_test[idx], cmap="gray")
        plt.title(f"True: {y_test[idx]}, Pred: {predicted_classes[idx]}")
        plt.axis("off")
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"🖼 Saved: {filename}")

# Correct predictions
plot_examples(correct_indices, "Correct Predictions", "correct_predictions.png")

# Misclassified predictions
plot_examples(misclassified_indices, "Misclassified Predictions", "misclassified_predictions.png")

# === LOG ARTIFACTS TO MLFLOW ===
with mlflow.start_run(run_name="visualization_analysis"):
    mlflow.log_artifact("correct_predictions.png")
    mlflow.log_artifact("misclassified_predictions.png")
    mlflow.log_param("model_used", MODEL_PATH)
    mlflow.log_metric("num_correct", len(correct_indices))
    mlflow.log_metric("num_misclassified", len(misclassified_indices))

print("✅ Visualization and analysis completed successfully.")
