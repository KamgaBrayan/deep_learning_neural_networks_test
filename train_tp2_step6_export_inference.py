import tensorflow as tf
from tensorflow import keras
import numpy as np
import time
import mlflow
import os

# === CONFIG ===
MODEL_PATH = "mnist_BN_lr0.001_bs64.h5"  # adjust if necessary
mlflow.set_tracking_uri("file:./mlruns")

# === LOAD MODEL ===
print("🔹 Loading trained model...")
model = keras.models.load_model(MODEL_PATH)

# === LOAD TEST DATA ===
(_, _), (x_test, y_test) = keras.datasets.mnist.load_data()
x_test = x_test.astype("float32") / 255.0
x_test_flat = x_test.reshape(-1, 784)

# === INFERENCE TEST ===
sample = x_test_flat[:1000]  # test on 1000 images
start_time = time.time()
predictions = model.predict(sample)
end_time = time.time()

# Compute average inference time
avg_time_per_sample = (end_time - start_time) / len(sample)
predicted_classes = np.argmax(predictions, axis=1)
accuracy = np.mean(predicted_classes == y_test[:1000])

print(f"✅ Inference Accuracy (1000 samples): {accuracy:.4f}")
print(f"⚡ Average Inference Time: {avg_time_per_sample * 1000:.4f} ms/sample")

# === EXPORT MODELS ===
keras_format_path = "mnist_BN.keras"
onnx_path = "mnist_BN.onnx"
tflite_path = "mnist_BN.tflite"

# 1️⃣ Save in .keras format
model.save(keras_format_path)
print(f"💾 Saved {keras_format_path}")

# 2️⃣ Convert to ONNX
try:
    import tf2onnx
    spec = (tf.TensorSpec((None, 784), tf.float32, name="input"),)
    onnx_model, _ = tf2onnx.convert.from_keras(model, input_signature=spec, output_path=onnx_path)
    print(f"💾 Saved {onnx_path}")
except Exception as e:
    print(f"⚠️ ONNX conversion failed: {e}")

# 3️⃣ Convert to TensorFlow Lite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()
with open(tflite_path, "wb") as f:
    f.write(tflite_model)
print(f"💾 Saved {tflite_path}")

# === LOG TO MLFLOW ===
with mlflow.start_run(run_name="model_export_inference"):
    mlflow.log_param("model_source", MODEL_PATH)
    mlflow.log_metric("inference_accuracy", float(accuracy))
    mlflow.log_metric("avg_inference_time_ms", float(avg_time_per_sample * 1000))

    for file in [MODEL_PATH, keras_format_path, onnx_path, tflite_path]:
        if os.path.exists(file):
            mlflow.log_artifact(file)

print("\n✅ Model export and inference testing completed successfully.")
