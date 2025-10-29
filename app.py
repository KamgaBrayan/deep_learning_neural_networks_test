from flask import Flask, request, jsonify
import tensorflow as tf
from tensorflow import keras
import numpy as np

app = Flask(__name__)

# Load model
MODEL_PATH = "mnist_BN_lr0.001_bs64.h5"
model = keras.models.load_model(MODEL_PATH)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    if 'image' not in data:
        return jsonify({'error': 'No image provided'}), 400

    # Convert to numpy and preprocess
    image_data = np.array(data['image'])
    image_data = image_data.reshape(1, 784)
    image_data = image_data.astype("float32") / 255.0

    # Prediction
    prediction = model.predict(image_data)
    predicted_class = np.argmax(prediction, axis=1)[0]

    return jsonify({
        'prediction': int(predicted_class),
        'probabilities': prediction.tolist()
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
