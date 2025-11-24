# cnn_classification.py
"""
TP3: CIFAR-10 CNNs, Residual blocks, and Style Transfer scaffold.
Run: python cnn_classification.py
"""

import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
import os
from PIL import Image

# -------------------------
# Configuration
# -------------------------
NUM_CLASSES = 10
BATCH_SIZE = 64
EPOCHS = 12
EXP_DIR = "tp3_results"
os.makedirs(EXP_DIR, exist_ok=True)

# -------------------------
# Part 1: Load & preprocess CIFAR-10
# -------------------------
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
INPUT_SHAPE = x_train.shape[1:]  # (32,32,3)

# Normalize to [0,1]
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# One-hot encode labels
y_train_ohe = keras.utils.to_categorical(y_train, NUM_CLASSES)
y_test_ohe = keras.utils.to_categorical(y_test, NUM_CLASSES)

print("Input shape:", INPUT_SHAPE)
print("Labels shape (after ohe):", y_train_ohe.shape)  # TODO from sheet

# -------------------------
# Utility: plot utility
# -------------------------
def plot_history(history, filename_prefix):
    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1)
    plt.plot(history.history['accuracy'], label='train_acc')
    plt.plot(history.history['val_accuracy'], label='val_acc')
    plt.title('Accuracy')
    plt.legend()
    plt.subplot(1,2,2)
    plt.plot(history.history['loss'], label='train_loss')
    plt.plot(history.history['val_loss'], label='val_loss')
    plt.title('Loss')
    plt.legend()
    plt.tight_layout()
    path = os.path.join(EXP_DIR, f"{filename_prefix}_curves.png")
    plt.savefig(path)
    plt.close()
    print("Saved plot:", path)
    return path

# -------------------------
# Part 2: Basic CNN
# -------------------------
def build_basic_cnn(input_shape, num_classes):
    model = keras.Sequential([
        keras.layers.Conv2D(32, (3,3), activation='relu', padding='same', input_shape=input_shape),
        keras.layers.MaxPooling2D(pool_size=(2,2)),
        keras.layers.Conv2D(64, (3,3), activation='relu', padding='same'),
        keras.layers.MaxPooling2D(pool_size=(2,2)),
        keras.layers.Flatten(),
        keras.layers.Dense(512, activation='relu'),
        keras.layers.Dense(num_classes, activation='softmax')
    ])
    return model

print("\n--- Training basic CNN ---")
basic_model = build_basic_cnn(INPUT_SHAPE, NUM_CLASSES)
basic_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
history_basic = basic_model.fit(x_train, y_train_ohe, epochs=EPOCHS, batch_size=BATCH_SIZE, validation_split=0.1)
plot_history(history_basic, "basic_cnn")
basic_eval = basic_model.evaluate(x_test, y_test_ohe, verbose=2)
print("Basic CNN test loss/acc:", basic_eval)
basic_model.save(os.path.join(EXP_DIR, "basic_cnn.h5"))

# -------------------------
# Part 2b: Residual Block & small ResNet
# -------------------------
from tensorflow.keras import layers

def residual_block(x, filters, kernel_size=(3,3), stride=1):
    # Save input for skip
    shortcut = x
    # Main path
    y = layers.Conv2D(filters, kernel_size, strides=stride, padding='same', activation='relu')(x)
    y = layers.Conv2D(filters, kernel_size, padding='same')(y)
    # Skip path: if stride != 1 or channels mismatch, adapt shortcut
    if stride != 1 or int(shortcut.shape[-1]) != filters:
        shortcut = layers.Conv2D(filters, (1,1), strides=stride, padding='same')(shortcut)
    # Add
    z = layers.Add()([shortcut, y])
    z = layers.Activation('relu')(z)
    return z

def build_small_resnet(input_shape, num_classes):
    inputs = keras.Input(shape=input_shape)
    x = layers.Conv2D(32, (3,3), padding='same', activation='relu')(inputs)
    x = layers.MaxPooling2D((2,2))(x)
    x = residual_block(x, 32, stride=1)
    x = residual_block(x, 64, stride=2)  # reduces spatial dims
    x = residual_block(x, 64, stride=1)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu')(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = keras.Model(inputs, outputs)
    return model

print("\n--- Training small ResNet ---")
resnet = build_small_resnet(INPUT_SHAPE, NUM_CLASSES)
resnet.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
history_resnet = resnet.fit(x_train, y_train_ohe, epochs=EPOCHS, batch_size=BATCH_SIZE, validation_split=0.1)
plot_history(history_resnet, "small_resnet")
resnet_eval = resnet.evaluate(x_test, y_test_ohe, verbose=2)
print("ResNet test loss/acc:", resnet_eval)
resnet.save(os.path.join(EXP_DIR, "small_resnet.h5"))

# -------------------------
# Part 3: Advanced applications (conceptual) - outputs printed for report
# -------------------------
print("\n--- Concepts for segmentation, detection, and style transfer prepared ---")
# We'll provide textual answers in the report; code here is optional.

# -------------------------
# Part 3b: Style transfer scaffold (feature extractor)
# -------------------------
def load_and_process_img(path, target_size=(224,224)):
    img = Image.open(path).convert('RGB')
    img = img.resize(target_size)
    arr = np.array(img).astype('float32')
    # VGG expects inputs in range 0-255 with mean subtraction
    arr = keras.applications.vgg16.preprocess_input(arr)
    arr = np.expand_dims(arr, 0)
    return arr

def deprocess_img(processed):
    # inverse of preprocess_input (approx)
    x = processed.copy()
    if x.shape[0] == 1:
        x = np.squeeze(x, 0)
    # add mean values back
    x[..., 0] += 103.939
    x[..., 1] += 116.779
    x[..., 2] += 123.68
    x = x[..., ::-1]  # BGR->RGB
    x = np.clip(x, 0, 255).astype('uint8')
    return x

# Feature extractor using VGG16
vgg = keras.applications.VGG16(include_top=False, weights='imagenet')
vgg.trainable = False
# choose layers
content_layers = ['block5_conv2']
style_layers = ['block1_conv1','block2_conv1','block3_conv1','block4_conv1','block5_conv1']
extractor_outputs = [vgg.get_layer(name).output for name in style_layers + content_layers]
extractor = keras.Model(inputs=vgg.input, outputs=extractor_outputs)
print("Style transfer extractor ready. Example usage in report.")

# -------------------------
# Save a short summary file for the report
# -------------------------
with open(os.path.join(EXP_DIR, "summary.txt"), "w") as f:
    f.write("Basic CNN evaluation: loss, acc = %s\n" % (basic_eval,))
    f.write("Small ResNet evaluation: loss, acc = %s\n" % (resnet_eval,))
    f.write("Models saved in: %s\n" % EXP_DIR)

print("\nALL DONE. Results in folder:", EXP_DIR)
