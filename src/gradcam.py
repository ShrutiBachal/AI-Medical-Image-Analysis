# src/gradcam.py

import numpy as np
import cv2
import os
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model


def get_gradcam_heatmap(model, img_array, last_conv_layer_name="Conv_1"):
    """
    Generates Grad-CAM heatmap by tracing gradients through Sequential layers.
    """
    # 1. Get the base model (MobileNetV2) and the rest of the layers
    base_model = model.layers[0]
    
    # 2. Build a functional model for the base part to get the conv layer output
    try:
        last_conv_layer = base_model.get_layer(last_conv_layer_name)
    except:
        # Fallback to standard MobileNetV2 layer name if "Conv_1" fails
        last_conv_layer = base_model.get_layer("out_relu")

    base_grad_model = Model(
        inputs=base_model.input,
        outputs=[last_conv_layer.output, base_model.output]
    )

    # 3. Trace gradients from final prediction back to the conv layer
    with tf.GradientTape() as tape:
        conv_outputs, base_outputs = base_grad_model(img_array)
        
        # Pass base_outputs through the remaining layers of the Sequential model
        x = base_outputs
        for layer in model.layers[1:]:
            x = layer(x)
        
        predictions = x
        loss = predictions[:, 0]

    # 4. Standard Grad-CAM calculation
    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = np.maximum(heatmap, 0) / (np.max(heatmap) + 1e-10)
    return np.array(heatmap)


def apply_heatmap(image_path, heatmap, alpha=0.4):
    """
    Overlay heatmap on original image
    """

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found at {image_path}")
    img = cv2.resize(img, (224, 224))

    heatmap = cv2.resize(heatmap, (224, 224))
    heatmap = np.uint8(255 * heatmap)

    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    superimposed_img = cv2.addWeighted(img, 1 - alpha, heatmap, alpha, 0)

    return superimposed_img


def generate_gradcam(model, image_path):
    """
    Full pipeline: image → heatmap → overlay
    """
    # Ensure heatmap directory exists
    os.makedirs("outputs/heatmaps", exist_ok=True)

    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image {image_path}")
        return
        
    img = cv2.resize(img, (224, 224))
    img = img / 255.0

    img_array = np.expand_dims(img, axis=0)

    try:
        heatmap = get_gradcam_heatmap(model, img_array)
        result = apply_heatmap(image_path, heatmap)

        # Save output
        save_path = "outputs/heatmaps/gradcam_result.jpg"
        cv2.imwrite(save_path, result)
        print(f"✅ Grad-CAM saved to {save_path}")

        # Display
        plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
        plt.title("Grad-CAM Result")
        plt.axis("off")
        plt.show()
    except Exception as e:
        print(f"❌ Grad-CAM Error: {e}")
