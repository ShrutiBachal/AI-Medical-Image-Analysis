# src/predict.py

import cv2
import numpy as np
from tensorflow.keras.models import load_model

IMG_SIZE = 224

import os

def predict_image(image_path, model=None):
    if model is None:
        model = load_model("models/mobilenet_model.h5")

    # Load and preprocess
    img_orig = cv2.imread(image_path)
    if img_orig is None:
        print(f"Error: Could not load image {image_path}")
        return
        
    img = cv2.resize(img_orig, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img_array = np.reshape(img, (1, IMG_SIZE, IMG_SIZE, 3))

    # Predict
    prediction = model.predict(img_array)[0][0]
    result_text = "Pneumonia Detected" if prediction > 0.5 else "Normal"
    confidence = prediction if prediction > 0.5 else (1 - prediction)
    
    print(f"Result: {result_text} ({confidence:.2f})")

    # Overlay text on image for saving
    output_img = img_orig.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    color = (0, 0, 255) if prediction > 0.5 else (0, 255, 0)
    cv2.putText(output_img, f"{result_text} ({confidence:.2f})", (20, 50), font, 1.5, color, 3)

    # Save labeled prediction
    os.makedirs("outputs/predictions", exist_ok=True)
    save_path = "outputs/predictions/sample_prediction.png"
    cv2.imwrite(save_path, output_img)
    print(f"✅ Labeled prediction saved to {save_path}")

    return result_text
