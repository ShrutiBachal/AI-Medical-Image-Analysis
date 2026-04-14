# src/predict.py

import cv2
import numpy as np
from tensorflow.keras.models import load_model

IMG_SIZE = 224

def predict_image(image_path):
    model = load_model("models/mobilenet_model.h5")

    img = cv2.imread(image_path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.reshape(img, (1, IMG_SIZE, IMG_SIZE, 3))

    prediction = model.predict(img)[0][0]

    if prediction > 0.5:
        print(f"Pneumonia Detected ({prediction:.2f})")
    else:
        print(f"Normal ({1 - prediction:.2f})")