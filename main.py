import os
from src.train import train_model
from src.predict import predict_image
from src.gradcam import generate_gradcam
from tensorflow.keras.models import load_model

from src.evaluate import evaluate_model

def main():
    # Define paths
    train_dir = os.path.join("data/processed", "train")
    test_dir = os.path.join("data/processed", "test")

    # Double check that we have processed data
    if not os.path.exists(train_dir):
        print("Error: Processed data not found. Please run src/preprocessing.py first.")
        return

    print("--- Starting AI Medical Image Analysis Pipeline ---")
    
    # 1. Train the model and get the test generator
    model, test_gen = train_model(train_dir, test_dir)

    # 2. Evaluate the model (Confusion Matrix)
    print("\n--- Evaluating Model ---")
    evaluate_model(model, test_gen)

    print("\n✅ Pipeline complete! Model saved in models/ and plots in outputs/plots/")

    # 3. Predict on sample image
    sample_img = "data/raw/test/NORMAL/IM-0001-0001.jpeg"
    if os.path.exists(sample_img):
        print("\n--- Running Sample Prediction ---")
        predict_image(sample_img, model=model)
    else:
        print(f"Warning: Sample image not found at {sample_img}")

    # 4. Generate Grad-CAM heatmap
    print("\n--- Generating Grad-CAM Heatmap ---")
    generate_gradcam(model, sample_img)


if __name__ == "__main__":
    main()
