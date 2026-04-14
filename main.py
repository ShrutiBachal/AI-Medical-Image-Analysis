import os
from src.train import train_model
from src.predict import predict_image
from src.gradcam import generate_gradcam
from tensorflow.keras.models import load_model

def main():
    # Define paths
    train_dir = os.path.join("data/processed", "train")
    test_dir = os.path.join("data/processed", "test")

    # Double check that we have processed data
    if not os.path.exists(train_dir):
        print("Error: Processed data not found. Please run src/preprocessing.py first.")
        return

    print("--- Starting AI Medical Image Analysis Pipeline ---")
    
    # Train the model
    # Note: We now split the 'train' folder internally for validation (20%)
    model = train_model(train_dir, test_dir)

    print("\n✅ Pipeline complete! Model saved in models/ and plots in outputs/plots/")

    # Predict on sample image
    sample_img = "data/raw/test/NORMAL/IM-0001-0001.jpeg"
    if os.path.exists(sample_img):
        predict_image(sample_img)
    else:
        print(f"Warning: Sample image not found at {sample_img}")

    # Load model for Grad-CAM
    model = load_model("models/mobilenet_model.h5")

    # Generate heatmap
    generate_gradcam(model, sample_img)

if __name__ == "__main__":
    main()
