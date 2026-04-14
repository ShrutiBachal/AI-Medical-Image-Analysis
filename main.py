import os
from src.train import train_model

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

if __name__ == "__main__":
    main()
