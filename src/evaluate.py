# src/evaluate.py

from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

import numpy as np
import os

def evaluate_model(model, test_gen):
    """
    Evaluates the model on the test generator and saves a confusion matrix.
    """
    # 1. Get predictions
    print("Generating predictions for test set...")
    test_gen.reset()  # Ensure we start from the beginning
    y_pred = model.predict(test_gen)
    y_pred_classes = (y_pred > 0.5).astype(int).flatten()
    
    # 2. Get true labels
    y_true = test_gen.classes
    
    # 3. Print Classification Report
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred_classes, target_names=list(test_gen.class_indices.keys())))

    # 4. Generate Confusion Matrix
    cm = confusion_matrix(y_true, y_pred_classes)

    # 5. Plot and Save
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=test_gen.class_indices.keys(), 
                yticklabels=test_gen.class_indices.keys())
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title("Confusion Matrix")
    
    os.makedirs("outputs/plots", exist_ok=True)
    save_path = "outputs/plots/confusion_matrix.png"
    plt.savefig(save_path)
    print(f"✅ Confusion Matrix saved to {save_path}")
    plt.show()