from src.preprocessing import get_data_generators
from src.model import build_model
import matplotlib.pyplot as plt
import os

def train_model(train_dir, test_dir):
    # Create data generators (Loads images batch-by-batch)
    train_gen, val_gen, test_gen = get_data_generators(train_dir, test_dir)

    model = build_model()

    # Train the model
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=5
    )

    # Save model
    model.save("models/mobilenet_model.h5")

    # Plot accuracy
    plt.plot(history.history['accuracy'], label='train')
    plt.plot(history.history['val_accuracy'], label='val')
    plt.legend()
    plt.title("Accuracy")
    plt.savefig("outputs/plots/accuracy.png")
    plt.show()

    return model, test_gen