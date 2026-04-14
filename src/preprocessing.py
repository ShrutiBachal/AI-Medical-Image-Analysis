import os
import cv2
import numpy as np
from tqdm import tqdm

from tensorflow.keras.preprocessing.image import ImageDataGenerator

def get_data_generators(train_dir, test_dir, batch_size=32, img_size=224):
    """
    Creates data generators with an internal 20% validation split.
    """
    # Initialize generator with normalization and 20% split
    train_datagen = ImageDataGenerator(
        rescale=1./255, 
        rotation_range=20, 
        horizontal_flip=True,
        validation_split=0.2  # 20% of training data will be used for validation
    )
    
    test_datagen = ImageDataGenerator(rescale=1./255)

    # Training Generator
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode='binary',
        subset='training'  # Uses 80%
    )

    # Validation Generator (from the SAME folder)
    val_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode='binary',
        subset='validation'  # Uses 20%
    )

    # Test Generator
    test_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode='binary',
        shuffle=False
    )

    return train_generator, val_generator, test_generator

def preprocess_images(input_dir, output_dir, img_size=224):
    """
    Reads images, resizes them, and saves to the output directory.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Walk through the directory structure
    for root, dirs, files in os.walk(input_dir):
        # Determine the relative path to maintain the same structure in output
        rel_path = os.path.relpath(root, input_dir)
        target_dir = os.path.join(output_dir, rel_path)
        
        if not os.path.exists(target_dir):
            os.makedirs(target_dir)

        print(f"Processing: {rel_path if rel_path != '.' else 'Root'}")
        
        # Filter for image files
        image_files = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        for filename in tqdm(image_files, desc=f"Images in {rel_path}"):
            img_path = os.path.join(root, filename)
            
            try:
                # Load image
                img = cv2.imread(img_path)
                if img is None:
                    continue
                
                # Resize image
                img_resized = cv2.resize(img, (img_size, img_size))
                
                # Note: Pixel normalization usually happens during training (Tensors), 
                # but we'll save the resized images as uint8 to save space.
                
                # Save processed image
                save_path = os.path.join(target_dir, filename)
                cv2.imwrite(save_path, img_resized)
                
            except Exception as e:
                print(f"Error processing {img_path}: {e}")

if __name__ == "__main__":
    RAW_DIR = "data/raw/chest_xray"
    PROCESSED_DIR = "data/processed"
    SIZE = 224
    
    # Process each split if it exists
    for split in ["train", "test", "val"]:
        input_split = os.path.join(RAW_DIR, split)
        output_split = os.path.join(PROCESSED_DIR, split)
        
        if os.path.exists(input_split):
            print(f"\n--- Starting Preprocessing for {split} set ---")
            preprocess_images(input_split, output_split, img_size=SIZE)
        else:
            print(f"Warning: Split {split} not found in {RAW_DIR}")

    print("\n[SUCCESS] All images preprocessed and saved to data/processed/")
