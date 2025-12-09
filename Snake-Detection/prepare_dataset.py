import os
import shutil
import random
from pathlib import Path

# --- Configuration ---
# 1. The path to your CURRENT folder containing the snake subfolders
#    Example: "dataset" or "raw_images"
SOURCE_DIR = "/Users/desilvaanuradha/Documents/FYP/IOS/untitled folder/Snake-Detection/dataset" 

# 2. The path where you want the NEW, organized dataset to go
#    Example: "snake_dataset"
DEST_DIR = "/Users/desilvaanuradha/Documents/FYP/IOS/untitled folder/Snake-Detection/snake_dataset"

# 3. The split ratio (0.8 means 80% training, 20% testing)
TRAIN_RATIO = 0.8

def prepare_dataset():
    # Check if source exists
    if not os.path.exists(SOURCE_DIR):
        print(f"❌ Error: Source directory '{SOURCE_DIR}' not found.")
        print("   Please create a folder named 'dataset' and put your snake folders inside it.")
        return

    # Create destination folders
    train_dir = os.path.join(DEST_DIR, "train")
    test_dir = os.path.join(DEST_DIR, "test")
    
    # Clean up destination if it exists (optional, be careful!)
    if os.path.exists(DEST_DIR):
        print(f"⚠️  Warning: Destination '{DEST_DIR}' already exists.")
        # shutil.rmtree(DEST_DIR) # Uncomment to auto-delete
    
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    print(f"🚀 Starting organization from '{SOURCE_DIR}' to '{DEST_DIR}'...")

    # Get list of classes (subfolders in source)
    classes = [d for d in os.listdir(SOURCE_DIR) if os.path.isdir(os.path.join(SOURCE_DIR, d))]
    
    if not classes:
        print("❌ No class folders found in source directory.")
        return

    total_images_moved = 0

    for class_name in classes:
        # Create clean class name (e.g., "Russell's Viper" -> "russells_viper")
        clean_name = class_name.lower().replace(" ", "_").replace("'", "").replace("(", "").replace(")", "")
        
        # Paths
        src_class_path = os.path.join(SOURCE_DIR, class_name)
        dest_train_class_path = os.path.join(train_dir, clean_name)
        dest_test_class_path = os.path.join(test_dir, clean_name)

        # Create class folders in train and test
        os.makedirs(dest_train_class_path, exist_ok=True)
        os.makedirs(dest_test_class_path, exist_ok=True)

        # Get all valid images
        images = [f for f in os.listdir(src_class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp'))]
        
        # Shuffle images for random split
        random.shuffle(images)
        
        # Calculate split index
        split_idx = int(len(images) * TRAIN_RATIO)
        
        train_images = images[:split_idx]
        test_images = images[split_idx:]

        # Move (or Copy) images
        # We use copy so you don't lose your original data
        for img in train_images:
            shutil.copy2(os.path.join(src_class_path, img), os.path.join(dest_train_class_path, img))
            
        for img in test_images:
            shutil.copy2(os.path.join(src_class_path, img), os.path.join(dest_test_class_path, img))

        print(f"   ✅ Processed '{class_name}': {len(train_images)} train, {len(test_images)} test")
        total_images_moved += len(images)

    print("-" * 30)
    print(f"🎉 Done! Processed {total_images_moved} images.")
    print(f"   Your ready-to-train dataset is in: {DEST_DIR}/")

if __name__ == "__main__":
    prepare_dataset()