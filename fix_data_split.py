# Save this as: fix_data_split.py
import shutil
from pathlib import Path
import random

print("=" * 60)
print("Fixing Data Splits")
print("=" * 60)

# Paths
train_images = Path("data/processed/train/images")
train_labels = Path("data/processed/train/labels")

val_images = Path("data/processed/val/images")
val_labels = Path("data/processed/val/labels")

test_images = Path("data/processed/test/images")
test_labels = Path("data/processed/test/labels")

# Create directories
val_images.mkdir(parents=True, exist_ok=True)
val_labels.mkdir(parents=True, exist_ok=True)
test_images.mkdir(parents=True, exist_ok=True)
test_labels.mkdir(parents=True, exist_ok=True)

# Get all training images
all_images = list(train_images.glob("*.jpg")) + list(train_images.glob("*.png"))
print(f"Found {len(all_images)} training images")

# Shuffle
random.seed(42)
random.shuffle(all_images)

# Calculate splits: 70% train, 15% val, 15% test
total = len(all_images)
train_size = int(0.70 * total)
val_size = int(0.15 * total)

val_files = all_images[train_size:train_size + val_size]
test_files = all_images[train_size + val_size:]

print(f"Moving {len(val_files)} images to validation set...")
for img_path in val_files:
    # Move image
    shutil.move(str(img_path), str(val_images / img_path.name))
    
    # Move label
    label_path = train_labels / (img_path.stem + ".txt")
    if label_path.exists():
        shutil.move(str(label_path), str(val_labels / label_path.name))

print(f"Moving {len(test_files)} images to test set...")
for img_path in test_files:
    # Move image
    shutil.move(str(img_path), str(test_images / img_path.name))
    
    # Move label
    label_path = train_labels / (img_path.stem + ".txt")
    if label_path.exists():
        shutil.move(str(label_path), str(test_labels / label_path.name))

# Verify
remaining_train = len(list(train_images.glob("*.jpg"))) + len(list(train_images.glob("*.png")))
val_count = len(list(val_images.glob("*.jpg"))) + len(list(val_images.glob("*.png")))
test_count = len(list(test_images.glob("*.jpg"))) + len(list(test_images.glob("*.png")))

print("\n" + "=" * 60)
print("✅ Data Split Complete!")
print("=" * 60)
print(f"Training images:   {remaining_train:,}")
print(f"Validation images: {val_count:,}")
print(f"Test images:       {test_count:,}")
print(f"Total:             {remaining_train + val_count + test_count:,}")
print("=" * 60)