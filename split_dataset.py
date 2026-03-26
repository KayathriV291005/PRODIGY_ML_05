import os
import shutil
import random

# 👉 IMPORTANT: உங்கள் dataset path (change only if needed)
SOURCE_DIR = r"C:\Users\acer\Desktop\food calorie project\dataset"

TRAIN_DIR = os.path.join(SOURCE_DIR, "train")
TEST_DIR = os.path.join(SOURCE_DIR, "test")

# create train & test folders
os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(TEST_DIR, exist_ok=True)

for class_name in os.listdir(SOURCE_DIR):

    # skip train/test folders
    if class_name in ["train", "test"]:
        continue

    class_path = os.path.join(SOURCE_DIR, class_name)

    if not os.path.isdir(class_path):
        continue

    # get only images
    images = []
    for img in os.listdir(class_path):
        if img.lower().endswith(('.jpg', '.jpeg', '.png')):
            images.append(img)

    if len(images) == 0:
        print(f"⚠️ No images found in {class_name}")
        continue

    random.shuffle(images)

    split_index = int(0.8 * len(images))

    train_imgs = images[:split_index]
    test_imgs = images[split_index:]

    # create class folders
    train_class_path = os.path.join(TRAIN_DIR, class_name)
    test_class_path = os.path.join(TEST_DIR, class_name)

    os.makedirs(train_class_path, exist_ok=True)
    os.makedirs(test_class_path, exist_ok=True)

    # copy images
    for img in train_imgs:
        shutil.copy2(
            os.path.join(class_path, img),
            os.path.join(train_class_path, img)
        )

    for img in test_imgs:
        shutil.copy2(
            os.path.join(class_path, img),
            os.path.join(test_class_path, img)
        )

    print(f"✅ {class_name} → Train: {len(train_imgs)}, Test: {len(test_imgs)}")

print("\n🎉 Dataset split successfully completed!")