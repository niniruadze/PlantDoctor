import os
import cv2
import shutil
import numpy as np
from sklearn.model_selection import train_test_split
from keras.models import Sequential
from keras.layers import Dense, Dropout
from keras.applications.vgg19 import VGG19
from keras.utils import to_categorical
from keras.callbacks import EarlyStopping, ModelCheckpoint

# ─────────────────────────────────────────────
# 1. CONFIGURATION  ← change these to match your setup
# ─────────────────────────────────────────────
MAIN_DIRECTORY  = "Dataset"          # your original dataset folder
TRAIN_DIR       = "PlantImages_Train"    # will be created automatically
TEST_DIR        = "PlantImages_Test"     # will be created automatically
IMAGE_SIZE      = (224, 224)
TEST_SIZE       = 0.2                    # 20% goes to test folder
RANDOM_STATE    = 1
EPOCHS          = 15
BATCH_SIZE      = 32
MODEL_SAVE_PATH = "plant_disease_model.keras"

# ─────────────────────────────────────────────
# 2. SPLIT FILES INTO TRAIN / TEST FOLDERS ON DISK
# ─────────────────────────────────────────────
print("=" * 55)
print("STEP 1 — Splitting dataset into Train / Test folders")
print("=" * 55)

directories = sorted([
    d for d in os.listdir(MAIN_DIRECTORY)
    if os.path.isdir(os.path.join(MAIN_DIRECTORY, d))
])

for subdirectory in directories:
    src_folder = os.path.join(MAIN_DIRECTORY, subdirectory)

    # collect all valid image files in this class
    all_files = [
        f for f in os.listdir(src_folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tiff"))
    ]

    if len(all_files) == 0:
        print(f"  ⚠  Skipping '{subdirectory}' — no images found")
        continue

    # split file names (not the images themselves) into train / test lists
    train_files, test_files = train_test_split(
        all_files,
        test_size    = TEST_SIZE,
        random_state = RANDOM_STATE
    )

    # create destination sub-folders
    train_dest = os.path.join(TRAIN_DIR, subdirectory)
    test_dest  = os.path.join(TEST_DIR,  subdirectory)
    os.makedirs(train_dest, exist_ok=True)
    os.makedirs(test_dest,  exist_ok=True)

    # copy files  (original dataset stays untouched)
    for f in train_files:
        shutil.copy(os.path.join(src_folder, f), os.path.join(train_dest, f))
    for f in test_files:
        shutil.copy(os.path.join(src_folder, f), os.path.join(test_dest,  f))

    print(f"  ✔  {subdirectory:30s} → train: {len(train_files):4d}  |  test: {len(test_files):4d}")

print(f"\n  Train folder → '{TRAIN_DIR}/'")
print(f"  Test  folder → '{TEST_DIR}/' \n")

# ─────────────────────────────────────────────
# 3. LOAD TRAINING IMAGES INTO MEMORY
# ─────────────────────────────────────────────
print("=" * 55)
print("STEP 2 — Loading training images")
print("=" * 55)

X_train_raw = []
y_train_raw = []
class_names = []

train_dirs = sorted([
    d for d in os.listdir(TRAIN_DIR)
    if os.path.isdir(os.path.join(TRAIN_DIR, d))
])

for label, subdirectory in enumerate(train_dirs):
    class_names.append(subdirectory)
    folder = os.path.join(TRAIN_DIR, subdirectory)
    loaded = 0

    for file in os.listdir(folder):
        file_path = os.path.join(folder, file)
        image = cv2.imread(file_path)
        if image is None:
            continue
        image = cv2.resize(image, IMAGE_SIZE)
        X_train_raw.append(image)
        y_train_raw.append(label)
        loaded += 1

    print(f"  Loaded class {label:2d}: {subdirectory:30s} ({loaded} images)")

# ─────────────────────────────────────────────
# 4. LOAD TEST IMAGES INTO MEMORY
# ─────────────────────────────────────────────
print("\nSTEP 3 — Loading test images")
print("=" * 55)

X_test_raw = []
y_test_raw = []

test_dirs = sorted([
    d for d in os.listdir(TEST_DIR)
    if os.path.isdir(os.path.join(TEST_DIR, d))
])

for label, subdirectory in enumerate(test_dirs):
    folder = os.path.join(TEST_DIR, subdirectory)
    loaded = 0

    for file in os.listdir(folder):
        file_path = os.path.join(folder, file)
        image = cv2.imread(file_path)
        if image is None:
            continue
        image = cv2.resize(image, IMAGE_SIZE)
        X_test_raw.append(image)
        y_test_raw.append(label)
        loaded += 1

    print(f"  Loaded class {label:2d}: {subdirectory:30s} ({loaded} images)")

# convert to numpy arrays
X_train = np.array(X_train_raw).astype("float32") / 255.0
X_test  = np.array(X_test_raw).astype("float32")  / 255.0

NUM_CLASSES  = len(class_names)
y_train_cat  = to_categorical(np.array(y_train_raw), num_classes=NUM_CLASSES)
y_test_cat   = to_categorical(np.array(y_test_raw),  num_classes=NUM_CLASSES)

print(f"\n  Total classes : {NUM_CLASSES}")
print(f"  Train samples : {len(X_train)}")
print(f"  Test  samples : {len(X_test)}")
print(f"  Classes       : {class_names}\n")

# save class names so the app can decode predictions later
np.save("class_names.npy", np.array(class_names))

# ─────────────────────────────────────────────
# 5. BUILD MODEL
# ─────────────────────────────────────────────
print("=" * 55)
print("STEP 4 — Building model")
print("=" * 55)

Base_model = VGG19(
    include_top  = False,
    input_shape  = (IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
    pooling      = "avg",
    weights      = "imagenet"
)
Base_model.trainable = False   # freeze VGG19 during initial training

model = Sequential()
model.add(Base_model)
model.add(Dense(units=256, activation="relu"))
model.add(Dropout(0.4))
model.add(Dense(units=128, activation="relu"))
model.add(Dropout(0.3))
model.add(Dense(units=64,  activation="relu"))
model.add(Dense(units=NUM_CLASSES, activation="softmax"))

model.compile(
    optimizer = "adam",
    loss      = "categorical_crossentropy",
    metrics   = ["accuracy"]
)

model.summary()

# ─────────────────────────────────────────────
# 6. CALLBACKS
# ─────────────────────────────────────────────
callbacks = [
    EarlyStopping(
        monitor             = "val_loss",
        patience            = 5,
        restore_best_weights= True,
        verbose             = 1
    ),
    ModelCheckpoint(
        filepath         = MODEL_SAVE_PATH,
        monitor          = "val_accuracy",
        save_best_only   = True,
        verbose          = 1
    )
]

# ─────────────────────────────────────────────
# 7. TRAIN
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 5 — Training")
print("=" * 55)

history = model.fit(
    X_train, y_train_cat,
    epochs          = EPOCHS,
    batch_size      = BATCH_SIZE,
    validation_data = (X_test, y_test_cat),
    callbacks       = callbacks,
    verbose         = 1
)

# ─────────────────────────────────────────────
# 8. FINAL EVALUATION ON TEST FOLDER IMAGES
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 6 — Final evaluation on test images")
print("=" * 55)

loss, accuracy = model.evaluate(X_test, y_test_cat, verbose=0)
print(f"\n  ✔  Test accuracy : {accuracy * 100:.2f}%")
print(f"  ✔  Test loss     : {loss:.4f}")

model.save(MODEL_SAVE_PATH)
print(f"\n  Model saved     → '{MODEL_SAVE_PATH}'")
print(f"  Class names     → 'class_names.npy'")
print(f"  Train images    → '{TRAIN_DIR}/'")
print(f"  Test  images    → '{TEST_DIR}/'")