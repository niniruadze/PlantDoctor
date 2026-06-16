import cv2
import numpy as np
from keras.models import load_model

# -----------------------------
# LOAD MODEL + CLASS NAMES
# -----------------------------
model = load_model("plant_disease_model.keras")
class_names = np.load("class_names.npy")

IMAGE_SIZE = (224, 224)

# -----------------------------
# IMAGE TO TEST
# -----------------------------
image_path = "yellow.jpg"   # change to your image

# read image
image = cv2.imread(image_path)

if image is None:
    print("Image not found!")
    exit()

# resize
image_resized = cv2.resize(image, IMAGE_SIZE)

# normalize
image_array = image_resized.astype("float32") / 255.0

# add batch dimension
image_array = np.expand_dims(image_array, axis=0)

# -----------------------------
# PREDICTION
# -----------------------------
prediction = model.predict(image_array)

predicted_class_index = np.argmax(prediction)
confidence = np.max(prediction)

predicted_class_name = class_names[predicted_class_index]

# -----------------------------
# RESULTS
# -----------------------------
print("\nPrediction Results")
print("-------------------")
print("Predicted Disease:", predicted_class_name)
print("Confidence:", round(confidence * 100, 2), "%")