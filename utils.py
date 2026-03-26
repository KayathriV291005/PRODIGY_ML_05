import numpy as np
import json
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

model = load_model("../models/food_model.h5")

with open("../models/classes.json") as f:
    class_indices = json.load(f)

labels = {v:k for k,v in class_indices.items()}

# 🔥 ADD THIS
calorie_dict = {
    "pizza": 285,
    "burger": 295,
    "dosa": 168,
    "idli": 39
}

def predict_image(img_path):
    img = image.load_img(img_path, target_size=(128,128))
    img_array = image.img_to_array(img)/255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = model.predict(img_array)
    class_idx = np.argmax(pred)

    label = labels[class_idx]
    calories = calorie_dict.get(label, "Not available")

    return label, calories