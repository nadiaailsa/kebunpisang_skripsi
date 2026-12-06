import json
import numpy as np
from pathlib import Path

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input

# ==========================
# PATH
# ==========================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "efficientnetb0_model.keras"
CLASS_PATH = BASE_DIR / "models" / "class_indices.json"

TEST_IMAGE = BASE_DIR / "test_images" / "testambon.jpg"

# ==========================
# CHECK FILE
# ==========================

print("MODEL PATH :", MODEL_PATH)
print("MODEL EXISTS :", MODEL_PATH.exists())

print("CLASS PATH :", CLASS_PATH)
print("CLASS EXISTS :", CLASS_PATH.exists())

print("IMAGE PATH :", TEST_IMAGE)
print("IMAGE EXISTS :", TEST_IMAGE.exists())

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model tidak ditemukan:\n{MODEL_PATH}")

if not CLASS_PATH.exists():
    raise FileNotFoundError(f"class_indices.json tidak ditemukan:\n{CLASS_PATH}")

if not TEST_IMAGE.exists():
    raise FileNotFoundError(f"Gambar uji tidak ditemukan:\n{TEST_IMAGE}")

# ==========================
# LOAD MODEL
# ==========================

model = load_model(MODEL_PATH)

# ==========================
# LOAD CLASS
# ==========================

with open(CLASS_PATH, "r") as f:
    class_indices = json.load(f)

idx_to_class = {v: k for k, v in class_indices.items()}

# ==========================
# PREDICT FUNCTION
# ==========================

IMG_SIZE = (300, 300)


def predict_image(img_path):

    img = image.load_img(img_path, target_size=IMG_SIZE)

    img = image.img_to_array(img)

    img = np.expand_dims(img, axis=0)

    img = preprocess_input(img)

    prediction = model.predict(img, verbose=0)[0]

    print("\n===== PROBABILITAS CNN =====")

    for i, p in enumerate(prediction):
        print(f"{idx_to_class[i]} : {p:.4f}")

    print("============================")

    top3_idx = np.argsort(prediction)[-3:][::-1]

    top3 = []

    for idx in top3_idx:
        top3.append({
            "label": idx_to_class[idx],
            "confidence": round(float(prediction[idx]) * 100, 2)
        })

    predicted_class = top3[0]["label"]
    confidence = top3[0]["confidence"]

    return predicted_class, confidence, top3


# ==========================
# TEST
# ==========================

if __name__ == "__main__":

    label, confidence, top3 = predict_image(TEST_IMAGE)

    print("\n=================================")
    print("HASIL PREDIKSI")
    print("=================================")
    print(f"Label      : {label}")
    print(f"Confidence : {confidence:.2f}%")

    print("\nTop 3 Prediction")

    for i, item in enumerate(top3, start=1):
        print(f"{i}. {item['label']} ({item['confidence']:.2f}%)")