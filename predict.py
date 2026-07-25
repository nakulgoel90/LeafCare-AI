import numpy as np
import tensorflow as tf

from utils.preprocess import preprocess_image
from disease_info import disease_info

# -----------------------------
# Load Trained Model
# -----------------------------
model = tf.keras.models.load_model(
    "models/leaf_disease_model.keras"
)

# -----------------------------
# Label Mapping
# -----------------------------
label_map = {
    0: "Tomato_Early_blight",
    1: "Tomato_Late_blight",
    2: "Tomato_healthy"
}

# -----------------------------
# Prediction Function
# -----------------------------
def predict_disease(image_path):

    # Preprocess Image
    image = preprocess_image(image_path)

    if image is None:
        return None

    # Add Batch Dimension
    image = np.expand_dims(image, axis=0)

    # Predict
    prediction = model.predict(image, verbose=0)

    # Predicted Class
    predicted_class = int(np.argmax(prediction))

    # Confidence
    confidence = float(np.max(prediction) * 100)

    # Disease Name
    disease_name = label_map[predicted_class]

    # Disease Information
    info = disease_info[disease_name]

    return {
        "Disease": disease_name,
        "Confidence": round(confidence, 2),
        "Description": info["Description"],
        "Symptoms": info["Symptoms"],
        "Prevention": info["Prevention"]
    }


# -----------------------------
# Main Function
# -----------------------------
if __name__ == "__main__":

    image_path = input("Enter Image Path: ")

    result = predict_disease(image_path)

    if result is None:
        print("❌ Invalid Image Path!")

    else:
        print("\n========== Prediction Result ==========")
        print("Disease      :", result["Disease"])
        print("Confidence   :", result["Confidence"], "%")
        print("Description  :", result["Description"])
        print("Symptoms     :", result["Symptoms"])
        print("Prevention   :", result["Prevention"])