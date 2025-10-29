import joblib
import numpy as np
from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# ---------------------------
# Load Models
# ---------------------------
tabular_model = joblib.load("soil_health_xgb_model.pkl")
image_model = load_model("soil_classifier_with_notsoil.h5")

# Detect input size dynamically from CNN
IMG_HEIGHT, IMG_WIDTH = image_model.input_shape[1:3]

classes = ["Good", "Moderate", "Poor", "Not Soil"]

app = Flask(__name__)

# ---------------------------
# Manual Category Mappings
# (⚠️ must match training dataset encoding)
# ---------------------------
soil_mapping = {"Clayey": 0, "Loamy": 1, "Sandy": 2}
crop_mapping = {"Wheat": 0, "Rice": 1, "Maize": 2}
irrigation_mapping = {"Drip": 0, "Flood": 1, "Sprinkler": 2}
state_mapping = {"Tamil Nadu": 0, "Kerala": 1, "Karnataka": 2}
district_mapping = {"Chennai": 0, "Coimbatore": 1, "Madurai": 2}

# ---------------------------
# Tabular Prediction
# ---------------------------
def predict_tabular(features_dict):
    feature_order = [
        "district", "state", "latitude", "longitude", "soil_type",
        "ndvi", "rainfall_mm", "temperature_c", "humidity_pct",
        "crop_type", "fertilizer_kg_ha", "irrigation_type", "slope_deg"
    ]

    X_input = []
    for feat in feature_order:
        if feat == "soil_type":
            X_input.append(soil_mapping.get(features_dict[feat], 0))
        elif feat == "crop_type":
            X_input.append(crop_mapping.get(features_dict[feat], 0))
        elif feat == "irrigation_type":
            X_input.append(irrigation_mapping.get(features_dict[feat], 0))
        elif feat == "state":
            X_input.append(state_mapping.get(features_dict[feat], 0))
        elif feat == "district":
            X_input.append(district_mapping.get(features_dict[feat], 0))
        else:
            X_input.append(float(features_dict[feat]))

    X_input = np.array([X_input])
    probs = tabular_model.predict_proba(X_input)[0]
    return probs

# ---------------------------
# Image Prediction
# ---------------------------
def predict_image(img_path):
    img = image.load_img(img_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    probs = image_model.predict(img_array)[0]
    return probs

# ---------------------------
# Routes
# ---------------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Collect inputs
        features = {
            "soil_type": request.form.get("soil_type"),
            "crop_type": request.form.get("crop_type"),
            "irrigation_type": request.form.get("irrigation_type"),
            "state": request.form.get("state"),
            "district": request.form.get("district"),
            "latitude": request.form.get("latitude", 0),
            "longitude": request.form.get("longitude", 0),
            "ndvi": request.form.get("ndvi", 0),
            "rainfall_mm": request.form.get("rainfall_mm", 0),
            "temperature_c": request.form.get("temperature_c", 0),
            "humidity_pct": request.form.get("humidity_pct", 0),
            "fertilizer_kg_ha": request.form.get("fertilizer_kg_ha", 0),
            "slope_deg": request.form.get("slope_deg", 0),
        }

        # Tabular prediction
        tab_probs = predict_tabular(features)

        # Image prediction
        if "soil_image" in request.files:
            soil_image = request.files["soil_image"]
            img_path = "uploaded_soil.jpg"
            soil_image.save(img_path)
            img_probs = predict_image(img_path)
            img_class_idx = np.argmax(img_probs)

            if classes[img_class_idx] == "Not Soil":
                final_probs = tab_probs
                message = "🟡 Uploaded image is NOT soil. Using tabular data only."
            else:
                # Weighted average instead of simple mean
                weight_tab = 0.5
                weight_img = 0.7
                final_probs = (weight_tab * tab_probs + weight_img * img_probs[:3])
                message = "✅ Combined tabular + image analysis."

        else:
            img_probs = [0, 0, 0, 1]
            final_probs = tab_probs
            message = "⚠️ No image uploaded. Using tabular data only."

        final_idx = np.argmax(final_probs)
        prediction = classes[final_idx]

        return jsonify({
            "prediction": prediction,
            "message": message,
            "tabular_probs": tab_probs.tolist(),
            "image_probs": img_probs.tolist()
        })

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)
