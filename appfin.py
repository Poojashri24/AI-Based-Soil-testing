from flask import Flask, request, jsonify, render_template
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from PIL import Image
import traceback

app = Flask(__name__)

# Load tabular model
with open("new_xgb_soil_model.pkl", "rb") as f:
    tabular_model = pickle.load(f)

# Load image model (INPUT SHAPE = 128x128x3)
image_model = load_model("soil_classifier_with_notsoil.h5")


# ------------------ IMAGE PREPROCESSOR (FINAL) ------------------

def preprocess_image(img):
    try:
        img = img.convert("RGB")
        img = img.resize((128, 128))  # <<< VERY IMPORTANT

        img = np.array(img, dtype="float32") / 255.0
        img = np.expand_dims(img, axis=0)   # Shape = (1,128,128,3)

        print("FINAL IMAGE SHAPE:", img.shape)
        return img

    except Exception as e:
        print("Image preprocess error:", e)
        raise e


# ------------------ UTILITY ------------------

def safe_float(x):
    try:
        return float(x)
    except:
        return x

def safe_list(arr):
    try:
        return [safe_float(v) for v in arr]
    except:
        return arr


# ------------------ RECOMMENDATION LOGIC ------------------

def recommend_crop(tab_probs):
    idx = int(np.argmax(tab_probs))
    return ["Paddy / Sugarcane / Banana",
            "Maize / Groundnut / Millet",
            "Castor / Cotton / Pulses"][idx]

def recommend_fertilizer(tab_probs):
    idx = int(np.argmax(tab_probs))
    return ["NPK Balanced Mix (Recommended)",
            "Nitrogen-rich fertilizer needed",
            "Organic manure & compost recommended"][idx]

def calculate_soil_score(tab_probs):
    good, moderate, poor = [safe_float(x) for x in tab_probs]
    score = good * 100 + moderate * 50 + poor * 10
    return round(float(score), 2)


# ------------------ PREDICTION ROUTE ------------------

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Categorical mappings
        soil_map = {"Clayey": 0, "Loamy": 1, "Sandy": 2}
        crop_map = {"Wheat": 0, "Rice": 1, "Maize": 2}
        irrigation_map = {"Drip": 0, "Flood": 1, "Sprinkler": 2}
        state_map = {"Tamil Nadu": 0, "Kerala": 1, "Karnataka": 2}
        district_map = {"Chennai": 0, "Coimbatore": 1, "Madurai": 2}

        c1 = soil_map.get(request.form.get("soil_type"), 0)
        c2 = crop_map.get(request.form.get("crop_type"), 0)
        c3 = irrigation_map.get(request.form.get("irrigation_type"), 0)
        c4 = state_map.get(request.form.get("state"), 0)
        c5 = district_map.get(request.form.get("district"), 0)

        numeric_features = [
            float(request.form.get("latitude") or 0),
            float(request.form.get("longitude") or 0),
            float(request.form.get("ndvi") or 0),
            float(request.form.get("rainfall_mm") or 0),
            float(request.form.get("temperature_c") or 0),
            float(request.form.get("humidity_pct") or 0),
            float(request.form.get("fertilizer_kg_ha") or 0),
            float(request.form.get("slope_deg") or 0)
        ]

        tabular_input = np.array([numeric_features + [c1, c2, c3, c4, c5]])
        tab_pred = tabular_model.predict_proba(tabular_input)[0]
        tab_probs = safe_list(tab_pred)

        # IMAGE PREDICTION
        img_probs = None
        final_label = "Tabular prediction only"

        if "soil_image" in request.files:
            file = request.files["soil_image"]
            if file:
                img = preprocess_image(Image.open(file))
                pred = image_model.predict(img)[0]
                img_probs = safe_list(pred)
                final_label = "Both tabular & image predictions computed"

        return jsonify({
            "prediction": final_label,
            "message": "Prediction computed successfully",
            "tabular_probabilities": tab_probs,
            "image_probabilities": img_probs,
            "recommended_crop": recommend_crop(tab_pred),
            "fertilizer_suggestion": recommend_fertilizer(tab_pred),
            "soil_health_score": calculate_soil_score(tab_pred)
        })

    except Exception as e:
        print("ERROR:", e)
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500


@app.route("/")
def home():
    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)
