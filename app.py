from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load model, scaler, selector (adjust paths if needed)
model_path = r'dt_model.pkl'
scaler_path = r'scaler.pkl'
selector_path = r'selector.pkl'

with open(model_path, 'rb') as f:
    model = pickle.load(f)
with open(scaler_path, 'rb') as f:
    scaler = pickle.load(f)
with open(selector_path, 'rb') as f:
    selector = pickle.load(f)

# Features: Match exactly to preprocessing's selected_features & num_features
feature_order = ['BIKE_COST', 'OCC_HOUR', 'BIKE_TYPE', 'LOCATION_TYPE', 'PREMISES_TYPE', 'HOOD_158',
                 'DAYS_DELAY', 'OCC_MONTH_NUM', 'OCC_DAYOFWEEK', 'PRIMARY_OFFENCE', 'BIKE_COLOUR',
                 'DIVISION', 'BIKE_MAKE', 'BIKE_SPEED', 'NEIGHBOURHOOD_158']  # 15 selected
num_features = ['BIKE_COST', 'OCC_HOUR', 'REPORT_HOUR', 'BIKE_SPEED', 'HOOD_158', 'HOOD_140', 
                'DAYS_DELAY', 'OCC_MONTH_NUM', 'OCC_DAYOFWEEK']  # Numerics for scaling (subset of all)

# Ensure num_features intersect with feature_order (avoid KeyError)
num_features = [col for col in num_features if col in feature_order]
print(f"Active num_features: {num_features}")  # Debug: Print on startup

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json.get('features', {})  # Dict of features
        if not data:
            return jsonify({'error': 'No features provided'}), 400

        # Create input DF with all required features (fill missing with 0)
        input_data = {col: data.get(col, 0) for col in feature_order}  # Assume numeric/encoded input
        input_df = pd.DataFrame([input_data])

        # Scale only num features
        input_num = input_df[num_features].fillna(0)
        input_scaled = scaler.transform(input_num) if len(num_features) > 0 else np.array([[0] * len(num_features)])

        # Prepare full input: Scaled nums + encoded cats (assume input is already encoded)
        cat_features = [col for col in feature_order if col not in num_features]
        input_cat = input_df[cat_features].fillna(0).values.flatten()

        # Stack: nums first, then cats (match training order—adjust if cats were scaled differently)
        input_full = np.concatenate([input_scaled.flatten(), input_cat]).reshape(1, -1)

        # Select features
        input_selected = selector.transform(input_full)

        # Predict
        pred = model.predict(input_selected)[0]
        prob = model.predict_proba(input_selected)[0][1]

        return jsonify({
            'prediction': 'RECOVERED' if pred == 1 else 'STOLEN',
            'probability_recovered': float(prob)
        })
    except KeyError as e:
        return jsonify({'error': f'Missing feature: {e}'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5001, use_reloader=False)  # Port 5001; no reloader for Spyder