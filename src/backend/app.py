import os
import joblib
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# Load Model Pipeline
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
model_path = os.path.join(base_dir, 'outputs', 'spam_classifier_pipeline.pkl')
frontend_dir = os.path.join(base_dir, 'src', 'frontend')

app = Flask(__name__, static_folder=frontend_dir)
CORS(app)

pipeline = None
try:
    if os.path.exists(model_path):
        pipeline = joblib.load(model_path)
        print("Model loaded successfully.")
    else:
        print(f"Warning: Model not found at {model_path}. Train the model first.")
except Exception as e:
    print(f"Error loading model: {e}")

@app.route('/')
def serve_index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/<path:path>')
def serve_static(path):
    if os.path.exists(os.path.join(app.static_folder, path)):
        return send_from_directory(app.static_folder, path)
    return serve_index()

@app.route('/api/predict', methods=['POST'])
def predict():
    if not pipeline:
        return jsonify({"error": "Model not loaded on the server"}), 500
        
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({"error": "No text provided"}), 400
        
    text = data['text']
    
    try:
        prediction = pipeline.predict([text])[0]
        result = "Spam" if prediction == 1 else "Not Spam"
        
        # We can also return probabilities if we want
        probabilities = pipeline.predict_proba([text])[0]
        spam_prob = probabilities[1] * 100
        safe_prob = probabilities[0] * 100
        
        return jsonify({
            "prediction": result,
            "spam_probability": f"{spam_prob:.2f}%",
            "safe_probability": f"{safe_prob:.2f}%"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
