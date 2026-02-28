from flask import Flask, request, jsonify
from flask_cors import CORS

from model import train_model, predict

app = Flask(__name__)
app.config['JSON_SORT_KEYS'] = False
CORS(app)

train_model()


@app.route('/predict', methods=['POST'])
def predict_route():
    try:
        data = request.get_json()
        if not data or 'latitude' not in data or 'longitude' not in data:
            return jsonify({'error': 'latitude and longitude required'}), 400
        lat = float(data['latitude'])
        lon = float(data['longitude'])
        if not (-90 <= lat <= 90) or not (-180 <= lon <= 180):
            return jsonify({'error': 'Invalid coordinates'}), 400
        result = predict(lat, lon)
        return jsonify(result)
    except (ValueError, TypeError):
        return jsonify({'error': 'Invalid input'}), 400
    except Exception:
        return jsonify({'error': 'Server error'}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
