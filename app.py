from flask import Flask, request, jsonify
from flask_cors import CORS

from model import train_model, predict
from services.seasonal_analysis import get_seasonal_data
from services.generation_calc import estimate_generation

app = Flask(__name__)
app.config['JSON_SORT_KEYS'] = False
CORS(app)

# Train the lightweight classification model and load the dataset once
# when the server process starts. All analytics services reuse this
# in‑memory data instead of re‑loading the CSV per request.
train_model()


@app.route('/')
def home():
    return "RenewOpt Backend Running Successfully"


def _parse_lat_lon(payload):
    """Shared validator for endpoints that require coordinates."""
    if not payload or 'latitude' not in payload or 'longitude' not in payload:
        raise ValueError('latitude and longitude required')

    lat = float(payload['latitude'])
    lon = float(payload['longitude'])

    if not (-90.0 <= lat <= 90.0) or not (-180.0 <= lon <= 180.0):
        raise ValueError('Invalid coordinates')

    return lat, lon


@app.route('/predict', methods=['POST'])
def predict_route():
    try:
        data = request.get_json()
        lat, lon = _parse_lat_lon(data)
        result = predict(lat, lon)
        return jsonify(result)

    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except (TypeError, KeyError):
        return jsonify({'error': 'Invalid input'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/seasonal-data', methods=['POST'])
def seasonal_data_route():
    """
    Return lightweight 365‑day seasonal solar and wind profiles
    for the site nearest to the requested coordinates.
    """
    try:
        data = request.get_json()
        lat, lon = _parse_lat_lon(data)
        result = get_seasonal_data(lat, lon)
        return jsonify(result)

    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except (TypeError, KeyError):
        return jsonify({'error': 'Invalid input'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/generation-estimate', methods=['POST'])
def generation_estimate_route():
    """
    Estimate annual solar and wind generation for configurable
    numbers of panels and turbines at a given location.
    """
    try:
        data = request.get_json()
        lat, lon = _parse_lat_lon(data)

        solar_panels = int(data.get('solar_panels', 0))
        wind_turbines = int(data.get('wind_turbines', 0))

        if solar_panels < 0 or wind_turbines < 0:
            return jsonify({'error': 'solar_panels and wind_turbines must be non‑negative'}), 400

        result = estimate_generation(lat, lon, solar_panels, wind_turbines)
        return jsonify(result)

    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except (TypeError, KeyError):
        return jsonify({'error': 'Invalid input'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == "__main__":
    print("Starting RenewOpt Backend...")
    app.run(host="127.0.0.1", port=5000, debug=True)