import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from services.scoring import compute_score_breakdown, build_score_reason

DF = None
MODEL = None
AVG_IRRADIANCE = None
AVG_TEMP = None
AVG_HUMIDITY = None
AVG_WIND = None
STD_IRRADIANCE = None
STD_WIND = None


def load_dataset():
    global DF, AVG_IRRADIANCE, AVG_TEMP, AVG_HUMIDITY, AVG_WIND, STD_IRRADIANCE, STD_WIND
    import os
    path = os.path.join(os.path.dirname(__file__), 'dataset.csv')
    DF = pd.read_csv(path)
    AVG_IRRADIANCE = DF['irradiance'].mean()
    AVG_TEMP = DF['temperature'].mean()
    AVG_HUMIDITY = DF['humidity'].mean()
    AVG_WIND = DF['wind_speed'].mean()
    STD_IRRADIANCE = DF['irradiance'].std()
    STD_WIND = DF['wind_speed'].std()
    return DF


def train_model():
    global MODEL, DF
    df = load_dataset()
    X = df[['irradiance', 'wind_speed', 'stability', 'temperature', 'humidity']].values
    y = np.where(df['irradiance'] > df['wind_speed'] * 1.2, 'Solar',
                 np.where(df['wind_speed'] > df['irradiance'] * 0.3 + 4, 'Wind', 'Hybrid'))
    MODEL = RandomForestClassifier(n_estimators=50, random_state=42, max_depth=8)
    MODEL.fit(X, y)
    return MODEL


def get_nearest_data(lat, lon):
    global DF
    distances = np.sqrt((DF['latitude'] - lat) ** 2 + (DF['longitude'] - lon) ** 2)
    idx = distances.idxmin()
    return DF.loc[idx]


def get_nearest_index(lat, lon):
    """
    Return the index of the dataset row closest to the given coordinates.

    This is used by analytics services (e.g. seasonal profiles) that need a
    stable key into pre‑computed caches instead of just the raw row values.
    """
    global DF
    distances = np.sqrt((DF['latitude'] - lat) ** 2 + (DF['longitude'] - lon) ** 2)
    return int(distances.idxmin())


def predict(lat, lon):
    global MODEL, DF
    row = get_nearest_data(lat, lon)
    irr = row['irradiance']
    temp = row['temperature']
    hum = row['humidity']
    wind = row['wind_speed']
    stab = row['stability']
    X = np.array([[irr, wind, stab, temp, hum]])
    recommendation = MODEL.predict(X)[0]
    solar_score = irr * 10 * 0.5 + (30 - abs(temp - 25)) / 30 * 30 * 0.3 + stab * 20 * 0.2
    wind_score = wind * 10 * 0.7 + stab * 30 * 0.3
    hybrid_score = (solar_score + wind_score) / 2
    A = np.pi * (50 / 2) ** 2
    annual_wind = 0.5 * 1.225 * A * (wind ** 3) * 0.4 * 24 * 365 / 1000
    annual_solar = irr * 1000 * 0.18 * 365

    solar_score_clamped = round(min(100, max(0, solar_score)), 1)
    wind_score_clamped = round(min(100, max(0, wind_score)), 1)
    hybrid_score_clamped = round(min(100, max(0, hybrid_score)), 1)

    breakdown = compute_score_breakdown(
        irradiance=float(irr),
        wind_speed=float(wind),
        stability=float(stab),
        temperature=float(temp),
        humidity=float(hum),
        avg_irradiance=float(AVG_IRRADIANCE),
        avg_wind_speed=float(AVG_WIND),
        std_irradiance=float(STD_IRRADIANCE),
        std_wind_speed=float(STD_WIND),
    )

    score_reason = build_score_reason(
        recommendation=str(recommendation),
        irradiance=float(irr),
        wind_speed=float(wind),
        stability=float(stab),
        temperature=float(temp),
        humidity=float(hum),
    )

    return {
        'solar_score': solar_score_clamped,
        'wind_score': wind_score_clamped,
        'hybrid_score': hybrid_score_clamped,
        'annual_solar_kwh': round(float(annual_solar), 1),
        'annual_wind_kwh': round(float(annual_wind), 1),
        'recommendation': recommendation,
        'score_breakdown': breakdown,
        'score_reason': score_reason,
    }
