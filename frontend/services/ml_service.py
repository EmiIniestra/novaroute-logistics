from dataclasses import asdict

import pandas as pd

try:
    from backend.features.machine_learning import config, inference
    ML_ERROR = None
except Exception as error:
    config = None
    inference = None
    ML_ERROR = str(error)


def is_available():
    return inference is not None


def get_error():
    return ML_ERROR


def list_models():
    return inference.list_available_models()


def traffic_levels():
    return list(config.TRAFFIC_LEVELS)


def weather_types():
    return list(config.WEATHER_TYPES)


def predict_time(origin, destination, departure_hour, day_of_week,
                 traffic_level, weather, package_count, package_weight_kg, model_name):
    features = inference.build_delivery_features(
        origin=origin, destination=destination, departure_hour=departure_hour,
        day_of_week=day_of_week, traffic_level=traffic_level, weather=weather,
        package_count=package_count, package_weight_kg=package_weight_kg)
    result = inference.predict_time(features, model_name=model_name)
    return features, asdict(result)


def predict_all(features):
    results = inference.predict_all_models(features)
    return pd.DataFrame([
        {"modelo": name, "tiempo_estimado_min": r.predicted_time_min}
        for name, r in results.items()
    ])


def metrics_table():
    return inference.get_metrics_table()


def clustering_results():
    return inference.get_clustering_results()


def assign_cluster(journey):
    return asdict(inference.assign_journey_cluster(journey))