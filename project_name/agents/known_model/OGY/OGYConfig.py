from project_name.agents.known_model.LQR.LQRConfig import get_LQR_config
from project_name.agents.known_model.LQR.LQRConfig import get_LQR_search_space


def get_OGY_config():
    config = get_LQR_config()
    config.OGY_RADIUS = 0.1  # normalised distance from the target within which OGY controls

    return config


def get_OGY_search_space(trial):
    return {**get_LQR_search_space(trial),
            "OGY_RADIUS": trial.suggest_categorical("OGY_RADIUS", [0.01, 0.03, 0.1, 0.3]),
            }
