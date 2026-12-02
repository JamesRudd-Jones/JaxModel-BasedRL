from ml_collections import config_dict


def get_LQR_config():
    config = config_dict.ConfigDict()
    config.Q_SCALE = 1.0  # state cost, Q = Q_SCALE * I in normalised obs coordinates
    config.R_SCALE = 1.0  # action cost, R = R_SCALE * I in normalised action coordinates
    config.GATE_RADIUS = float("inf")  # OGY: control only within this normalised distance of the target, else zero

    return config


def get_LQR_search_space(trial):
    return {"R_SCALE": trial.suggest_float("R_SCALE", 1e-4, 1e2, log=True),
            "GATE_RADIUS": trial.suggest_categorical("GATE_RADIUS", [0.01, 0.03, 0.1, 0.3, float("inf")]),
            }
