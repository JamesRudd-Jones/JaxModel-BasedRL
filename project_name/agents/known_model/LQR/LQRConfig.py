from ml_collections import config_dict


def get_LQR_config():
    config = config_dict.ConfigDict()
    config.Q_SCALE = 1.0  # state cost, Q = Q_SCALE * I in normalised obs coordinates
    config.R_SCALE = 1.0  # action cost, R = R_SCALE * I in normalised action coordinates

    return config


def get_LQR_search_space(trial):
    return {"R_SCALE": trial.suggest_float("R_SCALE", 1e-4, 1e2, log=True),
            }
