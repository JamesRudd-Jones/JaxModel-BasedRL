from ml_collections import config_dict


def get_LQR_config():
    """
    OGY=True is OGY style chaos control: uses the same LQR law but only within OGY_RADIUS of the target, zero action
    otherwise; waits for the chaotic orbit to come close to solution attractor
    """
    config = config_dict.ConfigDict()
    config.OGY = False
    config.OGY_RADIUS = 0.1  # normalised distance from the target within which OGY controls
    config.Q_SCALE = 1.0  # state cost, Q = Q_SCALE * I in normalised obs coordinates
    config.R_SCALE = 1.0  # action cost, R = R_SCALE * I in normalised action coordinates

    return config


def get_LQR_search_space(trial):
    return {"OGY": trial.suggest_categorical("OGY", [False, True]),
            "OGY_RADIUS": trial.suggest_categorical("OGY_RADIUS", [0.01, 0.03, 0.1, 0.3]),
            "R_SCALE": trial.suggest_float("R_SCALE", 1e-4, 1e2, log=True),
            }
