from ml_collections import config_dict


def get_ERSAC_config():
    config = config_dict.ConfigDict()
    config.ACTION_REPEAT = 1
    config.LR = 1e-3
    config.MAX_GRAD_NORM = 0.5
    config.GAMMA = 0.99
    config.TD_LAMBDA = 0.8
    config.VF_COEF = 1.0

    config.ROLLOUT_LENGTH = 16
    config.NUM_GRAD_STEPS = 4  # per update each on NUM_ENVS / NUM_GRAD_STEPS rollout sequences plus replay
    config.REPLAY_FRACTION = 0.75
    config.REPLAY_BUFFER_SIZE = 100_000
    config.PRIORITY_EXPONENT = 1.0  # prioritised by mean |TD error| of the sequence, 0 is uniform
    config.RHO_CLIP = 1.0  # V-trace clips
    config.C_CLIP = 1.0

    config.INIT_TAU = 0.02
    config.TAU_MIN = 0.005
    config.TAU_MAX = 10.0
    config.TAU_LR = 1e-3  # Adam on log tau

    config.NUM_ENSEMBLE = 10
    config.ENSEMBLE_HIDDEN_SIZE = 64
    config.ENSEMBLE_LR = 1e-3
    config.PRIOR_SCALE = 1.0
    config.REWARD_NOISE = 0.1  # std of the noise added to each head's reward targets
    config.UNCERTAINTY_SCALE = 1.0  # sigma = UNCERTAINTY_SCALE * std over the heads

    config.HIDDEN_SIZE = 64
    config.NETWORK_DTYPE = "float32"

    return config


def get_ERSAC_search_space(trial):
    return {"ACTION_REPEAT": trial.suggest_categorical("ACTION_REPEAT", [1, 2, 4]),
            "GAMMA": trial.suggest_categorical("GAMMA", [0.9, 0.95, 0.98, 0.99, 0.995, 0.999]),
            "LR": trial.suggest_float("LR", 1e-5, 1e-2, log=True),
            "TD_LAMBDA": trial.suggest_categorical("TD_LAMBDA", [0.6, 0.8, 0.9, 0.95]),
            "NUM_GRAD_STEPS": trial.suggest_categorical("NUM_GRAD_STEPS", [1, 2, 4, 8]),
            "REPLAY_FRACTION": trial.suggest_categorical("REPLAY_FRACTION", [0.0, 0.5, 0.75, 0.9]),
            "INIT_TAU": trial.suggest_float("INIT_TAU", 0.005, 1.0, log=True),
            "TAU_LR": trial.suggest_float("TAU_LR", 1e-4, 1e-1, log=True),
            "UNCERTAINTY_SCALE": trial.suggest_float("UNCERTAINTY_SCALE", 0.01, 10.0, log=True),
            "PRIOR_SCALE": trial.suggest_categorical("PRIOR_SCALE", [0.3, 1.0, 3.0]),
            "HIDDEN_SIZE": trial.suggest_categorical("HIDDEN_SIZE", [64, 128, 256]),
            }
