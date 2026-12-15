from ml_collections import config_dict


def get_PILCO_config():
    config = config_dict.ConfigDict()
    config.ACTION_REPEAT = 1
    config.HORIZON = 40
    config.STEPS_PER_FIT = 40
    config.LEARNING_STARTS = 40

    config.NUM_GP_POINTS = 200
    config.GP_FIT_STEPS = 300
    config.GP_LR = 0.05
    config.GP_JITTER = 1e-6
    config.NETWORK_DTYPE = "float64"

    config.NUM_BASIS = 50
    config.POLICY_NOISE = 0.01
    config.POLICY_LR = 0.05
    config.POLICY_STEPS = 100
    config.POLICY_MAX_GRAD_NORM = 10.0
    config.NUM_RESTARTS = 1  # random policies optimised as well as the current one

    config.NUM_STARTS = 4
    config.START_STD = 0.01
    config.REWARD_SAMPLES = 128

    return config


def get_PILCO_search_space(trial):
    return {"ACTION_REPEAT": trial.suggest_categorical("ACTION_REPEAT", [1, 2, 4]),
            "HORIZON": trial.suggest_categorical("HORIZON", [10, 20, 30, 50]),
            "POLICY_LR": trial.suggest_float("POLICY_LR", 1e-2, 2e-1, log=True),
            "NUM_BASIS": trial.suggest_categorical("NUM_BASIS", [20, 50, 100]),
            }
