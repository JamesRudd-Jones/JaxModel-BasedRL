from ml_collections import config_dict


def get_PPO_config():
    config = config_dict.ConfigDict()
    config.ACTION_REPEAT = 1
    config.LR = 2.5e-4
    config.ANNEAL_LR = True
    config.ADAM_EPS = 1e-5
    config.MAX_GRAD_NORM = 0.5

    config.GAMMA = 0.99
    config.GAE_LAMBDA = 0.95
    config.UPDATE_EPOCHS = 10
    config.NUM_MINIBATCHES = 32
    config.CLIP_EPS = 0.2
    config.CLIP_VALUE = True
    config.NORMALISE_ADVANTAGES = True
    config.VF_COEF = 0.5
    config.ENT_COEF = 0.01

    config.NORMALISE_REWARDS = True  # divide by the running std of the discounted return
    config.REWARD_CLIP = 10.0

    config.HIDDEN_SIZE = 64
    config.ACTIVATION = "tanh"
    config.NETWORK_DTYPE = "float32"

    return config


def get_PPO_search_space(trial):
    return {"ACTION_REPEAT": trial.suggest_categorical("ACTION_REPEAT", [1, 2, 4]),
            "GAMMA": trial.suggest_categorical("GAMMA", [0.9, 0.95, 0.98, 0.99, 0.995, 0.999]),
            "LR": trial.suggest_float("LR", 1e-5, 1e-2, log=True),
            "MAX_GRAD_NORM": trial.suggest_categorical("MAX_GRAD_NORM", [0.3, 0.5, 1.0, 2.0, 5.0]),
            "GAE_LAMBDA": trial.suggest_categorical("GAE_LAMBDA", [0.8, 0.9, 0.95, 0.98, 0.99]),
            "UPDATE_EPOCHS": trial.suggest_categorical("UPDATE_EPOCHS", [1, 4, 10, 20]),
            "NUM_MINIBATCHES": trial.suggest_categorical("NUM_MINIBATCHES", [4, 8, 16, 32]),
            "CLIP_EPS": trial.suggest_categorical("CLIP_EPS", [0.1, 0.2, 0.3]),
            "VF_COEF": trial.suggest_float("VF_COEF", 0.1, 1.0),
            "ENT_COEF": trial.suggest_float("ENT_COEF", 1e-8, 0.1, log=True),
            "HIDDEN_SIZE": trial.suggest_categorical("HIDDEN_SIZE", [64, 128, 256]),
            "ACTIVATION": trial.suggest_categorical("ACTIVATION", ["tanh", "relu"]),
            }
