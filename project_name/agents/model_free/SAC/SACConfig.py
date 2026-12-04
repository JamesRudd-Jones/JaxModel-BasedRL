from ml_collections import config_dict


def get_SAC_config():
    config = config_dict.ConfigDict()
    config.ACTION_REPEAT = 1  # base env steps per decision, the agent's control rate
    config.LR = 3e-4  # actor, critics and alpha
    config.GAMMA = 0.99
    config.TAU = 0.005
    config.BATCH_SIZE = 256
    config.BUFFER_SIZE = 1_000_000  # capped at TOTAL_TIMESTEPS
    config.LEARNING_STARTS = 5_000  # decisions of uniform random actions before any gradient step
    config.REPLAY_RATIO = 1.0  # gradient steps per decision, so NUM_ENVS * NUM_INNER_STEPS * REPLAY_RATIO per update

    config.NUM_CRITICS = 2
    config.AUTOTUNE_ALPHA = True
    config.INIT_ALPHA = 1.0
    config.TARGET_ENTROPY_SCALE = 1.0  # target entropy = -TARGET_ENTROPY_SCALE * action dim

    config.LOG_STD_MIN = -20.0
    config.LOG_STD_MAX = 2.0

    config.HIDDEN_SIZE = 256
    config.NETWORK_DTYPE = "float32"

    return config


def get_SAC_search_space(trial):
    return {"ACTION_REPEAT": trial.suggest_categorical("ACTION_REPEAT", [1, 2, 4]),
            "GAMMA": trial.suggest_categorical("GAMMA", [0.9, 0.95, 0.98, 0.99, 0.995, 0.999]),
            "LR": trial.suggest_float("LR", 1e-5, 1e-2, log=True),
            "TAU": trial.suggest_categorical("TAU", [0.001, 0.005, 0.01, 0.02, 0.05]),
            "BATCH_SIZE": trial.suggest_categorical("BATCH_SIZE", [64, 128, 256, 512]),
            "LEARNING_STARTS": trial.suggest_categorical("LEARNING_STARTS", [0, 1_000, 5_000, 10_000]),
            "TARGET_ENTROPY_SCALE": trial.suggest_categorical("TARGET_ENTROPY_SCALE", [0.5, 1.0, 2.0]),
            "HIDDEN_SIZE": trial.suggest_categorical("HIDDEN_SIZE", [64, 256, 400]),
            }
