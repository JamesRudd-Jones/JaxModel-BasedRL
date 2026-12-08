from ml_collections import config_dict


def get_DDPG_config():
    config = config_dict.ConfigDict()
    config.ACTION_REPEAT = 1
    config.LR = 3e-4
    config.GAMMA = 0.99
    config.TAU = 0.005
    config.BATCH_SIZE = 256
    config.BUFFER_SIZE = 1_000_000
    config.LEARNING_STARTS = 5_000
    config.REPLAY_RATIO = 1.0  # gradient steps per decision, so NUM_ENVS * NUM_INNER_STEPS * REPLAY_RATIO per update
    config.EXPLORATION_NOISE = 0.1  # std of the Gaussian added to the actor's [-1, 1] action

    # for TD3
    config.NUM_CRITICS = 1
    config.TARGET_NOISE = 0.0
    config.NOISE_CLIP = 0.5
    config.POLICY_DELAY = 1

    config.HIDDEN_SIZE = 256
    config.NETWORK_DTYPE = "float32"

    return config


def get_DDPG_search_space(trial):
    return {"ACTION_REPEAT": trial.suggest_categorical("ACTION_REPEAT", [1, 2, 4]),
            "GAMMA": trial.suggest_categorical("GAMMA", [0.9, 0.95, 0.98, 0.99, 0.995, 0.999]),
            "LR": trial.suggest_float("LR", 1e-5, 1e-2, log=True),
            "TAU": trial.suggest_categorical("TAU", [0.001, 0.005, 0.01, 0.02, 0.05]),
            "BATCH_SIZE": trial.suggest_categorical("BATCH_SIZE", [64, 128, 256, 512]),
            "LEARNING_STARTS": trial.suggest_categorical("LEARNING_STARTS", [0, 1_000, 5_000, 10_000]),
            "EXPLORATION_NOISE": trial.suggest_categorical("EXPLORATION_NOISE", [0.05, 0.1, 0.2, 0.3]),
            "HIDDEN_SIZE": trial.suggest_categorical("HIDDEN_SIZE", [64, 256, 400]),
            }
