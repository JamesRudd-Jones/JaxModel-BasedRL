from ml_collections import config_dict


def get_DQN_config():
    config = config_dict.ConfigDict()
    config.ACTION_REPEAT = 1  # base env steps per decision, the agent's control rate
    config.LR = 2.5e-4
    config.GAMMA = 0.99
    config.BATCH_SIZE = 128
    config.BUFFER_SIZE = 10_000
    config.LEARNING_STARTS = 10_000  # decisions before any gradient step
    config.REPLAY_RATIO = 0.1  # gradient steps per decision
    config.TARGET_NETWORK_FREQ = 500  # gradient steps between target updates
    config.TAU = 1.0  # 1 is a hard copy, below 1 a Polyak average at each target update
    config.DOUBLE_Q = False

    config.START_E = 1.0
    config.END_E = 0.05
    config.EXPLORATION_FRACTION = 0.5  # of TOTAL_TIMESTEPS over which epsilon falls linearly from START_E to END_E

    config.HIDDEN_SIZE = 128
    config.NETWORK_DTYPE = "float32"

    return config


def get_DQN_search_space(trial):
    return {"ACTION_REPEAT": trial.suggest_categorical("ACTION_REPEAT", [1, 2, 4]),
            "GAMMA": trial.suggest_categorical("GAMMA", [0.9, 0.95, 0.98, 0.99, 0.995, 0.999]),
            "LR": trial.suggest_float("LR", 1e-5, 1e-2, log=True),
            "BATCH_SIZE": trial.suggest_categorical("BATCH_SIZE", [32, 64, 128, 256]),
            "BUFFER_SIZE": trial.suggest_categorical("BUFFER_SIZE", [10_000, 50_000, 100_000, 1_000_000]),
            "LEARNING_STARTS": trial.suggest_categorical("LEARNING_STARTS", [0, 1_000, 5_000, 10_000]),
            "REPLAY_RATIO": trial.suggest_categorical("REPLAY_RATIO", [0.0625, 0.125, 0.25, 0.5, 1.0]),
            "TARGET_NETWORK_FREQ": trial.suggest_categorical("TARGET_NETWORK_FREQ", [1, 100, 500, 1_000, 5_000]),
            "EXPLORATION_FRACTION": trial.suggest_float("EXPLORATION_FRACTION", 0.0, 0.5),
            "END_E": trial.suggest_float("END_E", 0.0, 0.2),
            "HIDDEN_SIZE": trial.suggest_categorical("HIDDEN_SIZE", [64, 128, 256]),
            }
