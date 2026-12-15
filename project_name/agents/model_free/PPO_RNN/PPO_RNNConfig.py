from project_name.agents.model_free.PPO.PPOConfig import get_PPO_config
from project_name.agents.model_free.PPO.PPOConfig import get_PPO_search_space


def get_PPO_RNN_config():
    config = get_PPO_config()
    config.UPDATE_EPOCHS = 4
    config.NUM_MINIBATCHES = 4
    config.GRU_SIZE = 64

    return config


def get_PPO_RNN_search_space(trial):
    return {**get_PPO_search_space(trial),
            "NUM_MINIBATCHES": trial.suggest_categorical("NUM_MINIBATCHES", [1, 2, 4]),
            "GRU_SIZE": trial.suggest_categorical("GRU_SIZE", [32, 64, 128]),
            }
