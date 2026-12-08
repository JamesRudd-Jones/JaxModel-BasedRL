from project_name.agents.model_free.DDPG.DDPGConfig import get_DDPG_config
from project_name.agents.model_free.DDPG.DDPGConfig import get_DDPG_search_space


def get_TD3_config():
    config = get_DDPG_config()
    config.NUM_CRITICS = 2  # clipped double Q
    config.TARGET_NOISE = 0.2  # target policy smoothing
    config.POLICY_DELAY = 2  # delayed actor and target updates

    return config


def get_TD3_search_space(trial):
    return {**get_DDPG_search_space(trial),
            "TARGET_NOISE": trial.suggest_categorical("TARGET_NOISE", [0.1, 0.2, 0.3]),
            "POLICY_DELAY": trial.suggest_categorical("POLICY_DELAY", [1, 2, 3]),
            }
