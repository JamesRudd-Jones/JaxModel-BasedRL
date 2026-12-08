from ml_collections import config_dict


def get_SHAC_config():
    """
    CRITIC=False is APG (Analytical PG), truncated backprop through time with no value bootstrap
    """
    config = config_dict.ConfigDict()
    config.ACTION_REPEAT = 1
    # short horizon in decisions, sets NUM_INNER_STEPS
    config.HORIZON = 32
    config.CRITIC = True
    config.ACTOR_LR = 1e-2
    config.CRITIC_LR = 1e-3
    config.FINAL_LR = 1e-5  # both decay linearly to this over NUM_UPDATES
    config.BETA1 = 0.7  # Adam, both optimisers
    config.BETA2 = 0.95
    config.GRAD_NORM = 1.0  # actor only
    config.GAMMA = 0.99
    config.LAMBDA = 0.95
    config.TARGET_CRITIC_ALPHA = 0.2  # target = alpha * target + (1 - alpha) * critic
    config.CRITIC_ITERATIONS = 16
    config.NUM_BATCH = 4  # critic minibatches per iteration

    config.INIT_LOG_STD = -1.0
    config.HIDDEN_SIZE = 64
    # the policy is inside the differentiated loop so requires great precision  # TODO what happens if env doesn't use x64 shall we stop the network being greater precision?
    # TODO I guess though then jax config is not on so will revert to x32 anyway
    config.NETWORK_DTYPE = "float64"

    return config


def get_SHAC_search_space(trial):
    return {"ACTION_REPEAT": trial.suggest_categorical("ACTION_REPEAT", [1, 2, 4]),
            "HORIZON": trial.suggest_categorical("HORIZON", [2, 4, 8, 16, 32, 64]),
            "GAMMA": trial.suggest_categorical("GAMMA", [0.9, 0.95, 0.98, 0.99, 0.995, 0.999]),
            "ACTOR_LR": trial.suggest_float("ACTOR_LR", 1e-4, 3e-2, log=True),
            "CRITIC_LR": trial.suggest_float("CRITIC_LR", 1e-4, 1e-2, log=True),
            "LAMBDA": trial.suggest_categorical("LAMBDA", [0.9, 0.95, 0.98]),
            "TARGET_CRITIC_ALPHA": trial.suggest_categorical("TARGET_CRITIC_ALPHA", [0.0, 0.2, 0.5, 0.9]),
            "GRAD_NORM": trial.suggest_categorical("GRAD_NORM", [0.3, 1.0, 10.0]),
            "HIDDEN_SIZE": trial.suggest_categorical("HIDDEN_SIZE", [64, 128, 256]),
            }
