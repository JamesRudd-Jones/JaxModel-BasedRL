from project_name.planners import get_planner_config
from project_name.planners import get_planner_search_space


def get_PETS_config():
    """
    The planner keys (PLANNER "icem" or "mppi", HORIZON, POPULATION...) are the same as the ORACLE agent's, so with the
    same planner the two differ only in the model
    """
    config = get_planner_config("icem")

    config.DYNAMICS_MODEL = "ProbabilisticEnsemble"
    config.NUM_MEMBERS = 5
    config.PARTICLES_PER_MEMBER = 4
    config.MODEL_HIDDEN_SIZE = 200
    config.MODEL_LR = 1e-3
    config.MODEL_WEIGHT_DECAY = 1e-5
    config.MODEL_BATCH_SIZE = 256
    config.FIT_STEPS = 500  # gradient steps per update, each on a fresh minibatch per member
    config.NETWORK_DTYPE = "float32"  # the planner is zero order, no gradients through model rollouts

    config.BUFFER_SIZE = 1_000_000  # capped at TOTAL_TIMESTEPS
    config.LEARNING_STARTS = 1_000  # env steps of uniform random actions before the first fit

    return config


def get_PETS_search_space(trial):
    return {**get_planner_search_space("icem", trial),
            "MODEL_LR": trial.suggest_float("MODEL_LR", 1e-4, 3e-3, log=True),
            "FIT_STEPS": trial.suggest_categorical("FIT_STEPS", [100, 300, 1000]),
            "MODEL_HIDDEN_SIZE": trial.suggest_categorical("MODEL_HIDDEN_SIZE", [64, 200, 400]),
            }
