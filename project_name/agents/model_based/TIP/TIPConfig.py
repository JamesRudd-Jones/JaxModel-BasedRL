from project_name.planners import get_planner_config
from project_name.planners import get_planner_search_space


def get_TIP_config():
    config = get_planner_config("icem")  # MPC on the posterior, for the optimal paths and for evaluation
    config.HORIZON = 20
    config.POPULATION = 25
    config.POP_DECAY = 1.0
    config.ELITES = 3
    config.ITERATIONS = 3

    config.EIG_HORIZON = 15  # of the plan that is searched for information
    config.NUM_PATHS = 15  # optimal paths, each on its own function drawn from the posterior
    config.PATH_LENGTH = 200  # capped at the episode length
    config.ACTIONS_PER_PLAN = 6  # in the optimal paths, 1 when acting
    config.NUM_FUNCTIONS = 15  # posterior samples

    config.DYNAMICS_MODEL = "GaussianProcess"
    config.NUM_GP_POINTS = 300
    config.GP_FIT_STEPS = 50  # per env step
    config.GP_LR = 0.05
    config.GP_JITTER = 1e-6
    config.GP_FEATURES = 500
    config.PARTICLES_PER_MEMBER = 1
    config.MODEL_BATCH_SIZE = 1
    config.NETWORK_DTYPE = "float64"

    config.BUFFER_SIZE = 10_000
    config.LEARNING_STARTS = 10  # env steps of uniform random actions before the first fit

    return config


def get_TIP_search_space(trial):
    return {**get_planner_search_space("icem", trial),
            "EIG_HORIZON": trial.suggest_categorical("EIG_HORIZON", [5, 10, 15, 25]),
            }
