import os

from ml_collections import config_dict


def get_config():
    config = config_dict.ConfigDict()
    config.SEED = 42

    config.ENV_NAME = "Pendulum-v0"
    config.CONT_STATE = True
    config.CONT_ACTION = True
    config.NORMALISED = True
    config.ENV_KWARGS = config_dict.ConfigDict()

    config.AGENT_TYPE = "RANDOM"
    config.AGENT_CONFIG = config_dict.ConfigDict()  # filled by main from get_<ALG>_config

    # Model-free loop: NUM_UPDATES updates, each after NUM_INNER_STEPS steps in each of NUM_ENVS envs, evaluated every
    # EVAL_FREQ updates (and at the start) on NUM_EVAL_EPISODES full episodes. An agent's ACTION_REPEAT makes each
    # inner step that many base env steps; TOTAL_TIMESTEPS and every reported step count are base env steps, while
    # agent internals (buffer sizes, LEARNING_STARTS, HORIZON) and episode lengths count decisions
    config.TOTAL_TIMESTEPS = 1_000_000
    config.ACTION_REPEAT = 1
    config.NUM_ENVS = 16
    config.NUM_INNER_STEPS = 128
    config.EVAL_FREQ = 50
    config.NUM_EVAL_EPISODES = 16
    config.DETERMINISTIC_EVAL = True

    config.LOG_FREQ = 10  # updates between printed lines, wandb gets every update

    config.WANDB = "disabled"
    # config.WANDB = "online"

    config.WANDB_ENTITY = "jamesr-j"
    config.WANDB_PROJECT = "BifurcaGym-Baselines"
    config.WANDB_GROUP = "default"

    config.RESULTS_DIR = os.environ.get("CHECKPOINT_DIR", "results")

    config.DISABLE_JIT = False
    # config.DISABLE_JIT = True

    return config


def derive(config):
    steps_per_update = config.NUM_ENVS * config.NUM_INNER_STEPS * config.ACTION_REPEAT
    num_updates = config.TOTAL_TIMESTEPS // steps_per_update

    if num_updates < 1:
        raise ValueError(f"TOTAL_TIMESTEPS={config.TOTAL_TIMESTEPS} is less than one update of {steps_per_update} steps")

    config.EVAL_FREQ = min(config.EVAL_FREQ, num_updates)
    config.NUM_EVALS = num_updates // config.EVAL_FREQ
    config.NUM_UPDATES = config.NUM_EVALS * config.EVAL_FREQ

    return config


"""
Suffixes
B - Batch size (replay buffer samples, minibatches, planner candidate sequences, model particles)
E - Number of Episodes
G - Number of gradient steps per update
L - Episode Length/steps per update/Actions Per Plan
S - Seq length if using trajectory buffer / Planning Horizon 
N - Number of Parallel Envs
O - Observation Dim
A - Action Dim
C - Action Choices (for discrete actions basically)
U - Ensemble num
I - Number of elites (for iCEM)
R - Number of iCEM iterations
V - Number of Evals
P - Plus (concatenation, eg OPA is obs plus action)
M - Minus
T - Times (flattened, eg obs_LTBO is L * B transitions of obs)
Z - Trailing dims that differ between the entries of a dict / pytree, eg a replay sample of obs and actions is batch_BZ 
"""
