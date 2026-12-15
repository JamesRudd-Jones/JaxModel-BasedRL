from .dynamics_model_base import DynamicsModelBase
from .dynamics_model_base import obs_ops
from .gaussian_process import GaussianProcess
from .probabilistic_ensemble import ProbabilisticEnsemble


DYNAMICS_MODELS = {"GaussianProcess": GaussianProcess,
                   "ProbabilisticEnsemble": ProbabilisticEnsemble,
                   }


def make_dynamics_model(name: str, obs_dim: int, action_dim: int, model_config, dtype, env=None, env_params=None):
    apply_delta, obs_difference = obs_ops(env, env_params) if env is not None else (None, None)

    return DYNAMICS_MODELS[name](obs_dim, action_dim, model_config, dtype, apply_delta, obs_difference)
