import jax
import jax.numpy as jnp

from project_name.planners.icem import ICEMPlanner
from project_name.planners.icem import get_icem_config


def get_mppi_config():
    """
    Every sample weighted by exp(score / TEMPERATURE) with the std at INIT_STD and the weighted mean's first action.
    MPPI is a single iteration of white noise; ITERATIONS and NOISE_BETA can be raised to be similar to iCEM
    """
    config = get_icem_config()
    config.ITERATIONS = 1
    config.NOISE_BETA = 0.0
    config.TEMPERATURE = 1.0

    return config


def get_mppi_search_space(trial):
    return {"HORIZON": trial.suggest_categorical("HORIZON", [10, 20, 30, 50, 100]),
            "INIT_STD": trial.suggest_categorical("INIT_STD", [0.1, 0.25, 0.5, 1.0]),
            "TEMPERATURE": trial.suggest_float("TEMPERATURE", 0.03, 3.0, log=True),
            }


class MPPIPlanner(ICEMPlanner):

    def _refit(self, mean_SA, std_SA, candidates_BSA, returns_B, elites_ISA):
        config = self.config
        weights_B = jax.nn.softmax(returns_B / (config.TEMPERATURE * returns_B.std() + 1e-8))
        weighted_SA = jnp.einsum("b,bsa->sa", weights_B, candidates_BSA)

        return config.MOMENTUM * mean_SA + (1 - config.MOMENTUM) * weighted_SA, std_SA

    def _first_action(self, mean_SA, best_SA):
        return mean_SA[0]
