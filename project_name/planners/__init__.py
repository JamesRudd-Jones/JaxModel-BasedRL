from .icem import ICEMPlanner
from .icem import get_icem_config
from .icem import get_icem_search_space
from .mppi import MPPIPlanner
from .mppi import get_mppi_config
from .mppi import get_mppi_search_space


PLANNERS = {"icem": (ICEMPlanner, get_icem_config, get_icem_search_space),
            "mppi": (MPPIPlanner, get_mppi_config, get_mppi_search_space),
            }


def _lookup(name: str):
    if name not in PLANNERS:
        raise ValueError(f"Planner {name!r} is not one of {sorted(PLANNERS)}")

    return PLANNERS[name]


def get_planner_config(name: str = "icem"):
    config = _lookup(name)[1]()
    config.PLANNER = name

    return config


def get_planner_search_space(name: str, trial):
    return _lookup(name)[2](trial)


def make_planner(agent_config, env, env_params, action_dim: int, action_space):
    return _lookup(agent_config.PLANNER)[0](agent_config, env, env_params, action_dim, action_space)
