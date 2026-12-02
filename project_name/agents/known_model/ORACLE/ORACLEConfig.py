from project_name.planners import get_planner_config
from project_name.planners import get_planner_search_space


def get_ORACLE_config():
    """
    icem with WEIGHTING="softmax" for MPPI
    """
    return get_planner_config("icem")


def get_ORACLE_search_space(trial):
    return get_planner_search_space("icem", trial)
