from project_name.planners import get_planner_config
from project_name.planners import get_planner_search_space


def get_ORACLE_config():
    """
    iCEM / MPPI: PLANNER="icem" (default) or "mppi"
    """
    return get_planner_config("icem")


def get_ORACLE_search_space(trial):
    return get_planner_search_space("icem", trial)
