import importlib
from typing import Any, Mapping, NamedTuple

import bifurcagym
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp


FAMILIES = ("model_free", "model_based", "known_model")


class TrainStateExt(TrainState):
    target_params: Any


def polyak_update(target_params, online_params, tau: float):
    return jax.tree.map(lambda target, online: (1.0 - tau) * target + tau * online, target_params, online_params)


class MemoryState(NamedTuple):
    hstate: jnp.ndarray
    extras: Mapping[str, jnp.ndarray]


class Transition(NamedTuple):
    obs: jnp.ndarray
    action: jnp.ndarray
    reward: jnp.ndarray
    done: jnp.ndarray
    terminated: jnp.ndarray
    truncated: jnp.ndarray
    next_obs: jnp.ndarray
    delta_obs: jnp.ndarray
    mem_state: MemoryState


def import_agent(agent_type: str):
    """
    Finds agents/<family>/<ALG>/<ALG>.py in whichever family holds it, returns (family, <ALG>Agent, get_<ALG>_config)
    """
    found = []

    for family in FAMILIES:
        try:
            module = importlib.import_module(f"project_name.agents.{family}.{agent_type}.{agent_type}")

        except ModuleNotFoundError as error:
            if error.name is not None and error.name.startswith(f"project_name.agents.{family}.{agent_type}"):
                continue

            raise  # the agent exists but one of its own imports is missing

        config_module = importlib.import_module(f"project_name.agents.{family}.{agent_type}.{agent_type}Config")
        found.append((family, getattr(module, f"{agent_type}Agent"), getattr(config_module, f"get_{agent_type}_config")))

    if len(found) != 1:
        raise ValueError(f"Agent {agent_type!r} found in {len(found)} families, expected exactly one of {FAMILIES}")

    return found[0]
