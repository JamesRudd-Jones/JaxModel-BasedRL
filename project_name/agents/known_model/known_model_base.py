from typing import Any, Dict, Tuple

import chex

from project_name.agents.agent_base import AgentBase
from project_name.utils import MemoryState


class KnownModelBase(AgentBase):
    """
    Controllers given the true environment dynamics. Requires differentiable env for certain algorithms. Policy is
    implemented rather than act
    """
    family = "known_model"
    trains: bool = False  # True for SHAC/APG, so the run loop calls fit

    def act(self, train_state, mem_state, obs_NO, key, deterministic=False):
        raise TypeError(f"{type(self).__name__} is a known model agent, call policy with the true env state instead")

    def policy(self,
               train_state: Any,
               mem_state: MemoryState,
               obs_NO: chex.Array,
               env_state_N: Any,
               key: chex.PRNGKey,
               deterministic: bool = False,
               ) -> Tuple[MemoryState, chex.Array]:
        raise NotImplementedError

    def fit(self, train_state: Any, key: chex.PRNGKey) -> Tuple[Any, Dict[str, chex.Array]]:
        """
        Called once per update by the run loop, NUM_UPDATES times, before each evaluation block. No learning required
        for pure controllers so leave it as is and set no updates, but for SHAC/APG use this for their gradient steps
        """
        return train_state, {}
