from typing import Any, Dict, Tuple

import chex

from project_name.agents.agent_base import AgentBase


class ModelBasedBase(AgentBase):
    family = "model_based"

    def update(self, train_state: Any, data: Any, key: chex.PRNGKey) -> Tuple[Any, Dict[str, chex.Array]]:
        """
        Fits the dynamics model to all data so far, returns (train_state, info)"
        """
        raise NotImplementedError
