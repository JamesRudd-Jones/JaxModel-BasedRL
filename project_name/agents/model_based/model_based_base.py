from typing import Any, Dict, Tuple

import chex

from project_name.agents.agent_base import AgentBase
from project_name.utils import MemoryState
from project_name.utils import Transition


class ModelBasedBase(AgentBase):
    family = "model_based"

    def update(self,
               train_state: Any,
               mem_state: MemoryState,
               traj_batch_LN: Transition,
               key: chex.PRNGKey,
               ) -> Tuple[Any, MemoryState, Dict[str, chex.Array]]:
        raise NotImplementedError
