import jax
import jax.numpy as jnp
import jax.random as jrandom

from project_name.agents.known_model.known_model_base import KnownModelBase
from project_name import planners, utils


class ORACLEAgent(KnownModelBase):
    """
    Used to separate planning difficulty from model error, can use any planner set by config.PLANNER
    """

    def __init__(self, env, env_params, config):
        super().__init__(env, env_params, config)
        self.planner = planners.make_planner(self.agent_config, env, env_params, self.action_dim, self.action_space)

    def create_train_state(self, key):
        return jnp.zeros(()), self.init_memory(self.config.NUM_ENVS)

    def init_memory(self, num_envs):
        return utils.MemoryState(hstate=jnp.zeros((num_envs, 1)), extras={"mean": self.planner.init_mean(num_envs)})

    def reset_memory(self, mem_state, done_N):
        return mem_state._replace(extras={"mean": self.planner.reset_mean(mem_state.extras["mean"], done_N)})

    def _returns(self, env_state, actions_BSA, key):
        step_keys = jrandom.split(key, self.agent_config.HORIZON)

        def rollout(actions_SA):
            def step(carry, inputs):
                state, alive, total = carry
                action_A, step_key = inputs
                _, _, state, reward, terminated, _ = self.env.step_env(action_A, state, self.env_params, step_key)

                return (state, alive & ~terminated, total + jnp.where(alive, reward, 0.0)), None

            (_, _, total), _ = jax.lax.scan(step, (env_state, jnp.array(True), jnp.zeros(())),
                                            (actions_SA, step_keys))
            return total

        return jax.vmap(rollout)(actions_BSA)

    def policy(self, train_state, mem_state, obs_NO, env_state_N, key, deterministic=False):
        def plan(env_state, mean_SA, plan_key):
            action_A, mean_SA, _ = self.planner.plan(lambda actions, k: self._returns(env_state, actions, k), mean_SA,
                                                     plan_key)

            return action_A, mean_SA

        action_NA, mean_NSA = jax.vmap(plan)(env_state_N, mem_state.extras["mean"], jrandom.split(key, obs_NO.shape[0]))

        return mem_state._replace(extras={"mean": mean_NSA}), action_NA.astype(self.action_space.dtype)
