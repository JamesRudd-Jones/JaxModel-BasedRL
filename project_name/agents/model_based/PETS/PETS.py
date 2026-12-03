from typing import Any, NamedTuple

import flashbax as fbx
import jax
import jax.numpy as jnp
import jax.random as jrandom

from project_name.agents.model_based.dynamics_models import make_dynamics_model
from project_name.agents.model_based.model_based_base import ModelBasedBase
from project_name import planners, utils


class PETSTrainState(NamedTuple):
    model_state: Any
    buffer_state: Any
    env_steps: jnp.ndarray


class PETSAgent(ModelBasedBase):
    """
    PETS: plan through a learnt dynamics model, scoring imagined steps with the env's own reward_and_done_function.
    Doesn't work with partially observable envs!
    """

    def __init__(self, env, env_params, config):
        super().__init__(env, env_params, config)
        agent_config = self.agent_config

        self.model = make_dynamics_model(agent_config.DYNAMICS_MODEL, self.obs_dim, self.action_dim, agent_config,
                                         self.network_dtype, env, env_params)
        self.planner = planners.make_planner(agent_config, env, env_params, self.action_dim, self.action_space)
        self.num_particles = self.model.num_members * agent_config.PARTICLES_PER_MEMBER

        self.steps_per_update = config.NUM_ENVS * config.NUM_INNER_STEPS
        capacity = max(min(agent_config.BUFFER_SIZE, config.TOTAL_TIMESTEPS), self.steps_per_update,
                       agent_config.MODEL_BATCH_SIZE)
        self.buffer = fbx.make_item_buffer(max_length=capacity,
                                           min_length=agent_config.MODEL_BATCH_SIZE,
                                           sample_batch_size=agent_config.MODEL_BATCH_SIZE,
                                           add_sequences=True,
                                           add_batches=True)

    def _example_item(self):
        return {"obs": jnp.zeros(self.obs_dim, dtype=self.network_dtype),
                "action": jnp.zeros(self.action_dim, dtype=self.network_dtype),
                "delta_obs": jnp.zeros(self.obs_dim, dtype=self.network_dtype),
                "next_obs": jnp.zeros(self.obs_dim, dtype=self.network_dtype),
                }

    def create_train_state(self, key):
        train_state = PETSTrainState(model_state=self.model.init(key),
                                     buffer_state=self.buffer.init(self._example_item()),
                                     env_steps=jnp.zeros((), dtype=jnp.int32))

        return train_state, self.init_memory(self.config.NUM_ENVS)

    def init_memory(self, num_envs):
        return utils.MemoryState(hstate=jnp.zeros((num_envs, 1)), extras={"mean": self.planner.init_mean(num_envs)})

    def reset_memory(self, mem_state, done_N):
        return mem_state._replace(extras={"mean": self.planner.reset_mean(mem_state.extras["mean"], done_N)})

    def _returns(self, model_state, obs_O, actions_BSA, key):
        """
        Mean over particles of each sequence's imagined return, stopping at the env's termination
        """
        num_members = self.model.num_members
        per_member = self.agent_config.PARTICLES_PER_MEMBER
        num_sequences = actions_BSA.shape[0]
        batch = per_member * num_sequences

        def to_particles(x_BZ):
            return jnp.broadcast_to(x_BZ, (num_members, per_member) + x_BZ.shape).reshape(num_members, batch, -1)

        obs_UBO = jnp.broadcast_to(obs_O, (num_members, batch, self.obs_dim))

        def step(carry, inputs):
            obs_UBO, alive_UB, total_UB = carry
            candidate_action_BA, step_key = inputs
            action_UBA = to_particles(candidate_action_BA)

            nobs_UBO = self.model.sample_next_obs(model_state, obs_UBO, action_UBA, step_key)  # either kind of model

            def reward_and_done(action_A, obs_O, nobs_O):
                return self.env.reward_and_done_function(action_A,
                                                         self.env.get_state(obs_O, self.env_params),
                                                         self.env.get_state(nobs_O, self.env_params),
                                                         self.env_params)

            reward_UB, terminated_UB = jax.vmap(jax.vmap(reward_and_done))(action_UBA, obs_UBO, nobs_UBO)
            total_UB = total_UB + jnp.where(alive_UB, reward_UB, 0.0)

            return (nobs_UBO, alive_UB & ~terminated_UB, total_UB), None

        carry = (obs_UBO, jnp.ones((num_members, batch), dtype=bool), jnp.zeros((num_members, batch)))
        (_, _, total_UB), _ = jax.lax.scan(step, carry, (jnp.swapaxes(actions_BSA, 0, 1),
                                                          jrandom.split(key, self.agent_config.HORIZON)))
        returns_B = total_UB.reshape(num_members, per_member, num_sequences).mean(axis=(0, 1))

        return jnp.where(jnp.isfinite(returns_B), returns_B, -jnp.inf)  # a model exploding scores the worst

    def act(self, train_state, mem_state, obs_NO, key, deterministic=False):
        mean_NSA = mem_state.extras["mean"]

        def explore(_):
            actions_NA = jrandom.uniform(key, (obs_NO.shape[0], self.action_dim), minval=self.planner.low_A,
                                         maxval=self.planner.high_A)
            return actions_NA, mean_NSA

        def plan(_):
            def plan_one(obs_O, mean_SA, plan_key):
                action_A, mean_SA, _ = self.planner.plan(
                    lambda actions, k: self._returns(train_state.model_state, obs_O, actions, k), mean_SA, plan_key)
                return action_A, mean_SA

            return jax.vmap(plan_one)(obs_NO, mean_NSA, jrandom.split(key, obs_NO.shape[0]))

        warming_up = (train_state.env_steps < self.agent_config.LEARNING_STARTS) & (not deterministic)
        action_NA, mean_NSA = jax.lax.cond(warming_up, explore, plan, None)

        return mem_state._replace(extras={"mean": mean_NSA}), action_NA.astype(self.action_space.dtype)

    def update(self, train_state, mem_state, traj_batch_LN, key):
        items = {"obs": traj_batch_LN.obs,
                 "action": traj_batch_LN.action,
                 "delta_obs": traj_batch_LN.delta_obs,
                 "next_obs": traj_batch_LN.next_obs,
                 }
        items = jax.tree.map(lambda x, ex: x.reshape((1, self.steps_per_update) + ex.shape).astype(ex.dtype),
                             items, self._example_item())
        buffer_state = self.buffer.add(train_state.buffer_state, items)
        env_steps = train_state.env_steps + self.steps_per_update

        def fit(model_state):
            return self.model.fit(model_state, self.buffer, buffer_state, key)

        def skip(model_state):
            _, info_shape = jax.eval_shape(fit, model_state)
            return model_state, jax.tree.map(lambda x: jnp.full(x.shape, jnp.nan, x.dtype), info_shape)

        can_fit = self.buffer.can_sample(buffer_state) & (env_steps >= self.agent_config.LEARNING_STARTS)
        model_state, info = jax.lax.cond(can_fit, fit, skip, train_state.model_state)

        return PETSTrainState(model_state, buffer_state, env_steps), mem_state, info
