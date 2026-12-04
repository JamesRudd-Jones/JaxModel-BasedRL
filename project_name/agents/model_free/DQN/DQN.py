from typing import Any, NamedTuple

import flashbax as fbx
import jax
import jax.numpy as jnp
import jax.random as jrandom
import optax

from project_name import utils
from project_name.agents.model_free.DQN.network import QNetwork
from project_name.agents.model_free.model_free_base import ModelFreeBase


class DQNTrainState(NamedTuple):
    q_state: utils.TrainStateExt
    buffer_state: Any
    env_steps: jnp.ndarray


def epsilon_at(env_steps, start_e: float, end_e: float, duration: float):
    if duration <= 0:
        return jnp.asarray(end_e)

    fraction = jnp.clip(env_steps / duration, 0.0, 1.0)

    return start_e + fraction * (end_e - start_e)


class DQNAgent(ModelFreeBase):
    def __init__(self, env, env_params, config):
        super().__init__(env, env_params, config)
        agent_config = self.agent_config

        self.network = QNetwork(num_action_choices=self.num_action_choices,
                                hidden_size=agent_config.HIDDEN_SIZE,
                                dtype=self.network_dtype)
        self.tx = optax.adam(agent_config.LR)

        self.steps_per_update = config.NUM_ENVS * config.NUM_INNER_STEPS
        self.num_grad_steps = max(1, round(agent_config.REPLAY_RATIO * self.steps_per_update))

        total_decisions = config.TOTAL_TIMESTEPS // config.ACTION_REPEAT
        self.exploration_steps = agent_config.EXPLORATION_FRACTION * total_decisions

        capacity = max(min(agent_config.BUFFER_SIZE, total_decisions), self.steps_per_update,
                       agent_config.BATCH_SIZE)

        self.buffer = fbx.make_item_buffer(max_length=capacity,
                                           min_length=agent_config.BATCH_SIZE,
                                           sample_batch_size=agent_config.BATCH_SIZE,
                                           add_sequences=True,
                                           add_batches=True)

    def _example_item(self):
        return {"obs": jnp.zeros(self.obs_dim, dtype=self.network_dtype),
                "action": jnp.zeros((), dtype=jnp.int32),
                "reward": jnp.zeros((), dtype=self.network_dtype),
                "terminated": jnp.zeros((), dtype=bool),
                "next_obs": jnp.zeros(self.obs_dim, dtype=self.network_dtype),
                }

    def create_train_state(self, key):
        params = self.network.init(key, jnp.zeros((1, self.obs_dim), dtype=self.network_dtype))
        train_state = DQNTrainState(q_state=utils.TrainStateExt.create(apply_fn=self.network.apply,
                                                                       params=params,
                                                                       target_params=params,
                                                                       tx=self.tx),
                                    buffer_state=self.buffer.init(self._example_item()),
                                    env_steps=jnp.zeros((), dtype=jnp.int32))

        return train_state, self.init_memory(self.config.NUM_ENVS)

    def _env_action(self, action_N):
        return action_N[:, None].astype(self.action_space.dtype)

    def act(self, train_state, mem_state, obs_NO, key, deterministic=False):
        q_NC = train_state.q_state.apply_fn(train_state.q_state.params, obs_NO)
        greedy_N = q_NC.argmax(axis=-1)

        if deterministic:
            return mem_state, self._env_action(greedy_N)

        explore_key, random_key = jrandom.split(key)
        epsilon = epsilon_at(train_state.env_steps, self.agent_config.START_E, self.agent_config.END_E,
                             self.exploration_steps)
        random_N = jrandom.randint(random_key, greedy_N.shape, 0, self.num_action_choices)
        explore_N = jrandom.uniform(explore_key, greedy_N.shape) < epsilon

        return mem_state, self._env_action(jnp.where(explore_N, random_N, greedy_N))

    def _grad_step(self, train_state: DQNTrainState, key):
        q_state = train_state.q_state
        batch = self.buffer.sample(train_state.buffer_state, key).experience

        next_q_target_BC = q_state.apply_fn(q_state.target_params, batch["next_obs"])
        next_q_online_BC = q_state.apply_fn(q_state.params, batch["next_obs"]) if self.agent_config.DOUBLE_Q else None

        selector_BC = next_q_target_BC if next_q_online_BC is None else next_q_online_BC
        next_action_B = selector_BC.argmax(axis=-1)
        next_q_B = jnp.take_along_axis(next_q_target_BC, next_action_B[:, None], axis=-1).squeeze(-1)

        target_B = batch["reward"] + self.agent_config.GAMMA * (1.0 - batch["terminated"].astype(batch["reward"].dtype)) * next_q_B

        def _loss(params):
            q_BC = q_state.apply_fn(params, batch["obs"])
            q_B = jnp.take_along_axis(q_BC, batch["action"][:, None], axis=-1).squeeze(-1)
            return ((q_B - target_B) ** 2).mean(), q_B

        (loss, q_B), grads = jax.value_and_grad(_loss, has_aux=True)(q_state.params)
        q_state = q_state.apply_gradients(grads=grads)

        update_target = q_state.step % self.agent_config.TARGET_NETWORK_FREQ == 0
        new_target_params = utils.polyak_update(q_state.target_params, q_state.params, self.agent_config.TAU)
        q_state = q_state.replace(target_params=jax.tree.map(lambda new, old: jnp.where(update_target, new, old),
                                                             new_target_params, q_state.target_params))

        return train_state._replace(q_state=q_state), {"td_loss": loss, "q_mean": q_B.mean()}

    def update(self, train_state, mem_state, traj_batch_LN, key):
        items = {"obs": traj_batch_LN.obs,
                 "action": traj_batch_LN.action.reshape(traj_batch_LN.action.shape[:2]),
                 "reward": traj_batch_LN.reward,
                 "terminated": traj_batch_LN.terminated,
                 "next_obs": traj_batch_LN.next_obs,
                 }
        example = self._example_item()

        items = jax.tree.map(lambda x, ex: x.reshape((1, self.steps_per_update) + ex.shape).astype(ex.dtype),
                             items, example)
        train_state = train_state._replace(buffer_state=self.buffer.add(train_state.buffer_state, items),
                                           env_steps=train_state.env_steps + self.steps_per_update)

        def _train(train_state):
            return jax.lax.scan(self._grad_step, train_state, jrandom.split(key, self.num_grad_steps))

        def _skip(train_state):
            _, info_shape = jax.eval_shape(_train, train_state)
            return train_state, jax.tree.map(lambda x: jnp.full(x.shape, jnp.nan, x.dtype), info_shape)

        can_train = (self.buffer.can_sample(train_state.buffer_state)
                     & (train_state.env_steps >= self.agent_config.LEARNING_STARTS))
        train_state, info_G = jax.lax.cond(can_train, _train, _skip, train_state)

        info = {name: value.mean() for name, value in info_G.items()}
        info["epsilon"] = epsilon_at(train_state.env_steps, self.agent_config.START_E, self.agent_config.END_E,
                                     self.exploration_steps)

        return train_state, mem_state, info
