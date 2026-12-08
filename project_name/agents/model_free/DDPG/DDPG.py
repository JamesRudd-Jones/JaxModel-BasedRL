from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import jax.random as jrandom

from project_name.agents.model_free.DDPG.network import DeterministicActor
from project_name.agents.model_free.SAC.network import EnsembleCritic
from project_name.agents.model_free.SAC.SAC import SACAgent
from project_name import utils


class DDPGTrainState(NamedTuple):
    actor_state: utils.TrainStateExt
    critic_state: utils.TrainStateExt
    buffer_state: Any
    env_steps: jnp.ndarray
    grad_steps: jnp.ndarray


def td_target(reward_B, terminated_B, next_q_UB, gamma: float):
    return reward_B + gamma * (1.0 - terminated_B.astype(reward_B.dtype)) * next_q_UB.min(axis=0)


class DDPGAgent(SACAgent):
    def _build_networks(self):
        self.actor = DeterministicActor(action_dim=self.action_dim,
                                        hidden_size=self.agent_config.HIDDEN_SIZE,
                                        dtype=self.network_dtype)
        self.critic = EnsembleCritic(num_critics=self.agent_config.NUM_CRITICS,
                                     hidden_size=self.agent_config.HIDDEN_SIZE,
                                     dtype=self.network_dtype)

    def create_train_state(self, key):
        actor_key, critic_key = jrandom.split(key)
        obs_BO = jnp.zeros((1, self.obs_dim), dtype=self.network_dtype)
        action_BA = jnp.zeros((1, self.action_dim), dtype=self.network_dtype)

        actor_params = self.actor.init(actor_key, obs_BO)
        critic_params = self.critic.init(critic_key, obs_BO, action_BA)

        train_state = DDPGTrainState(actor_state=utils.TrainStateExt.create(apply_fn=self.actor.apply,
                                                                            params=actor_params,
                                                                            target_params=actor_params,
                                                                            tx=self.tx),
                                     critic_state=utils.TrainStateExt.create(apply_fn=self.critic.apply,
                                                                             params=critic_params,
                                                                             target_params=critic_params,
                                                                             tx=self.tx),
                                     buffer_state=self.buffer.init(self._example_item()),
                                     env_steps=jnp.zeros((), dtype=jnp.int32),
                                     grad_steps=jnp.zeros((), dtype=jnp.int32))

        return train_state, self.init_memory(self.config.NUM_ENVS)

    def act(self, train_state, mem_state, obs_NO, key, deterministic=False):
        action_NA = train_state.actor_state.apply_fn(train_state.actor_state.params, obs_NO)

        if deterministic:
            return mem_state, self._env_action(action_NA)

        noise_key, random_key = jrandom.split(key)
        noise_NA = self.agent_config.EXPLORATION_NOISE * jrandom.normal(noise_key, action_NA.shape, action_NA.dtype)
        action_NA = jnp.clip(action_NA + noise_NA, -1.0, 1.0)
        random_NA = jrandom.uniform(random_key, action_NA.shape, dtype=action_NA.dtype, minval=-1.0, maxval=1.0)
        action_NA = jnp.where(train_state.env_steps < self.agent_config.LEARNING_STARTS, random_NA, action_NA)

        return mem_state, self._env_action(action_NA)

    def _grad_step(self, train_state: DDPGTrainState, key):
        sample_key, noise_key = jrandom.split(key)
        batch = self.buffer.sample(train_state.buffer_state, sample_key).experience

        actor_state, critic_state = train_state.actor_state, train_state.critic_state
        next_action_BA = actor_state.apply_fn(actor_state.target_params, batch["next_obs"])
        noise_BA = jnp.clip(self.agent_config.TARGET_NOISE * jrandom.normal(noise_key, next_action_BA.shape,
                                                                       next_action_BA.dtype),
                            -self.agent_config.NOISE_CLIP,
                            self.agent_config.NOISE_CLIP)
        next_action_BA = jnp.clip(next_action_BA + noise_BA, -1.0, 1.0)
        next_q_UB = critic_state.apply_fn(critic_state.target_params, batch["next_obs"], next_action_BA)
        target_B = td_target(batch["reward"], batch["terminated"], next_q_UB, self.agent_config.GAMMA)

        def _critic_loss(critic_params):
            q_UB = critic_state.apply_fn(critic_params, batch["obs"], batch["action"])

            return 0.5 * ((q_UB - target_B) ** 2).mean(axis=1).sum(), q_UB

        (critic_loss, q_UB), critic_grads = jax.value_and_grad(_critic_loss, has_aux=True)(critic_state.params)
        critic_state = critic_state.apply_gradients(grads=critic_grads)

        def _delayed(actor_state, critic_state):
            def _actor_loss(actor_params):
                action_BA = actor_state.apply_fn(actor_params, batch["obs"])

                return -critic_state.apply_fn(critic_state.params, batch["obs"], action_BA)[0].mean()

            actor_loss, actor_grads = jax.value_and_grad(_actor_loss)(actor_state.params)
            actor_state = actor_state.apply_gradients(grads=actor_grads)
            actor_state = actor_state.replace(target_params=utils.polyak_update(actor_state.target_params,
                                                                                actor_state.params,
                                                                                self.agent_config.TAU))
            critic_state = critic_state.replace(target_params=utils.polyak_update(critic_state.target_params,
                                                                                  critic_state.params,
                                                                                  self.agent_config.TAU))

            return actor_state, critic_state, actor_loss

        def _wait(actor_state, critic_state):
            return actor_state, critic_state, jnp.full((), jnp.nan, dtype=critic_loss.dtype)

        actor_state, critic_state, actor_loss = jax.lax.cond(train_state.grad_steps % self.agent_config.POLICY_DELAY == 0,
                                                             _delayed,
                                                             _wait,
                                                             actor_state,
                                                             critic_state)
        train_state = train_state._replace(actor_state=actor_state,
                                           critic_state=critic_state,
                                           grad_steps=train_state.grad_steps + 1)

        info = {"critic_loss": critic_loss,
                "actor_loss": actor_loss,
                "q_mean": q_UB.mean(),
                }

        return train_state, info
