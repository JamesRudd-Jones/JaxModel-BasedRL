from typing import Any, NamedTuple

import flashbax as fbx
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import jax.random as jrandom
import optax

from project_name.agents.model_free.model_free_base import ModelFreeBase
from project_name.agents.model_free.SAC.network import Actor
from project_name.agents.model_free.SAC.network import EnsembleCritic
from project_name import utils


class SACTrainState(NamedTuple):
    actor_state: TrainState
    critic_state: utils.TrainStateExt
    alpha_state: TrainState
    buffer_state: Any
    env_steps: jnp.ndarray


def squashed_sample(mean_BA, log_std_BA, key):
    """
    tanh(u) with u ~ N(mean, std) and its log prob after the change of variables,
    log pi(a) = log N(u) - sum log(1 - tanh(u)^2), using log(1 - tanh(u)^2) = 2 (log 2 - u - softplus(-2u))
    It stays finite even when tanh saturates
    """
    std_BA = jnp.exp(log_std_BA)
    u_BA = mean_BA + std_BA * jrandom.normal(key, mean_BA.shape, dtype=mean_BA.dtype)
    gaussian_log_prob_BA = -0.5 * ((u_BA - mean_BA) / std_BA) ** 2 - log_std_BA - 0.5 * jnp.log(2 * jnp.pi)
    log_det_jacobian_BA = 2.0 * (jnp.log(2.0) - u_BA - jax.nn.softplus(-2.0 * u_BA))

    return jnp.tanh(u_BA), (gaussian_log_prob_BA - log_det_jacobian_BA).sum(axis=-1)


def soft_q_target(reward_B, terminated_B, next_q_UB, next_log_prob_B, alpha, gamma: float):
    """
    y = r + gamma (1 - terminated) (min_U Q_target(s', a') - alpha log pi(a'|s')), a' ~ pi(s'). Truncated steps still
    bootstrap, s' is the real next obs from the autoreset wrapper, not the reset one
    """
    soft_value_B = next_q_UB.min(axis=0) - alpha * next_log_prob_B

    return reward_B + gamma * (1.0 - terminated_B.astype(reward_B.dtype)) * soft_value_B


class SACAgent(ModelFreeBase):
    def __init__(self, env, env_params, config):
        super().__init__(env, env_params, config)
        agent_config = self.agent_config

        self._build_networks()
        self.tx = optax.adam(agent_config.LR)

        low_A = jnp.broadcast_to(jnp.asarray(self.action_space.low, dtype=self.network_dtype), (self.action_dim,))
        high_A = jnp.broadcast_to(jnp.asarray(self.action_space.high, dtype=self.network_dtype), (self.action_dim,))

        self.action_scale = (high_A - low_A) / 2.0
        self.action_bias = (high_A + low_A) / 2.0

        self.steps_per_update = config.NUM_ENVS * config.NUM_INNER_STEPS
        self.num_grad_steps = max(1, round(agent_config.REPLAY_RATIO * self.steps_per_update))

        capacity = max(min(agent_config.BUFFER_SIZE, config.TOTAL_TIMESTEPS // config.ACTION_REPEAT),
                       self.steps_per_update,
                       agent_config.BATCH_SIZE)

        self.buffer = fbx.make_item_buffer(max_length=capacity,
                                           min_length=agent_config.BATCH_SIZE,
                                           sample_batch_size=agent_config.BATCH_SIZE,
                                           add_sequences=True,
                                           add_batches=True)

    def _build_networks(self):
        self.actor = Actor(action_dim=self.action_dim,
                           hidden_size=self.agent_config.HIDDEN_SIZE,
                           log_std_min=self.agent_config.LOG_STD_MIN,
                           log_std_max=self.agent_config.LOG_STD_MAX,
                           dtype=self.network_dtype)
        self.critic = EnsembleCritic(num_critics=self.agent_config.NUM_CRITICS,
                                     hidden_size=self.agent_config.HIDDEN_SIZE,
                                     dtype=self.network_dtype)
        self.target_entropy = -self.agent_config.TARGET_ENTROPY_SCALE * self.action_dim

    def _example_item(self):
        return {"obs": jnp.zeros(self.obs_dim, dtype=self.network_dtype),
                "action": jnp.zeros(self.action_dim, dtype=self.network_dtype),
                "reward": jnp.zeros((), dtype=self.network_dtype),
                "terminated": jnp.zeros((), dtype=bool),
                "next_obs": jnp.zeros(self.obs_dim, dtype=self.network_dtype),
                }

    def create_train_state(self, key):
        actor_key, critic_key = jrandom.split(key)
        obs_BO = jnp.zeros((1, self.obs_dim), dtype=self.network_dtype)
        action_BA = jnp.zeros((1, self.action_dim), dtype=self.network_dtype)

        critic_params = self.critic.init(critic_key, obs_BO, action_BA)
        log_alpha = jnp.log(jnp.asarray(self.agent_config.INIT_ALPHA, dtype=self.network_dtype))

        train_state = SACTrainState(actor_state=TrainState.create(apply_fn=self.actor.apply,
                                                                  params=self.actor.init(actor_key, obs_BO),
                                                                  tx=self.tx),
                                    critic_state=utils.TrainStateExt.create(apply_fn=self.critic.apply,
                                                                            params=critic_params,
                                                                            target_params=critic_params,
                                                                            tx=self.tx),
                                    alpha_state=TrainState.create(apply_fn=None,
                                                                  params={"log_alpha": log_alpha},
                                                                  tx=self.tx),
                                    buffer_state=self.buffer.init(self._example_item()),
                                    env_steps=jnp.zeros((), dtype=jnp.int32))

        return train_state, self.init_memory(self.config.NUM_ENVS)

    def _env_action(self, squashed_NA):
        return (squashed_NA * self.action_scale + self.action_bias).astype(self.action_space.dtype)

    def act(self, train_state, mem_state, obs_NO, key, deterministic=False):
        mean_NA, log_std_NA = train_state.actor_state.apply_fn(train_state.actor_state.params, obs_NO)

        if deterministic:
            return mem_state, self._env_action(jnp.tanh(mean_NA))

        policy_key, random_key = jrandom.split(key)
        squashed_NA, _ = squashed_sample(mean_NA, log_std_NA, policy_key)
        random_NA = jrandom.uniform(random_key, squashed_NA.shape, dtype=squashed_NA.dtype, minval=-1.0, maxval=1.0)
        squashed_NA = jnp.where(train_state.env_steps < self.agent_config.LEARNING_STARTS, random_NA, squashed_NA)

        return mem_state, self._env_action(squashed_NA)

    def _grad_step(self, train_state: SACTrainState, key):
        sample_key, next_key, actor_key = jrandom.split(key, 3)
        batch = self.buffer.sample(train_state.buffer_state, sample_key).experience
        alpha = jnp.exp(train_state.alpha_state.params["log_alpha"])

        actor_state, critic_state = train_state.actor_state, train_state.critic_state
        next_mean_BA, next_log_std_BA = actor_state.apply_fn(actor_state.params, batch["next_obs"])
        next_action_BA, next_log_prob_B = squashed_sample(next_mean_BA, next_log_std_BA, next_key)
        next_q_UB = critic_state.apply_fn(critic_state.target_params, batch["next_obs"], next_action_BA)
        target_B = soft_q_target(batch["reward"], batch["terminated"], next_q_UB, next_log_prob_B, alpha,
                                 self.agent_config.GAMMA)

        def _critic_loss(critic_params):
            q_UB = critic_state.apply_fn(critic_params, batch["obs"], batch["action"])

            return 0.5 * ((q_UB - target_B) ** 2).mean(axis=1).sum(), q_UB

        (critic_loss, q_UB), critic_grads = jax.value_and_grad(_critic_loss, has_aux=True)(critic_state.params)
        critic_state = critic_state.apply_gradients(grads=critic_grads)

        def _actor_loss(actor_params):
            mean_BA, log_std_BA = actor_state.apply_fn(actor_params, batch["obs"])
            action_BA, log_prob_B = squashed_sample(mean_BA, log_std_BA, actor_key)
            q_UB = critic_state.apply_fn(critic_state.params, batch["obs"], action_BA)

            return (alpha * log_prob_B - q_UB.min(axis=0)).mean(), log_prob_B

        (actor_loss, log_prob_B), actor_grads = jax.value_and_grad(_actor_loss, has_aux=True)(actor_state.params)
        actor_state = actor_state.apply_gradients(grads=actor_grads)

        # alpha towards the target entropy, J(alpha) = E[-log alpha (log pi + target entropy)]
        def _alpha_loss(alpha_params):
            return -(alpha_params["log_alpha"] * jax.lax.stop_gradient(log_prob_B + self.target_entropy)).mean()

        alpha_loss, alpha_grads = jax.value_and_grad(_alpha_loss)(train_state.alpha_state.params)
        alpha_state = train_state.alpha_state

        if self.agent_config.AUTOTUNE_ALPHA:
            alpha_state = alpha_state.apply_gradients(grads=alpha_grads)

        critic_state = critic_state.replace(target_params=utils.polyak_update(critic_state.target_params,
                                                                        critic_state.params,
                                                                        self.agent_config.TAU))
        train_state = train_state._replace(actor_state=actor_state, critic_state=critic_state, alpha_state=alpha_state)

        info = {"critic_loss": critic_loss,
                "actor_loss": actor_loss,
                "alpha_loss": alpha_loss,
                "alpha": alpha,
                "entropy": -log_prob_B.mean(),
                "q_mean": q_UB.mean(),
                }

        return train_state, info

    def update(self, train_state, mem_state, traj_batch_LN, key):
        items = {"obs": traj_batch_LN.obs,
                 "action": jnp.clip((traj_batch_LN.action - self.action_bias) / self.action_scale, -1.0, 1.0),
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

        return train_state, mem_state, {name: jnp.nanmean(value) for name, value in info_G.items()}
