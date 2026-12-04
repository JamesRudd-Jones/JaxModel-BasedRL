from typing import NamedTuple

from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import jax.random as jrandom
import optax

from project_name.agents.model_free.model_free_base import ModelFreeBase
from project_name.agents.model_free.PPO.network import ActorCritic
from project_name import utils


class RunningStats(NamedTuple):
    mean: jnp.ndarray
    var: jnp.ndarray
    count: jnp.ndarray


class PPOTrainState(TrainState):
    return_N: jnp.ndarray
    reward_stats: RunningStats


def calculate_gae(reward_LN, value_LN, next_value_LN, terminated_LN, done_LN, gamma: float, gae_lambda: float):
    dtype = value_LN.dtype
    delta_LN = reward_LN + gamma * next_value_LN * (1.0 - terminated_LN.astype(dtype)) - value_LN

    def _step(gae_N, inputs):
        delta_N, done_N = inputs
        gae_N = delta_N + gamma * gae_lambda * (1.0 - done_N) * gae_N

        return gae_N, gae_N

    _, advantages_LN = jax.lax.scan(_step, jnp.zeros_like(delta_LN[0]), (delta_LN, done_LN.astype(dtype)), reverse=True)

    return advantages_LN, advantages_LN + value_LN


def update_running_stats(stats: RunningStats, batch_N) -> RunningStats:
    batch_mean = batch_N.mean()
    batch_var  = batch_N.var()
    batch_count = batch_N.shape[0]

    delta = batch_mean - stats.mean
    total = stats.count + batch_count
    m2 = stats.var * stats.count + batch_var * batch_count + delta ** 2 * stats.count * batch_count / total

    return RunningStats(mean=stats.mean + delta * batch_count / total, var=m2 / total, count=total)


def scale_rewards(reward_LN, done_LN, return_N, stats: RunningStats, gamma: float, clip: float):
    def _step(carry, inputs):
        return_N, stats = carry
        reward_N, done_N = inputs

        return_N = return_N * gamma + reward_N

        stats = update_running_stats(stats, return_N)
        scaled_N = jnp.clip(reward_N / jnp.sqrt(stats.var + 1e-8), -clip, clip)

        return (jnp.where(done_N, 0.0, return_N), stats), scaled_N

    (return_N, stats), scaled_LN = jax.lax.scan(_step, (return_N, stats), (reward_LN, done_LN))

    return scaled_LN, return_N, stats


class PPOAgent(ModelFreeBase):
    def __init__(self, env, env_params, config):
        super().__init__(env, env_params, config)
        agent_config = self.agent_config

        self.network = ActorCritic(action_dim=self.num_action_choices if self.discrete_action else self.action_dim,
                                   discrete=self.discrete_action,
                                   hidden_size=agent_config.HIDDEN_SIZE,
                                   activation=agent_config.ACTIVATION,
                                   dtype=self.network_dtype)

        self.batch_size = config.NUM_ENVS * config.NUM_INNER_STEPS

        if self.batch_size % agent_config.NUM_MINIBATCHES != 0:
            raise ValueError(f"NUM_ENVS * NUM_INNER_STEPS = {self.batch_size} does not split into "
                             f"{agent_config.NUM_MINIBATCHES} minibatches")

        self.minibatch_size = self.batch_size // agent_config.NUM_MINIBATCHES

        if agent_config.ANNEAL_LR:
            num_steps = config.NUM_UPDATES * agent_config.UPDATE_EPOCHS * agent_config.NUM_MINIBATCHES
            learning_rate = optax.linear_schedule(agent_config.LR, 0.0, num_steps)

        else:
            learning_rate = agent_config.LR

        self.tx = optax.chain(optax.clip_by_global_norm(agent_config.MAX_GRAD_NORM),
                              optax.adam(learning_rate, eps=agent_config.ADAM_EPS))

        self.float_dtype = self.network_dtype
        self.raw_action_dtype = self.action_space.dtype if self.discrete_action else self.float_dtype

    def create_train_state(self, key):
        params = self.network.init(key, jnp.zeros((1, self.obs_dim), dtype=self.network_dtype))
        train_state = PPOTrainState.create(apply_fn=self.network.apply,
                                           params=params,
                                           tx=self.tx,
                                           return_N=jnp.zeros(self.config.NUM_ENVS, dtype=self.float_dtype),
                                           reward_stats=RunningStats(mean=jnp.zeros((), dtype=self.float_dtype),
                                                                     var=jnp.ones((), dtype=self.float_dtype),
                                                                     count=jnp.asarray(1e-4, dtype=self.float_dtype)))

        return train_state, self.init_memory(self.config.NUM_ENVS)

    def init_memory(self, num_envs):
        raw_shape = (num_envs,) if self.discrete_action else (num_envs, self.action_dim)

        return utils.MemoryState(hstate=jnp.zeros((num_envs, 1)),
                                 extras={"value": jnp.zeros(num_envs, dtype=self.float_dtype),
                                         "log_prob": jnp.zeros(num_envs, dtype=self.float_dtype),
                                         "raw_action": jnp.zeros(raw_shape, dtype=self.raw_action_dtype),
                                         })

    def _env_action(self, raw_action):
        if self.discrete_action:
            return raw_action[:, None].astype(self.action_space.dtype)

        return jnp.clip(raw_action, self.action_space.low, self.action_space.high).astype(self.action_space.dtype)

    def act(self, train_state, mem_state, obs_NO, key, deterministic=False):
        pi, value_N = train_state.apply_fn(train_state.params, obs_NO)
        raw_action = pi.mode() if deterministic else pi.sample(seed=key)

        extras = {"value": value_N.astype(self.float_dtype),
                  "log_prob": pi.log_prob(raw_action).astype(self.float_dtype),
                  "raw_action": raw_action.astype(self.raw_action_dtype),
                  }

        return mem_state._replace(extras=extras), self._env_action(raw_action)

    def _next_values(self, params, traj_batch_LN):
        return self.network.apply(params, traj_batch_LN.next_obs)[1]

    def _rollout_batch(self, traj_batch_LN, advantages_LN, targets_LN):
        extras = traj_batch_LN.mem_state.extras

        return {"obs": traj_batch_LN.obs,
                "raw_action": extras["raw_action"],
                "log_prob": extras["log_prob"],
                "value": extras["value"],
                "advantage": advantages_LN,
                "target": targets_LN,
                }

    def _minibatches(self, batch_LN, key):
        batch = jax.tree.map(lambda x: x.reshape((self.batch_size,) + x.shape[2:]), batch_LN)
        permutation = jrandom.permutation(key, self.batch_size)

        return jax.tree.map(lambda x: x[permutation].reshape((self.agent_config.NUM_MINIBATCHES, self.minibatch_size)
                                                            + x.shape[1:]), batch)

    def _policy_value(self, params, minibatch):
        return self.network.apply(params, minibatch["obs"])

    def update(self, train_state, mem_state, traj_batch_LN, key):
        agent_config = self.agent_config
        extras = traj_batch_LN.mem_state.extras

        reward_LN = traj_batch_LN.reward.astype(self.float_dtype)

        if agent_config.NORMALISE_REWARDS:
            reward_LN, return_N, reward_stats = scale_rewards(reward_LN,
                                                              traj_batch_LN.done,
                                                              train_state.return_N,
                                                              train_state.reward_stats,
                                                              agent_config.GAMMA,
                                                              agent_config.REWARD_CLIP)
            train_state = train_state.replace(return_N=return_N, reward_stats=reward_stats)

        next_value_LN = self._next_values(train_state.params, traj_batch_LN)
        advantages_LN, targets_LN = calculate_gae(reward_LN,
                                                  extras["value"],
                                                  next_value_LN,
                                                  traj_batch_LN.terminated,
                                                  traj_batch_LN.done,
                                                  agent_config.GAMMA,
                                                  agent_config.GAE_LAMBDA)

        batch_LN = self._rollout_batch(traj_batch_LN, advantages_LN, targets_LN)

        def _loss_fn(params, minibatch):
            pi, value = self._policy_value(params, minibatch)
            log_prob = pi.log_prob(minibatch["raw_action"])

            value_loss = jnp.square(value - minibatch["target"])

            if agent_config.CLIP_VALUE:
                value_clipped = minibatch["value"] + jnp.clip(value - minibatch["value"],
                                                              -agent_config.CLIP_EPS,
                                                              agent_config.CLIP_EPS)
                value_loss = jnp.maximum(value_loss, jnp.square(value_clipped - minibatch["target"]))

            value_loss = 0.5 * value_loss.mean()

            advantage = minibatch["advantage"]

            if agent_config.NORMALISE_ADVANTAGES:
                advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

            log_ratio = log_prob - minibatch["log_prob"]
            ratio = jnp.exp(log_ratio)
            actor_loss = -jnp.minimum(ratio * advantage,
                                      jnp.clip(ratio, 1.0 - agent_config.CLIP_EPS, 1.0 + agent_config.CLIP_EPS) * advantage
                                      ).mean()
            entropy = pi.entropy().mean()

            total_loss = actor_loss + agent_config.VF_COEF * value_loss - agent_config.ENT_COEF * entropy
            aux = {"value_loss": value_loss,
                   "actor_loss": actor_loss,
                   "entropy": entropy,
                   "approx_kl": ((ratio - 1.0) - log_ratio).mean(),
                   "clip_frac": (jnp.abs(ratio - 1.0) > agent_config.CLIP_EPS).mean(),
                   }

            return total_loss, aux

        def _minibatch_update(train_state, minibatch):
            grads, aux = jax.grad(_loss_fn, has_aux=True)(train_state.params, minibatch)

            return train_state.apply_gradients(grads=grads), aux

        def _epoch(train_state, epoch_key):
            return jax.lax.scan(_minibatch_update, train_state, self._minibatches(batch_LN, epoch_key))

        train_state, aux = jax.lax.scan(_epoch, train_state, jrandom.split(key, agent_config.UPDATE_EPOCHS))
        info = {name: value.mean() for name, value in aux.items()}
        info["explained_variance"] = 1.0 - (targets_LN - extras["value"]).var() / (targets_LN.var() + 1e-8)

        return train_state, mem_state, info
