from typing import Callable

import chex
import jax
import jax.numpy as jnp
import jax.random as jrandom

from project_name.evaluation import rollout
from project_name.utils import Transition


def _episode_means(finished_LN: chex.Array, values_LN: chex.Array) -> chex.Array:
    num_finished = finished_LN.sum()
    total = jnp.where(finished_LN, values_LN, 0).sum()

    return jnp.where(num_finished > 0, total / jnp.maximum(num_finished, 1), jnp.nan)


def make_train(config, agent, env, eval_env, env_params, log_fn: Callable | None = None):
    num_envs = config.NUM_ENVS
    num_inner_steps = config.NUM_INNER_STEPS
    base_steps_per_update = num_envs * num_inner_steps * config.ACTION_REPEAT  # reported steps are base env steps

    def train(key: chex.PRNGKey):
        key, init_key, reset_key, eval_key = jrandom.split(key, 4)
        train_state, mem_state = agent.create_train_state(init_key)
        obs_NO, env_state_N = jax.vmap(env.reset, in_axes=(None, 0))(env_params, jrandom.split(reset_key, num_envs))
        runner_state = (train_state, mem_state, env_state_N, obs_NO, jnp.zeros(num_envs, dtype=bool), key)

        def _env_step(runner_state, unused):
            train_state, mem_state, env_state_N, obs_NO, done_N, key = runner_state
            key, act_key, step_key = jrandom.split(key, 3)

            mem_state, action_NA = agent.act(train_state, mem_state, obs_NO, act_key)
            nobs_NO, _, nenv_state_N, reward_N, ndone_N, info = jax.vmap(env.step, in_axes=(0, 0, None, 0))(
                action_NA, env_state_N, env_params, jrandom.split(step_key, num_envs))

            transition = Transition(obs=obs_NO,
                                    action=action_NA,
                                    reward=reward_N,
                                    done=ndone_N,
                                    terminated=info["terminated"],
                                    truncated=info["truncated"],
                                    next_obs=info["real_next_obs"],
                                    delta_obs=info["real_delta_obs"],
                                    mem_state=mem_state,
                                    )
            episode_info = {"finished": info["returned_episode"],
                            "return": info["returned_episode_returns"],
                            "length": info["returned_episode_lengths"],
                            }
            mem_state = agent.reset_memory(mem_state, ndone_N)

            return (train_state, mem_state, nenv_state_N, nobs_NO, ndone_N, key), (transition, episode_info)

        def _reset(runner_state):
            train_state, mem_state, _, _, _, key = runner_state

            key, reset_key = jrandom.split(key)
            obs_NO, env_state_N = jax.vmap(env.reset, in_axes=(None, 0))(env_params, jrandom.split(reset_key, num_envs))
            done_N = jnp.ones(num_envs, dtype=bool)

            return train_state, agent.reset_memory(mem_state, done_N), env_state_N, obs_NO, done_N, key

        def _update(runner_state, update_idx):
            if agent.resets_every_update:
                runner_state = _reset(runner_state)

            runner_state, (traj_batch_LN, episode_info_LN) = jax.lax.scan(_env_step, runner_state, None,
                                                                          num_inner_steps)
            train_state, mem_state, env_state_N, last_obs_NO, last_done_N, key = runner_state
            key, update_key = jrandom.split(key)

            train_state, mem_state, agent_info = agent.update(train_state, mem_state, traj_batch_LN, update_key)

            metrics = {"update": update_idx,
                       "env_step": (update_idx + 1) * base_steps_per_update,
                       "train/episodes_finished": episode_info_LN["finished"].sum(),
                       "train/episode_return": _episode_means(episode_info_LN["finished"], episode_info_LN["return"]),
                       "train/episode_length": _episode_means(episode_info_LN["finished"], episode_info_LN["length"]),
                       "train/mean_reward": traj_batch_LN.reward.mean(),
                       **{f"agent/{name}": value for name, value in agent_info.items()},
                       }

            if log_fn is not None:
                jax.debug.callback(log_fn, metrics)

            return (train_state, mem_state, env_state_N, last_obs_NO, last_done_N, key), metrics

        def _evaluate(train_state, block_idx):
            returns_E, lengths_E = rollout(agent,
                                           train_state,
                                           eval_env,
                                           env_params,
                                           jrandom.fold_in(eval_key, block_idx),
                                           config.NUM_EVAL_EPISODES,
                                           config.DETERMINISTIC_EVAL)

            if log_fn is not None:
                jax.debug.callback(log_fn, {"env_step": block_idx * config.EVAL_FREQ * base_steps_per_update,
                                            "eval/return_mean": returns_E.mean(),
                                            "eval/return_std": returns_E.std(),
                                            "eval/length_mean": lengths_E.mean(),
                                            })

            return returns_E, lengths_E

        def _block(runner_state, block_idx):
            update_idxs = block_idx * config.EVAL_FREQ + jnp.arange(config.EVAL_FREQ)
            runner_state, metrics = jax.lax.scan(_update, runner_state, update_idxs)
            returns_E, lengths_E = _evaluate(runner_state[0], block_idx + 1)

            return runner_state, (metrics, returns_E, lengths_E)

        init_returns_E, init_lengths_E = _evaluate(train_state, 0)
        runner_state, (metrics, returns_VE, lengths_VE) = jax.lax.scan(_block, runner_state,
                                                                       jnp.arange(config.NUM_EVALS))

        return {"train_state": runner_state[0],
                "eval_returns": jnp.concatenate([init_returns_E[None], returns_VE]),
                "eval_lengths": jnp.concatenate([init_lengths_E[None], lengths_VE]),
                "eval_env_steps": jnp.arange(config.NUM_EVALS + 1) * config.EVAL_FREQ * base_steps_per_update,
                "metrics": jax.tree.map(lambda x: x.reshape(-1), metrics),  # one entry per update
                }

    return train
