from typing import Callable

import chex
import jax
import jax.numpy as jnp
import jax.random as jrandom

from project_name.evaluation import rollout


def make_run(config, agent, eval_env, env_params, log_fn: Callable | None = None):
    """
    Set agent.trains to False for controllers with no learning
    """
    num_evals = config.NUM_EVALS if agent.trains else 0

    # SHAC/APG fits step NUM_ENVS for NUM_INNER_STEPS decisions each, counted in base env steps
    steps_per_block = config.EVAL_FREQ * config.NUM_ENVS * config.NUM_INNER_STEPS * config.ACTION_REPEAT

    def run(key: chex.PRNGKey):
        init_key, fit_key, eval_key = jrandom.split(key, 3)
        train_state, _ = agent.create_train_state(init_key)

        def _evaluate(train_state, block_idx):
            returns_E, lengths_E = rollout(agent,
                                           train_state,
                                           eval_env,
                                           env_params,
                                           jrandom.fold_in(eval_key, block_idx),
                                           config.NUM_EVAL_EPISODES,
                                           config.DETERMINISTIC_EVAL)

            if log_fn is not None:
                jax.debug.callback(log_fn, {"env_step": block_idx * steps_per_block,
                                            "eval/return_mean": returns_E.mean(),
                                            "eval/return_std": returns_E.std(),
                                            "eval/length_mean": lengths_E.mean(),
                                            })

            return returns_E, lengths_E

        def _block(train_state, block_idx):
            fit_keys = jrandom.split(jrandom.fold_in(fit_key, block_idx), config.EVAL_FREQ)
            train_state, fit_info = jax.lax.scan(agent.fit, train_state, fit_keys)
            returns_E, lengths_E = _evaluate(train_state, block_idx + 1)

            return train_state, (fit_info, returns_E, lengths_E)

        init_returns_E, init_lengths_E = _evaluate(train_state, 0)
        train_state, (fit_info, returns_VE, lengths_VE) = jax.lax.scan(_block, train_state, jnp.arange(num_evals))

        return {"train_state": train_state,
                "eval_returns": jnp.concatenate([init_returns_E[None], returns_VE]),
                "eval_lengths": jnp.concatenate([init_lengths_E[None], lengths_VE]),
                "eval_env_steps": jnp.arange(num_evals + 1) * steps_per_block,
                "metrics": jax.tree.map(lambda x: x.reshape(-1), fit_info),
                }

    return run
