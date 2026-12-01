import json
import logging
from pathlib import Path
import sys
import time

from absl import app
from absl import flags
import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import wandb

from project_name.agents.known_model.run_loop import make_run
from project_name.agents.model_free.train_loop import make_train
from project_name.config import derive, get_config
from project_name.logging_utils import init_wandb, make_log_fn
from project_name.utils import import_agent, make_env


_SEED = flags.DEFINE_integer("seed", None, "Random seed")
_NUM_SEEDS = flags.DEFINE_integer("num_seeds", None, "Seeds vmapped within the one run")
_ENV_NAME = flags.DEFINE_string("env_name", None, "BifurcaGym env id, e.g. Pendulum-v0")
_CONT_STATE = flags.DEFINE_boolean("cont_state", None, "Continuous state variant")
_CONT_ACTION = flags.DEFINE_boolean("cont_action", None, "Continuous action variant")
_NORMALISED = flags.DEFINE_boolean("normalised", None, "Normalise obs and actions onto [-1, 1]")
_AGENT_TYPE = flags.DEFINE_string("agent_type", None, "Agent folder name, e.g. PPO")
_AGENT_CONFIG = flags.DEFINE_list("agent_config", [], "Agent config overrides as KEY=VALUE, e.g. LR=0.01,GAMMA=0.95")
_TOTAL_TIMESTEPS = flags.DEFINE_integer("total_timesteps", None, "Env steps across all envs")
_NUM_ENVS = flags.DEFINE_integer("num_envs", None, "Parallel envs")
_NUM_INNER_STEPS = flags.DEFINE_integer("num_inner_steps", None, "Steps per env between updates")
_EVAL_FREQ = flags.DEFINE_integer("eval_freq", None, "Updates between evaluations")
_NUM_EVAL_EPISODES = flags.DEFINE_integer("num_eval_episodes", None, "Episodes per evaluation")
_WANDB = flags.DEFINE_enum("wandb", None, ["disabled", "online", "offline"], "Weights & Biases mode")
_WANDB_GROUP = flags.DEFINE_string("wandb_group", None, "Weights & Biases group")
_RESULTS_DIR = flags.DEFINE_string("results_dir", None, "Where results are saved")
_DISABLE_JIT = flags.DEFINE_boolean("disable_jit", None, "jit or not for debugging")

_CONFIG_FLAGS = {"SEED": _SEED,
                 "NUM_SEEDS": _NUM_SEEDS,
                 "ENV_NAME": _ENV_NAME,
                 "CONT_STATE": _CONT_STATE,
                 "CONT_ACTION": _CONT_ACTION,
                 "NORMALISED": _NORMALISED,
                 "AGENT_TYPE": _AGENT_TYPE,
                 "TOTAL_TIMESTEPS": _TOTAL_TIMESTEPS,
                 "NUM_ENVS": _NUM_ENVS,
                 "NUM_INNER_STEPS": _NUM_INNER_STEPS,
                 "EVAL_FREQ": _EVAL_FREQ,
                 "NUM_EVAL_EPISODES": _NUM_EVAL_EPISODES,
                 "WANDB": _WANDB,
                 "WANDB_GROUP": _WANDB_GROUP,
                 "RESULTS_DIR": _RESULTS_DIR,
                 "DISABLE_JIT": _DISABLE_JIT,
                 }


def override_agent_config(agent_config, overrides: list[str]):
    """KEY=VALUE strings cast to the default's type, so a typo or a wrong type fails before training rather than after"""
    for override in overrides:
        key, sep, value = override.partition("=")

        if not sep or key not in agent_config:
            raise ValueError(f"Agent config override {override!r} is not KEY=VALUE for a key of {sorted(agent_config)}")

        default = agent_config[key]

        if isinstance(default, bool):
            agent_config[key] = value.lower() in ("1", "true", "yes")

        else:
            agent_config[key] = type(default)(value)

    return agent_config


def build(config, agent_overrides: list[str] = ()):
    """Fills the agent config and derived fields, returns the config and the jittable run(key, seed_idx)"""
    family, agent_class, get_agent_config = import_agent(config.AGENT_TYPE)
    config.AGENT_CONFIG = override_agent_config(get_agent_config(), agent_overrides)
    config = derive(config)

    train_env, eval_env, env_params = make_env(config)
    agent = agent_class(train_env, env_params, config, jrandom.fold_in(jrandom.key(config.SEED), 1))
    log_fn = make_log_fn(config)

    if family == "model_free":
        run = make_train(config, agent, train_env, eval_env, env_params, log_fn)

    elif family == "known_model":
        run = make_run(config, agent, eval_env, env_params, log_fn)

    else:
        raise NotImplementedError("The model based loop comes with the PETS port")

    return config, run


def save_results(config, out, timings):
    run_dir = Path(config.RESULTS_DIR) / config.ENV_NAME / config.AGENT_TYPE
    run_dir.mkdir(parents=True, exist_ok=True)
    stem = f"seed{config.SEED}_n{config.NUM_SEEDS}"

    # S is the seed axis, V the evaluations, E the eval episodes
    np.savez(run_dir / f"{stem}.npz",
             eval_returns_SVE=np.asarray(out["eval_returns"]),
             eval_lengths_SVE=np.asarray(out["eval_lengths"]),
             eval_env_steps=np.asarray(out["eval_env_steps"][0]),
             **{f"metrics/{name}": np.asarray(value) for name, value in out["metrics"].items()})
    (run_dir / f"{stem}.json").write_text(json.dumps({"config": config.to_dict(), "timings": timings}, indent=2))

    return run_dir / f"{stem}.npz"


def main(_):
    config = get_config()
    for key, flag in _CONFIG_FLAGS.items():
        if flag.value is not None:
            config[key] = flag.value

    config, run = build(config, _AGENT_CONFIG.value)
    logging.info(f"JAX device: {jax.extend.backend.get_backend().platform}")
    init_wandb(config)

    seed_keys = jrandom.split(jrandom.key(config.SEED), config.NUM_SEEDS)
    seed_idxs = jnp.arange(config.NUM_SEEDS)

    with jax.disable_jit(disable=config.DISABLE_JIT):
        start = time.perf_counter()
        vmapped = jax.jit(jax.vmap(run))
        if not config.DISABLE_JIT:
            vmapped = vmapped.lower(seed_keys, seed_idxs).compile()
        compiled = time.perf_counter()
        out = jax.block_until_ready(vmapped(seed_keys, seed_idxs))
        finished = time.perf_counter()

    timings = {"compile_seconds": compiled - start, "run_seconds": finished - compiled}
    path = save_results(config, out, timings)
    logging.info(f"Saved {path}, compile {timings['compile_seconds']:.1f}s, run {timings['run_seconds']:.1f}s")
    wandb.finish()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    app.run(main)
