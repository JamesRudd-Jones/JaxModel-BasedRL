import ast
import json
import logging
from pathlib import Path
import sys
import time

from absl import app
from absl import flags
import jax
import jax.random as jrandom
import numpy as np
import wandb
import bifurcagym

from project_name.agents.known_model.run_loop import make_run
from project_name.agents.model_free.train_loop import make_train
from project_name.config import derive, get_config
from project_name import planners
from project_name import utils


_SEED = flags.DEFINE_integer("seed", None, "Random seed")
_ENV_NAME = flags.DEFINE_string("env_name", None, "BifurcaGym env id, e.g. Pendulum-v0")
_ENV_KWARGS = flags.DEFINE_list("env_kwargs", [], "BifurcaGym env kwargs as KEY=VALUE, e.g. random_start=True")
_CONT_STATE = flags.DEFINE_boolean("cont_state", None, "Continuous state variant")
_CONT_ACTION = flags.DEFINE_boolean("cont_action", None, "Continuous action variant")
_NORMALISED = flags.DEFINE_boolean("normalised", None, "Normalise obs and actions onto [-1, 1]")
_NETWORK_DTYPE = flags.DEFINE_enum("network_dtype", None, ["float32", "float64"], "Precision of the agent's networks")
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
                 "ENV_NAME": _ENV_NAME,
                 "CONT_STATE": _CONT_STATE,
                 "CONT_ACTION": _CONT_ACTION,
                 "NORMALISED": _NORMALISED,
                 "NETWORK_DTYPE": _NETWORK_DTYPE,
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


def config_from_flags():
    """
    The config.py defaults with any set flags written in, and the --agent_config overrides, used by tune.py too
    """
    config = get_config()

    for key, flag in _CONFIG_FLAGS.items():
        if flag.value is not None:
            config[key] = flag.value

    config.ENV_KWARGS = parse_env_kwargs(_ENV_KWARGS.value)

    return config, _AGENT_CONFIG.value


def parse_env_kwargs(pairs: list[str]) -> dict:
    env_kwargs = {}

    for pair in pairs:
        key, sep, value = pair.partition("=")

        if not sep:
            raise ValueError(f"Env kwarg {pair!r} is not KEY=VALUE")

        try:
            env_kwargs[key] = ast.literal_eval(value)

        except (ValueError, SyntaxError):
            env_kwargs[key] = value

    return env_kwargs


def override_agent_config(agent_config, overrides: list[str]):
    # PLANNER=mppi brings that planner's defaults (e.g. MPPI's one white noise iteration), other overrides go on top
    planner = next((value for key, _, value in (o.partition("=") for o in overrides) if key == "PLANNER"), None)
    if planner is not None and "PLANNER" in agent_config:
        agent_config.update(planners.get_planner_config(planner))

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
    family, agent_class, get_agent_config = utils.import_agent(config.AGENT_TYPE)
    config.AGENT_CONFIG = override_agent_config(get_agent_config(), agent_overrides)
    config = derive(config)

    def make(autoreset: bool, metrics: bool):
        return bifurcagym.make(config.ENV_NAME,
                               cont_state=config.CONT_STATE,
                               cont_action=config.CONT_ACTION,
                               normalised=config.NORMALISED,
                               autoreset=autoreset,
                               metrics=metrics,
                               **config.ENV_KWARGS.to_dict())

    train_env, env_params = make(autoreset=True, metrics=True)
    eval_env, _ = make(autoreset=False, metrics=False)

    agent = agent_class(train_env, env_params, config)

    def make_log_fn(config):
        def log_fn(metrics):
            metrics = {name: np.asarray(value).item() for name, value in metrics.items()}

            if wandb.run is not None:
                wandb.log(metrics)

            is_eval = "eval/return_mean" in metrics
            if is_eval or metrics.get("update", 0) % config.LOG_FREQ == 0:
                shown = " ".join(f"{name}={value:.4g}" for name, value in metrics.items() if name not in ("update", "env_step"))
                logging.info(f"step {metrics['env_step']} {shown}")

        return log_fn

    log_fn = make_log_fn(config)

    if family in ("model_free", "model_based"):
        run = make_train(config, agent, train_env, eval_env, env_params, log_fn)

    else:
        run = make_run(config, agent, eval_env, env_params, log_fn)

    return config, run


def save_results(config, out, timings, agent_overrides=()):
    env_kwargs = [f"{key}={value}" for key, value in sorted(config.ENV_KWARGS.items())]
    # a non default network dtype gets its own folder, so the two arms of a dtype study do not overwrite each other
    network_dtype = [f"network_dtype={config.NETWORK_DTYPE}"] if config.NETWORK_DTYPE != "float32" else []
    overrides_dir = "_".join(env_kwargs + network_dtype + sorted(agent_overrides)) or "default"
    run_dir = Path(config.RESULTS_DIR) / config.ENV_NAME / config.AGENT_TYPE / overrides_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    stem = f"seed{config.SEED}"

    np.savez(run_dir / f"{stem}.npz",
             eval_returns_VE=np.asarray(out["eval_returns"]),
             eval_lengths_VE=np.asarray(out["eval_lengths"]),
             eval_env_steps=np.asarray(out["eval_env_steps"]),
             **{f"metrics/{name}": np.asarray(value) for name, value in out["metrics"].items()})
    (run_dir / f"{stem}.json").write_text(json.dumps({"config": config.to_dict(), "timings": timings}, indent=2))

    return run_dir / f"{stem}.npz"


def main(_):
    config, agent_overrides = config_from_flags()
    config, run = build(config, agent_overrides)
    logging.info(f"JAX device: {jax.extend.backend.get_backend().platform}")

    wandb.init(project=config.WANDB_PROJECT,
               entity=config.WANDB_ENTITY,
               group=config.WANDB_GROUP,
               config=config.to_dict(),
               mode=config.WANDB,
               )
    wandb.define_metric("env_step")
    wandb.define_metric("*", step_metric="env_step")

    key = jrandom.key(config.SEED)

    with jax.disable_jit(disable=config.DISABLE_JIT):
        start = time.perf_counter()
        jitted = jax.jit(run)

        if not config.DISABLE_JIT:
            jitted = jitted.lower(key).compile()

        compiled = time.perf_counter()
        out = jax.block_until_ready(jitted(key))
        finished = time.perf_counter()

    timings = {"compile_seconds": compiled - start, "run_seconds": finished - compiled}  # wall clock for benchmarking
    path = save_results(config, out, timings, agent_overrides)
    logging.info(f"Saved {path}, compile {timings['compile_seconds']:.1f}s, run {timings['run_seconds']:.1f}s")
    wandb.finish()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    app.run(main)
