import copy
import importlib
import json
import logging
from pathlib import Path
import sys

from absl import app
from absl import flags
import jax
import jax.random as jrandom
import numpy as np
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

from project_name import utils
from project_name.main import build
from project_name.main import config_from_flags


_N_TRIALS = flags.DEFINE_integer("n_trials", 20, "Trials this worker runs, workers on the same study add up")
_TUNING_SEEDS = flags.DEFINE_list("tuning_seeds", ["42", "38", "68"], "Seeds each trial is trained on")
_STUDY_NAME = flags.DEFINE_string("study_name", None, "Defaults to <ENV>_<AGENT>")
_STORAGE = flags.DEFINE_string("storage", None, "Journal file, defaults to <RESULTS_DIR>/tuning/<ENV>/<AGENT>/")
_SAMPLER_SEED = flags.DEFINE_integer("sampler_seed", None, "TPE sampler seed, give each worker a different one")


def get_search_space(agent_type: str):
    family = utils.import_agent(agent_type)[0]
    config_module = importlib.import_module(f"project_name.agents.{family}.{agent_type}.{agent_type}Config")
    search_space = getattr(config_module, f"get_{agent_type}_search_space", None)

    if search_space is None:
        raise ValueError(f"{agent_type} has no get_{agent_type}_search_space in {agent_type}Config.py to tune")

    return search_space


def fixed_keys(fixed_overrides: list[str]) -> set[str]:
    return {override.partition("=")[0] for override in fixed_overrides}


def make_objective(base_config, fixed_overrides: list[str], search_space, tuning_seeds: list[int]):
    def objective(trial: optuna.Trial) -> float:
        # --agent_config values stay fixed: a key given there is never taken from the trial
        searched = {key: value for key, value in search_space(trial).items() if key not in fixed_keys(fixed_overrides)}
        overrides = list(fixed_overrides) + [f"{key}={value}" for key, value in searched.items()]
        config, run = build(copy.deepcopy(base_config), overrides)
        jitted = jax.jit(run)

        scores = []
        for seed in tuning_seeds:
            out = jax.block_until_ready(jitted(jrandom.key(seed)))
            scores.append(float(np.mean(out["eval_returns"][-1])))

        trial.set_user_attr("seed_scores", scores)

        if not np.all(np.isfinite(scores)):
            return float("nan")

        return float(np.mean(scores))

    return objective


def save_best(study: optuna.Study, path: Path, config, fixed_overrides: list[str], tuning_seeds: list[int]):
    best = study.best_trial
    path.write_text(json.dumps({"best_value": best.value,
                                "best_params": {key: value for key, value in best.params.items()
                                                if key not in fixed_keys(fixed_overrides)},
                                "best_seed_scores": best.user_attrs.get("seed_scores"),
                                "fixed_overrides": list(fixed_overrides),
                                "tuning_seeds": tuning_seeds,
                                "num_complete_trials": len(study.get_trials(states=[optuna.trial.TrialState.COMPLETE])),
                                "config": config.to_dict(),
                                }, indent=2))


def tune(config, fixed_overrides, n_trials: int, tuning_seeds: list[int], study_name=None, storage_path=None,
         sampler_seed=None) -> optuna.Study:
    config.WANDB = "disabled"
    study_dir = Path(config.RESULTS_DIR) / "tuning" / config.ENV_NAME / config.AGENT_TYPE
    study_dir.mkdir(parents=True, exist_ok=True)
    study_name = study_name or f"{config.ENV_NAME}_{config.AGENT_TYPE}"
    storage_path = Path(storage_path) if storage_path else study_dir / f"{study_name}.journal"

    study = optuna.create_study(study_name=study_name,
                                storage=JournalStorage(JournalFileBackend(str(storage_path))),
                                direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=sampler_seed),
                                load_if_exists=True)

    objective = make_objective(config, fixed_overrides, get_search_space(config.AGENT_TYPE), tuning_seeds)
    study.optimize(objective, n_trials=n_trials)

    best_path = study_dir / f"{study_name}_best.json"
    save_best(study, best_path, config, fixed_overrides, tuning_seeds)
    logging.info(f"Best {study.best_value:.4g} with {study.best_params}, saved {best_path}")

    return study


def main(_):
    config, fixed_overrides = config_from_flags()
    tune(config,
         fixed_overrides,
         _N_TRIALS.value,
         [int(seed) for seed in _TUNING_SEEDS.value],
         study_name=_STUDY_NAME.value,
         storage_path=_STORAGE.value,
         sampler_seed=_SAMPLER_SEED.value)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    app.run(main)
