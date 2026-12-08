import json

import optuna
import pytest

from project_name.agents.model_free.PPO.PPOConfig import get_PPO_config
from project_name.agents.model_free.PPO.PPOConfig import get_PPO_search_space
from project_name.config import get_config
from project_name import tune as tune_module
from project_name.tune import get_search_space
from project_name.tune import tune


def test_ppo_search_space_only_sets_existing_keys_and_tunes_gamma():
    params = get_PPO_search_space(optuna.trial.FixedTrial({"ACTION_REPEAT": 1, "GAMMA": 0.99, "LR": 1e-3,
                                                           "MAX_GRAD_NORM": 0.5,
                                                           "GAE_LAMBDA": 0.95, "UPDATE_EPOCHS": 4,
                                                           "NUM_MINIBATCHES": 8, "CLIP_EPS": 0.2, "VF_COEF": 0.5,
                                                           "ENT_COEF": 0.01, "HIDDEN_SIZE": 64, "ACTIVATION": "tanh"}))

    assert set(params) <= set(get_PPO_config())
    assert "GAMMA" in params, "gamma is tuned since the gamma study did not support protocol c"


def test_fixed_overrides_are_never_replaced_by_the_trial(tmp_path, monkeypatch):
    used = []
    real_build = tune_module.build

    def recording_build(config, overrides):
        used.append(list(overrides))
        return real_build(config, overrides)

    monkeypatch.setattr(tune_module, "build", recording_build)
    config = get_config()
    config.update({"AGENT_TYPE": "PPO", "ENV_NAME": "CartPole-v0", "CONT_ACTION": False, "NUM_ENVS": 4,
                   "NUM_INNER_STEPS": 32, "TOTAL_TIMESTEPS": 256, "EVAL_FREQ": 2, "NUM_EVAL_EPISODES": 2,
                   "RESULTS_DIR": str(tmp_path)})

    tune(config, ["GAMMA=0.95"], n_trials=1, tuning_seeds=[1000], sampler_seed=0)

    gammas = [override for override in used[0] if override.startswith("GAMMA=")]
    assert gammas == ["GAMMA=0.95"]
    best = json.loads((tmp_path / "tuning" / "CartPole-v0" / "PPO" / "CartPole-v0_PPO_best.json").read_text())
    assert "GAMMA" not in best["best_params"]


def test_agent_without_search_space_cannot_be_tuned():
    with pytest.raises(ValueError, match="no get_RANDOM_search_space"):
        get_search_space("RANDOM")


def test_tune_runs_trials_shares_the_journal_and_saves_the_best(tmp_path):
    config = get_config()
    config.update({"AGENT_TYPE": "PPO", "ENV_NAME": "CartPole-v0", "CONT_ACTION": False, "NUM_ENVS": 4,
                   "NUM_INNER_STEPS": 32, "TOTAL_TIMESTEPS": 512, "EVAL_FREQ": 2, "NUM_EVAL_EPISODES": 2,
                   "RESULTS_DIR": str(tmp_path)})

    study = tune(config, ["GAMMA=0.95"], n_trials=2, tuning_seeds=[1000, 1001], sampler_seed=0)
    # a second worker on the same journal continues the study rather than starting again
    study = tune(config, ["GAMMA=0.95"], n_trials=1, tuning_seeds=[1000, 1001], sampler_seed=1)

    assert len(study.trials) == 3
    best = json.loads((tmp_path / "tuning" / "CartPole-v0" / "PPO" / "CartPole-v0_PPO_best.json").read_text())
    assert best["num_complete_trials"] == 3
    assert len(best["best_seed_scores"]) == 2
    assert best["fixed_overrides"] == ["GAMMA=0.95"]
    assert set(best["best_params"]) == set(get_PPO_search_space(optuna.trial.FixedTrial({"GAMMA": 0.99,
                                                                                         **best["best_params"]}))) - {"GAMMA"}
