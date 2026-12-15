import bifurcagym
import jax
import jax.numpy as jnp
import jax.random as jrandom
from ml_collections import config_dict
import numpy as np
import pytest

from project_name import evaluation
from project_name.agents.model_free.RANDOM.RANDOM import RANDOMAgent
from project_name.agents.model_free.train_loop import make_train
from project_name.config import derive, get_config
from project_name.main import build, override_agent_config, save_results
from project_name.utils import import_agent


TINY = {"NUM_ENVS": 2, "NUM_INNER_STEPS": 8, "TOTAL_TIMESTEPS": 64, "EVAL_FREQ": 2, "NUM_EVAL_EPISODES": 2}


def tiny_config(**changes):
    config = get_config()
    config.update({**TINY, **changes})

    return config


def run_once(config, seed: int = 0):
    config, run = build(config)

    return config, jax.block_until_ready(jax.jit(run)(jrandom.key(seed)))


# # # Config and agent lookup
########################################################################################################################
def test_agent_config_overrides_are_cast_and_checked():
    agent_config = config_dict.ConfigDict({"LR": 1e-3, "UPDATE_EPOCHS": 4, "ANNEAL_LR": True})
    override_agent_config(agent_config, ["LR=0.01", "UPDATE_EPOCHS=8", "ANNEAL_LR=false"])

    assert (agent_config.LR, agent_config.UPDATE_EPOCHS, agent_config.ANNEAL_LR) == (0.01, 8, False)
    with pytest.raises(ValueError, match="not KEY=VALUE"):
        override_agent_config(agent_config, ["NOT_A_KEY=1"])


def test_derive_uses_whole_eval_blocks():
    config = derive(tiny_config(NUM_ENVS=2, NUM_INNER_STEPS=10, TOTAL_TIMESTEPS=1000, EVAL_FREQ=20))

    assert (config.EVAL_FREQ, config.NUM_EVALS, config.NUM_UPDATES) == (20, 2, 40)


def test_import_agent_finds_each_family():
    assert import_agent("RANDOM")[0] == "model_free"
    assert import_agent("ZERO")[0] == "known_model"
    with pytest.raises(ValueError, match="found in 0 families"):
        import_agent("NOT_AN_AGENT")


def test_network_dtype_is_set_per_algorithm():
    assert import_agent("PPO")[2]().NETWORK_DTYPE == "float32"
    assert import_agent("SHAC")[2]().NETWORK_DTYPE == "float64"  # differentiates through the env
    assert "NETWORK_DTYPE" not in import_agent("RANDOM")[2]()


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_network_params_use_network_dtype(dtype):
    config, _ = build(tiny_config(AGENT_TYPE="PPO"), [f"NETWORK_DTYPE={dtype}", "NUM_MINIBATCHES=4"])
    env, env_params = bifurcagym.make(config.ENV_NAME, cont_state=True, cont_action=True, normalised=True,
                                      autoreset=True, metrics=True)
    train_state, _ = import_agent("PPO")[1](env, env_params, config).create_train_state(jrandom.key(0))

    assert {leaf.dtype for leaf in jax.tree.leaves(train_state.params)} == {jnp.dtype(dtype)}


def test_network_dtype_overrides_save_to_their_own_folder(tmp_path):
    out = {"eval_returns": np.zeros((2, 2)), "eval_lengths": np.zeros((2, 2)), "eval_env_steps": np.arange(2),
           "metrics": {}}
    config = tiny_config(RESULTS_DIR=str(tmp_path))
    paths = [save_results(config, out, {}, overrides) for overrides in ([], ["NETWORK_DTYPE=float64"])]

    assert paths[0].parent.name == "default"
    assert paths[1].parent.name == "NETWORK_DTYPE=float64"


def test_action_variants_save_to_their_own_folder(tmp_path):
    out = {"eval_returns": np.zeros((2, 2)), "eval_lengths": np.zeros((2, 2)), "eval_env_steps": np.arange(2),
           "metrics": {}}
    paths = [save_results(tiny_config(RESULTS_DIR=str(tmp_path), CONT_ACTION=cont_action), out, {})
             for cont_action in (True, False)]

    assert [path.parents[2].name for path in paths] == ["CSCA", "CSDA"]


# # # Loops
########################################################################################################################
def test_random_agent_model_free_loop_on_pendulum():
    config, out = run_once(tiny_config(AGENT_TYPE="RANDOM"))
    num_evals = config.NUM_EVALS + 1

    assert out["eval_returns"].shape == (num_evals, config.NUM_EVAL_EPISODES)
    assert np.all(np.isfinite(out["eval_returns"]))
    assert np.all(out["eval_lengths"] == 1000), "Pendulum never terminates, so every episode runs to the time limit"
    assert out["metrics"]["update"].shape == (config.NUM_UPDATES,)
    np.testing.assert_array_equal(out["eval_env_steps"], np.arange(num_evals) * config.EVAL_FREQ * 16)

    _, other_seed = run_once(tiny_config(AGENT_TYPE="RANDOM"), seed=1)
    _, same_seed = run_once(tiny_config(AGENT_TYPE="RANDOM"), seed=0)
    assert not np.array_equal(out["eval_returns"], other_seed["eval_returns"]), "seeds gave identical runs"
    np.testing.assert_array_equal(out["eval_returns"], same_seed["eval_returns"])


def test_action_repeat_counts_base_env_steps():
    """
    ACTION_REPEAT=2: each update is 2 envs x 8 decisions x 2 base steps, so TOTAL_TIMESTEPS=64 is two updates and step
    counts are base steps, while episode lengths count decisions (Pendulum's 1000 base steps are 500)
    """
    config, run = build(tiny_config(AGENT_TYPE="PPO"), ["ACTION_REPEAT=2"])
    out = jax.block_until_ready(jax.jit(run)(jrandom.key(0)))

    assert (config.ACTION_REPEAT, config.NUM_UPDATES, config.NUM_EVALS) == (2, 2, 1)
    np.testing.assert_array_equal(out["metrics"]["env_step"], [32, 64])
    np.testing.assert_array_equal(out["eval_env_steps"], [0, 64])
    assert np.all(out["eval_lengths"] == 500)


def test_zero_controller_known_model_loop_on_pendulum():
    config, out = run_once(tiny_config(AGENT_TYPE="ZERO"))

    assert out["eval_returns"].shape == (1, config.NUM_EVAL_EPISODES), "no fit, one evaluation"
    assert np.all(np.isfinite(out["eval_returns"]))


class _CheckingAgent(RANDOMAgent):
    """Random actions, reports in update whether the trajectory it was given is consistent"""

    def update(self, train_state, mem_state, traj, key):
        not_done = ~traj.done[:-1]
        # off a done, the real next obs is the obs the next step starts from
        next_obs_matches = jnp.where(not_done[..., None], traj.next_obs[:-1] == traj.obs[1:], True).all()
        info = {"next_obs_matches": next_obs_matches,
                "done_is_term_or_trunc": (traj.done == (traj.terminated | traj.truncated)).all(),
                "never_both": ~(traj.terminated & traj.truncated).any(),
                "num_terminated": traj.terminated.sum(),
                }

        return train_state, mem_state, info


def test_transitions_split_termination_and_keep_real_next_obs():
    config = derive(tiny_config(ENV_NAME="CartPole-v0", CONT_ACTION=False, TOTAL_TIMESTEPS=2048, NUM_INNER_STEPS=64))
    train_env, params = bifurcagym.make("CartPole-v0", cont_state=True, cont_action=False, autoreset=True, metrics=True)
    eval_env, _ = bifurcagym.make("CartPole-v0", cont_state=True, cont_action=False)
    agent = _CheckingAgent(train_env, params, config)
    out = jax.jit(make_train(config, agent, train_env, eval_env, params))(jrandom.key(1))
    metrics = out["metrics"]

    assert bool(metrics["agent/next_obs_matches"].all())
    assert bool(metrics["agent/done_is_term_or_trunc"].all())
    assert bool(metrics["agent/never_both"].all())
    assert int(metrics["agent/num_terminated"].sum()) > 0, "random CartPole should fall over"


# # # Evaluation
########################################################################################################################
def test_iqm_is_the_mean_of_the_middle_half():
    assert evaluation.iqm(np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 100.0])) == pytest.approx(3.5)


def test_bootstrap_ci_contains_the_point_estimate():
    scores = np.random.default_rng(0).normal(size=(10, 5))
    point, (low, high) = evaluation.stratified_bootstrap_ci(scores, num_resamples=500)

    assert low <= point <= high
    assert point == pytest.approx(evaluation.iqm(scores))


def test_normalise_maps_anchors_to_zero_and_one():
    np.testing.assert_allclose(evaluation.normalise(np.array([-10.0, 5.0]), lower=-10.0, upper=5.0), [0.0, 1.0])
    with pytest.raises(ValueError):
        evaluation.normalise(np.array([1.0]), lower=2.0, upper=2.0)
