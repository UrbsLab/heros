"""Training-match reuse must preserve votes, random draws and full learning."""
import copy
import pickle
import random
from decimal import Decimal
from types import SimpleNamespace

import numpy as np
import pytest

from skheros.heros import HEROS
from skheros.methods.model import MODEL
from skheros.methods.rule import RULE
from skheros.methods.rule_population import RULE_POP
from .test_memoization import _class_environment, _make_mixed_dataset, _rule
from .test_memoization_retention import state


def test_training_masks_reuse_conditions_across_actions_and_preserve_tie_rng(monkeypatch):
    h = _class_environment()
    h.memoize_training_matches = False
    h.rule_population = RULE_POP()
    rules = [_rule(h, values=[1], action=0), _rule(h, values=[1], action=2),
             _rule(h, values=[0], action=1)]
    for index, rule in enumerate(rules):
        rule.assign_ID(index)
    baseline, cached = MODEL(), MODEL()
    baseline.rule_set, cached.rule_set = rules, rules
    calls = SimpleNamespace(count=0)
    original = RULE.match
    def counted(rule, row, heros):
        calls.count += 1
        return original(rule, row, heros)
    monkeypatch.setattr(RULE, 'match', counted)
    random.seed(13)
    baseline.evaluate_model_class(h)
    expected_rng = random.getstate()
    assert calls.count == 3 * h.env.num_instances
    calls.count = 0
    h.memoize_training_matches = True
    random.seed(13)
    cached.evaluate_model_class(h)
    assert calls.count == 2 * h.env.num_instances
    assert (cached.accuracy, cached.coverage, cached.objectives) == (
        baseline.accuracy, baseline.coverage, baseline.objectives)
    assert random.getstate() == expected_rng
    pop = h.rule_population
    assert pop.training_match_build_count == 2
    assert pop.training_match_checks_avoided == h.env.num_instances
    assert all(not mask.flags.writeable for mask in pop.training_match_cache.values())
    calls.count = 0
    random.seed(13)
    cached.evaluate_model_class(h)
    assert calls.count == 0
    assert random.getstate() == expected_rng


def test_training_masks_preserve_missing_values_bounds_and_condition_changes():
    h = _class_environment()
    h.memoize_training_matches = True
    h.env = SimpleNamespace(feat_types=[0], num_instances=4, classes=[0, 1],
                            train_data=[[[0.], [None], [1.], [2.]], [0, 0, 1, 1]])
    pop = RULE_POP()
    rule = _rule(h, values=[[0., 1.]])
    first = pop.get_training_matches([rule], h, np)[0]
    np.testing.assert_array_equal(first, [True, False, True, False])
    rule.condition_values = [[-1., 2.]]
    second = pop.get_training_matches([rule], h, np)[0]
    np.testing.assert_array_equal(second, [True, False, True, True])
    assert len(pop.training_match_cache) == 2
    assert not np.shares_memory(first, second)


def test_unsupported_model_condition_disables_reuse_before_partial_mask_build():
    h = _class_environment()
    h.memoize_training_matches = True
    pop = RULE_POP()
    assert pop.get_training_matches([_rule(h), _rule(h, values=[Decimal('1')])], h, np) is None
    assert pop.memoization_fallback
    assert pop.training_match_build_count == 0
    assert pop.training_match_checks_avoided == 0
    assert pop.get_training_matches([_rule(h)], h, np) is None


@pytest.mark.parametrize('value', [0, None, 'True'])
def test_training_match_flag_requires_boolean(value):
    with pytest.raises(Exception, match='memoize_training_matches'):
        HEROS(memoize_training_matches=value)


@pytest.fixture(scope='module')
def uncached_reference():
    X, y, categorical = _make_mixed_dataset(29)
    h = HEROS(iterations=400, pop_size=60, model_iterations=10,
              model_pop_size=25, random_state=29).fit(X, y, cat_feat_indexes=categorical)
    return h, random.getstate(), np.random.get_state()


@pytest.mark.parametrize('limit', [None, 1, 1024])
def test_training_match_reuse_and_retention_preserve_learning_and_serialization(limit, uncached_reference):
    reference, expected_rng, expected_np = uncached_reference
    X, y, categorical = _make_mixed_dataset(29)
    h = HEROS(iterations=400, pop_size=60, model_iterations=10,
              model_pop_size=25, random_state=29, memoize=True,
              memoize_cache_size=limit, memoize_training_matches=True).fit(
                  X, y, cat_feat_indexes=categorical)
    assert state(h) == state(reference)
    assert random.getstate() == expected_rng
    actual_np = np.random.get_state()
    assert actual_np[0] == expected_np[0] and actual_np[2:] == expected_np[2:]
    np.testing.assert_array_equal(actual_np[1], expected_np[1])
    pop = h.rule_population
    assert pop.training_match_build_count > 0
    assert pop.training_match_checks_avoided > pop.training_match_checks_computed
    assert pop.training_match_peak_bytes >= pop.training_match_bytes > 0
    # Model scoring does not attach training masks to persistent model objects.
    assert all(not any('training_match' in key for key in vars(m)) for m in h.model_population.pop_set)
    restored = pickle.loads(pickle.dumps(h))
    assert state(restored) == state(h)
    for model in [reference, h, restored]:
        random.seed(801)
        prediction = model.predict_proba(X, whole_rule_pop=False)
        if model is reference:
            expected = prediction
        else:
            np.testing.assert_array_equal(prediction, expected)
    old_cache = h.rule_population.training_match_cache
    h.fit(X, 1-y, cat_feat_indexes=categorical)
    assert h.rule_population.training_match_cache is not old_cache
    fresh = HEROS(iterations=400, pop_size=60, model_iterations=10,
                  model_pop_size=25, random_state=29, memoize=True,
                  memoize_cache_size=limit, memoize_training_matches=True).fit(
                      X, 1-y, cat_feat_indexes=categorical)
    assert state(h) == state(fresh)


@pytest.mark.parametrize('initialization', [None, 'dt', 'dt_bstrap', 'load'])
def test_training_matches_with_initialization_and_archived_predictions(initialization):
    X, y, categorical = _make_mixed_dataset(43)
    parameters = dict(iterations=200, pop_size=60, model_iterations=5,
                      model_pop_size=25, random_state=43, rule_pop_init=initialization,
                      stored_rule_iterations='100,200')
    population = None
    if initialization == 'load':
        import io
        import pandas as pd
        seed_model = HEROS(iterations=100, pop_size=60, model_iterations=5,
                           model_pop_size=25, random_state=43).fit(X, y, cat_feat_indexes=categorical)
        population = pd.read_csv(io.StringIO(seed_model.get_pop().to_csv(index=False)))
    baseline = HEROS(**parameters).fit(X, y, cat_feat_indexes=categorical, pop_df=population)
    expected_rng = random.getstate()
    cached = HEROS(**parameters, memoize=True, memoize_cache_size=64,
                   memoize_training_matches=True).fit(X, y, cat_feat_indexes=categorical, pop_df=population)
    assert state(cached) == state(baseline)
    assert random.getstate() == expected_rng
    for model in [baseline, cached]:
        random.seed(801)
        actual = model.predict_proba(X, whole_rule_pop=True, rule_pop_iter=100)
        if model is baseline:
            expected = actual
        else:
            np.testing.assert_array_equal(actual, expected)
    pop = cached.rule_population
    expected_index = {}
    for rule in pop.pop_set:
        expected_index.setdefault(rule.standardized_dedup_key(), []).append(id(rule))
    assert {key: [id(rule) for rule in bucket] for key, bucket in pop.live_index.items()} == expected_index


def test_master_memoization_switch_disables_training_match_storage():
    X, y, categorical = _make_mixed_dataset(29)
    h = HEROS(iterations=100, pop_size=60, model_iterations=5, model_pop_size=25,
              random_state=29, memoize=False, memoize_cache_size=1,
              memoize_training_matches=True).fit(X, y, cat_feat_indexes=categorical)
    assert h.rule_population.training_match_cache == {}
    assert h.rule_population.training_match_build_count == 0
    assert h.rule_population.eval_cache == {}
    assert h.rule_population.live_index == {}


@pytest.mark.parametrize('workflow', ['missing', 'multiclass', 'expert_weights',
                                      'fractional_categories', 'random_models', 'no_compaction',
                                      'accuracy_fitness', 'accuracy_power'])
def test_training_match_reuse_preserves_classification_workflows(workflow):
    X, y, categorical = _make_mixed_dataset(67)
    arguments = dict(cat_feat_indexes=categorical)
    parameters = dict(iterations=300, pop_size=60, model_iterations=10,
                      model_pop_size=25, random_state=67)
    if workflow == 'missing':
        X[::13, 1] = np.nan
        X[::19, 5] = np.nan
    elif workflow == 'multiclass':
        y = np.where(y, 2, X[:, 1].astype(int))
    elif workflow == 'expert_weights':
        arguments['ek'] = [1., 2., 3., 4., 5., 6.]
    elif workflow == 'fractional_categories':
        X[:, 1] *= 1.5
    elif workflow == 'random_models':
        parameters['model_pop_init'] = 'random'
    elif workflow == 'no_compaction':
        parameters['compaction'] = None
    elif workflow == 'accuracy_fitness':
        parameters['fitness_function'] = 'accuracy'
    elif workflow == 'accuracy_power':
        parameters['nu'] = 5
    baseline = HEROS(**parameters).fit(X, y, **arguments)
    expected_rng, expected_np = random.getstate(), np.random.get_state()
    cached = HEROS(**parameters, memoize=True, memoize_cache_size=64,
                   memoize_training_matches=True).fit(X, y, **arguments)
    assert state(cached) == state(baseline)
    assert [[vars(r) for r in m.rule_set] for m in cached.model_population.pop_set] == [
        [vars(r) for r in m.rule_set] for m in baseline.model_population.pop_set]
    assert random.getstate() == expected_rng
    actual_np = np.random.get_state()
    assert actual_np[0] == expected_np[0] and actual_np[2:] == expected_np[2:]
    np.testing.assert_array_equal(actual_np[1], expected_np[1])
    assert not cached.rule_population.memoization_fallback
    assert cached.rule_population.training_match_build_count > 0
    for model in [baseline, cached]:
        random.seed(801)
        actual = model.predict_proba(X, whole_rule_pop=True)
        if model is baseline:
            expected = actual
        else:
            np.testing.assert_array_equal(actual, expected)
