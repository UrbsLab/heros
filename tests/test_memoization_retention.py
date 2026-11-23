"""Bounded summary retention must not change learning or the live rule index."""
import copy
import random

import numpy as np
import pytest

from skheros.heros import HEROS
from skheros.methods.rule_population import RULE_POP
from skheros.methods.time_tracking import TIME_TRACK
from .test_memoization import _class_environment, _make_mixed_dataset, _rule


def test_lru_evicts_a_summary_without_removing_its_live_rule():
    h = _class_environment()
    h.timer = TIME_TRACK()
    pop = RULE_POP(eval_cache_size=2)
    first, second = _rule(h, values=[1]), _rule(h, values=[0])
    for rule in [first, second]:
        rule.complete_rule_evaluation_class(h, random.Random(9), 1)
        pop.add_rule_to_pop(rule, h)
        pop._put_eval_cache(rule, h)
    # A hit makes the first entry more recent than the second.
    pop.evaluate_offspring_rule(_rule(h), 1, h, random.Random(9))
    third = _rule(h, indexes=[], values=[])
    third.complete_rule_evaluation_class(h, random.Random(9), 1)
    pop._put_eval_cache(third, h)
    assert list(pop.eval_cache) == [first.standardized_eval_key(), third.standardized_eval_key()]
    assert second.standardized_dedup_key() in pop.live_index
    assert pop.live_index[second.standardized_dedup_key()][0] is second
    assert pop.eval_cache_evictions == 1
    # The evicted condition must be recomputed, not restored from a stale record.
    previous_hits, previous_misses = pop.cache_hit_count, pop.cache_miss_count
    pop.evaluate_offspring_rule(_rule(h, values=[0]), 1, h, random.Random(9))
    assert pop.cache_hit_count == previous_hits
    assert pop.cache_miss_count == previous_misses + 1
    assert len(pop.eval_cache) == 2


def test_zero_retention_keeps_duplicate_index_enabled():
    h = _class_environment()
    pop = RULE_POP(eval_cache_size=0)
    rule = _rule(h)
    rule.complete_rule_evaluation_class(h, random.Random(9), 1)
    pop._put_eval_cache(rule, h)
    pop.add_rule_to_pop(rule, h)
    assert not pop.eval_cache
    assert pop.eval_cache_evictions == 0
    assert pop.live_index[rule.standardized_dedup_key()] == [rule]


@pytest.mark.parametrize('size', [-1, 1.5, True, '1024'])
def test_invalid_retention_limits_are_rejected(size):
    with pytest.raises(Exception, match='memoize_cache_size'):
        HEROS(memoize_cache_size=size)


def state(h):
    models = [{k: copy.deepcopy(v) for k, v in vars(m).items() if k != 'rule_set'}
              for m in h.model_population.pop_set]
    return ([copy.deepcopy(vars(r)) for r in h.rule_population.pop_set],
            models, copy.deepcopy(vars(h.rule_pareto)) if getattr(h, 'rule_pareto', None) is not None else None)


@pytest.fixture(scope='module')
def reference():
    X, y, categorical = _make_mixed_dataset(17)
    model = HEROS(iterations=300, pop_size=60, model_iterations=5,
                  model_pop_size=25, random_state=17).fit(X, y, cat_feat_indexes=categorical)
    return model, random.getstate(), np.random.get_state()


@pytest.mark.parametrize('size', [0, 1, 8, 1024, None])
def test_eviction_preserves_complete_learning_state_rng_and_predictions(size, reference):
    uncached, py_state, np_state = reference
    X, y, categorical = _make_mixed_dataset(17)
    cached = HEROS(iterations=300, pop_size=60, model_iterations=5,
                   model_pop_size=25, random_state=17, memoize=True,
                   memoize_cache_size=size).fit(X, y, cat_feat_indexes=categorical)
    assert random.getstate() == py_state
    actual_np = np.random.get_state()
    assert actual_np[0] == np_state[0] and actual_np[2:] == np_state[2:]
    np.testing.assert_array_equal(actual_np[1], np_state[1])
    assert state(cached) == state(uncached)
    if size is not None:
        assert len(cached.rule_population.eval_cache) <= size
    if size == 1:
        assert cached.rule_population.eval_cache_evictions > 0
    random.seed(801)
    left = uncached.predict_proba(X, whole_rule_pop=True)
    random.seed(801)
    right = cached.predict_proba(X, whole_rule_pop=True)
    np.testing.assert_array_equal(left, right)


def test_archived_population_switching_rebuilds_live_object_references():
    h = _class_environment()
    pop = RULE_POP(eval_cache_size=2)
    for value in [1, 0]:
        pop.add_rule_to_pop(_rule(h, values=[value]), h)
    pop.archive_rule_pop(0)
    pop.remove_macro_rule(1)
    pop.change_rule_pop(0)
    expected = {r.standardized_dedup_key(): [id(r)] for r in pop.pop_set}
    actual = {k: [id(r) for r in bucket] for k, bucket in pop.live_index.items()}
    assert actual == expected
    pop.restore_rule_pop()
    assert len(pop.pop_set) == 1
    expected = {r.standardized_dedup_key(): [id(r)] for r in pop.pop_set}
    actual = {k: [id(r) for r in bucket] for k, bucket in pop.live_index.items()}
    assert actual == expected


def test_empty_archive_preserves_enabled_index_when_restoring_rules():
    h = _class_environment()
    pop = RULE_POP()
    pop.rebuild_live_index()
    pop.archive_rule_pop(0)
    pop.add_rule_to_pop(_rule(h), h)
    pop.change_rule_pop(0)
    assert pop.pop_set == [] and pop.live_index == {}
    pop.restore_rule_pop()
    restored = pop.pop_set[0]
    assert pop.live_index[restored.standardized_dedup_key()][0] is restored


def test_archive_switching_does_not_enable_an_off_population_index():
    h = _class_environment()
    h.memoize = False
    pop = RULE_POP()
    pop.add_rule_to_pop(_rule(h), h)
    pop.archive_rule_pop(0)
    pop.change_rule_pop(0)
    pop.restore_rule_pop()
    assert pop.live_index == {}
    assert not pop.live_index_enabled


def test_saved_run_parameters_record_memoization_settings(tmp_path):
    h = HEROS(memoize=True, memoize_cache_size=1024, memoize_training_matches=True)
    output = tmp_path / 'parameters.txt'
    h.save_run_params(output)
    saved = output.read_text().splitlines()
    assert 'memoize: True' in saved
    assert 'memoize_cache_size: 1024' in saved
    assert 'memoize_training_matches: True' in saved
