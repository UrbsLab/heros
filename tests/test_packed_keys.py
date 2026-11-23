"""Packed-key identity, fallback and population integration checks."""
from decimal import Decimal
import math
import random
import struct

import numpy as np
import pytest

from skheros.heros import HEROS
from skheros.methods.rule_population import RULE_POP
from skheros.methods.time_tracking import TIME_TRACK
from .test_memoization import _class_environment, _make_mixed_dataset, _rule


def test_condition_key_starts_with_count_and_keeps_sorted_feature_value_pairs():
    h = _class_environment()
    candidate = _rule(h, indexes=[3, 1], values=[1000, .5])
    expected = (struct.pack('>I', 2)
                + struct.pack('>I', 1) + b'cf' + struct.pack('>d', .5)
                + struct.pack('>I', 3) + b'ci' + struct.pack('>I', 2)
                + (1000).to_bytes(2, 'big', signed=True))
    assert candidate.standardized_eval_key() == expected


@pytest.mark.parametrize('left,right', [(0., -0.), (1, 1.), (True, np.int64(1)),
                                      (np.float32(.5), .5), (2**80, 2**80)])
def test_equal_numeric_categories_share_packed_keys(left, right):
    h = _class_environment()
    a, b = _rule(h, values=[left]), _rule(h, values=[right])
    assert isinstance(a.standardized_eval_key(), bytes)
    assert a.standardized_eval_key() == b.standardized_eval_key()
    assert a.standardized_dedup_key() == b.standardized_dedup_key()


@pytest.mark.parametrize('left,right', [(2**53, 2**53+1), ('1', 1), (b'1', '1'),
                                      ('a\x00b', 'a'), (None, 0)])
def test_distinct_scalar_values_keep_separate_keys(left, right):
    h = _class_environment()
    assert _rule(h, values=[left]).standardized_eval_key() != _rule(h, values=[right]).standardized_eval_key()


def test_bounds_preserve_precision_infinity_and_signed_zero():
    h = _class_environment()
    first = _rule(h, values=[[-0., math.inf]])
    equal = _rule(h, values=[[0., math.inf]])
    close = _rule(h, values=[[np.nextafter(0., 1.), math.inf]])
    assert first.standardized_eval_key() == equal.standardized_eval_key()
    assert first.standardized_eval_key() != close.standardized_eval_key()
    assert _rule(h, values=[[-math.inf, 0.]]).standardized_eval_key() != first.standardized_eval_key()


def test_builtin_hash_collision_does_not_merge_packed_evaluations():
    h = _class_environment()
    first = _rule(h, values=[[-1., 0.]])
    second = _rule(h, values=[[-2., 0.]])
    assert hash(first._condition_parts()) == hash(second._condition_parts())
    entries = {first.standardized_eval_key(): 'first', second.standardized_eval_key(): 'second'}
    assert len(entries) == 2


@pytest.mark.parametrize('value', [float('nan'), [float('nan'), 1.], Decimal('1'),
                                 '1', b'1', None])
def test_unsupported_values_disable_reuse_without_storing_an_ambiguous_key(value):
    h = _class_environment()
    pop = RULE_POP()
    candidate = _rule(h, values=[value])
    assert not isinstance(candidate.standardized_eval_key(), bytes)
    pop._put_eval_cache(candidate, h)
    assert pop.memoization_fallback
    assert pop.eval_cache == {}
    pop.add_rule_to_pop(candidate, h)
    pop.rebuild_live_index()
    assert pop.live_index == {}


def test_fallback_recomputes_even_when_a_supported_key_was_previously_cached():
    h = _class_environment()
    h.timer = TIME_TRACK()
    pop = RULE_POP()
    original = _rule(h)
    original.complete_rule_evaluation_class(h, random.Random(0), 1)
    pop._put_eval_cache(original, h)
    pop._put_eval_cache(_rule(h, values=[Decimal('1')]), h)
    fresh = _rule(h)
    def forbidden_restore(*args):
        pytest.fail('fallback restored a cached evaluation')
    fresh.restore_memoized_evaluation = forbidden_restore
    pop.evaluate_offspring_rule(fresh, 1, h, random.Random(0))
    assert fresh.instance_outcome_count == original.instance_outcome_count
    assert pop.cache_hit_count == 0


@pytest.mark.parametrize('initialization', [None, 'dt', 'dt_bstrap'])
def test_packed_keys_match_full_learning_and_initialization(initialization):
    X, y, categorical = _make_mixed_dataset(7)
    def fit():
        return HEROS(iterations=200, pop_size=60, model_iterations=5, model_pop_size=25,
                     random_state=7, memoize=True, rule_pop_init=initialization,
                     verbose=False).fit(X, y, cat_feat_indexes=categorical)
    packed = fit()
    def tuple_action(self, parts):
        action = ('q', float(self.action[0]), float(self.action[1])) if isinstance(self.action, list) else ('c', self.action)
        return (parts, action)
    # Disable memoization for the reference. Both routes still run the complete learner.
    reference = HEROS(iterations=200, pop_size=60, model_iterations=5, model_pop_size=25,
                      random_state=7, memoize=False, rule_pop_init=initialization,
                      verbose=False).fit(X, y, cat_feat_indexes=categorical)
    def state(h):
        return [(tuple_action(r, r._condition_parts()), r.ID, r.birth_iteration,
                 r.numerosity, r.accuracy, r.useful_accuracy, r.useful_coverage, r.fitness)
                for r in h.rule_population.pop_set]
    assert state(packed) == state(reference)
    assert vars(packed.rule_pareto) == vars(reference.rule_pareto)
    assert all(isinstance(k, bytes) for k in packed.rule_population.eval_cache)
    assert all(isinstance(k, bytes) for k in packed.rule_population.live_index)
    assert not packed.rule_population.memoization_fallback
    for model in [packed, reference]:
        random.seed(7)
        model._test_probabilities = model.predict_proba(X, whole_rule_pop=True)
    np.testing.assert_array_equal(packed._test_probabilities, reference._test_probabilities)


def test_string_class_labels_still_use_numeric_packed_keys():
    X, y, categorical = _make_mixed_dataset(7)
    labels = np.where(y == 1, 'positive', 'negative')
    model = HEROS(iterations=200, pop_size=60, model_iterations=5, model_pop_size=25,
                  random_state=7, memoize=True, verbose=False).fit(
                      X, labels, cat_feat_indexes=categorical)
    assert set(model.y_encoding.values()) == {'positive', 'negative'}
    assert model.rule_population.cache_hit_count > 0
    assert not model.rule_population.memoization_fallback
