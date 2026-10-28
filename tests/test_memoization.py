"""Memoization invariants, independent of optional expert-knowledge packages."""
import copy
import random
from types import SimpleNamespace

import numpy as np
import pytest

from skheros.heros import HEROS
from skheros.methods.rule import RULE
from skheros.methods.rule_pareto_fitness import RULE_PARETO
from skheros.methods.rule_population import RULE_POP


def _make_mixed_dataset(seed=0):
    rng = np.random.RandomState(seed)
    X = np.hstack([rng.randint(0, 2, size=(200, 4)).astype(float),
                   rng.uniform(0, 1, size=(200, 2))])
    y = ((X[:, 4] > .5) & (X[:, 0] == 1)).astype(int)
    return X, y, [0, 1, 2, 3]


def test_memoize_correctness():
    X, y, categorical = _make_mixed_dataset(17)
    models = [HEROS(iterations=1500, pop_size=80, model_iterations=20,
                    model_pop_size=40, random_state=55, memoize=enabled,
                    verbose=False).fit(X, y, cat_feat_indexes=categorical)
              for enabled in [False, True]]
    assert np.array_equal(models[0].predict(X, whole_rule_pop=True),
                          models[1].predict(X, whole_rule_pop=True))


def _class_environment():
    ys = [0]*11 + [1]*18 + [2]*3 + [0]*21 + [1]*46 + [2]*29
    env = SimpleNamespace(classes=[0, 1, 2], class_weights={0:.75, 1:.5, 2:.75},
                          train_data=[[[1]]*32 + [[0]]*96, ys],
                          num_instances=128, feat_types=[1])
    return SimpleNamespace(outcome_type='class', env=env, fitness_function='pareto',
                           nu=1, rule_pareto=RULE_PARETO(), memoize=True,
                           feedback_strength=0, phase2_operator=None, feedback_alpha=0)


def _rule(h, indexes=None, values=None, action=0):
    r = RULE(h)
    r.condition_indexes = [0] if indexes is None else indexes
    r.condition_values = [1] if values is None else values
    r.action = action
    return r


@pytest.mark.parametrize('birth_class', [0, 1, 2])
def test_cached_class_preserves_front_fitness_and_rng(birth_class):
    h = _class_environment()
    original = _rule(h)
    original.complete_rule_evaluation_class(h, random.Random(0), 1)
    pop = RULE_POP()
    pop._put_eval_cache(original, h)
    fresh_h = copy.deepcopy(h)
    cached, fresh = _rule(h), _rule(fresh_h)
    cache_rng, fresh_rng = random.Random(9), random.Random(9)
    changed_cached = cached.restore_memoized_evaluation(pop.eval_cache[original.standardized_eval_key()],
                                             h, cache_rng, birth_class)
    changed_fresh = fresh.complete_rule_evaluation_class(fresh_h, fresh_rng, birth_class)
    assert changed_cached == changed_fresh
    assert vars(h.rule_pareto) == vars(fresh_h.rule_pareto)
    for field in ['action', 'accuracy', 'useful_accuracy', 'useful_coverage', 'fitness']:
        assert getattr(cached, field) == getattr(fresh, field)
    assert cache_rng.getstate() == fresh_rng.getstate()
    cached.instance_outcome_count[0] = 999
    assert pop.eval_cache[original.standardized_eval_key()]['instance_outcome_count'][0] == 11


def test_keys_preserve_bounds_order_and_action_identity():
    h = _class_environment()
    first = _rule(h, [1, 0], [[0., 5.], 1], 0)
    reordered = _rule(h, [0, 1], [1, [0., 5.]], 0)
    other_action = _rule(h, [0, 1], [1, [0., 5.]], 1)
    different_bounds = _rule(h, [0, 1], [1, [0., 5.000000001]], 0)
    assert first.standardized_dedup_key() == reordered.standardized_dedup_key()
    assert first.standardized_eval_key() == other_action.standardized_eval_key()
    assert first.standardized_dedup_key() != other_action.standardized_dedup_key()
    assert first.standardized_eval_key() != different_bounds.standardized_eval_key()


def test_single_winner_replays_random_choice():
    h = _class_environment()
    h.env.train_data[1] = [0]*10 + [1]*19 + [2]*3 + [0]*22 + [1]*45 + [2]*29
    original = _rule(h)
    original.complete_rule_evaluation_class(h, random.Random(0), 0)
    pop = RULE_POP()
    pop._put_eval_cache(original, h)
    fresh_h = copy.deepcopy(h)
    left_rng, right_rng = random.Random(19), random.Random(19)
    restored, fresh = _rule(h), _rule(fresh_h)
    restored.restore_memoized_evaluation(pop.eval_cache[original.standardized_eval_key()], h, left_rng, 0)
    fresh.complete_rule_evaluation_class(fresh_h, right_rng, 0)
    assert restored.action == fresh.action == 1
    assert left_rng.getstate() == right_rng.getstate()


@pytest.mark.parametrize('deleted', [0, 1])
def test_live_index_preserves_first_duplicate_and_deletion(deleted):
    h = _class_environment()
    pop = RULE_POP()
    first, second = _rule(h), _rule(h)
    pop.add_rule_to_pop(first, h)
    pop.add_rule_to_pop(second, h)
    key = first.standardized_dedup_key()
    assert pop.live_index[key][0] is first
    pop.rebuild_live_index()
    assert pop.live_index[key][0] is first
    pop.remove_macro_rule(deleted)
    assert pop.live_index[key][0] is pop.pop_set[0]
    pop.remove_macro_rule(0)
    assert key not in pop.live_index


@pytest.mark.parametrize('fitness,nu', [('accuracy', 1), ('pareto', 1), ('pareto', 2)])
def test_quantitative_hit_preserves_metrics_without_probability_scan(fitness, nu):
    env = SimpleNamespace(num_instances=4, outcome_ranked=[0., 1., 2., 3.],
                          train_data=[[[0.], [1.], [2.], [3.]], [0., 1., 2., 3.]],
                          feat_types=[0])
    h = SimpleNamespace(outcome_type='quant', env=env, fitness_function=fitness,
                        nu=nu, rule_pareto=RULE_PARETO(), memoize=True,
                        feedback_strength=0, phase2_operator=None, feedback_alpha=0)
    original = _rule(h, [0], [[0., 2.]], [1., 2.])
    original.complete_rule_evaluation_quant(h)
    pop = RULE_POP()
    pop._put_eval_cache(original, h)
    restored = _rule(h, [0], [[0., 2.]], [1., 2.])
    def forbidden_scan(_):
        pytest.fail('cache hit rescanned the outcome distribution')
    restored.set_outcome_range_probability = forbidden_scan
    restored.restore_memoized_evaluation(pop.eval_cache[original.standardized_eval_key()], h)
    for field in ['match_cover', 'correct_cover', 'prediction', 'mean_absolute_error',
                  'outcome_range_prob', 'accuracy', 'useful_accuracy', 'useful_coverage', 'fitness']:
        assert getattr(restored, field) == getattr(original, field)
    different_action = _rule(h, [0], [[0., 2.]], [0., 1.])
    assert different_action.standardized_eval_key() != original.standardized_eval_key()


@pytest.mark.parametrize('seed', [7, 17])
@pytest.mark.parametrize('classes', [2, 3])
def test_same_seed_population_state_and_predictions(seed, classes):
    X, binary, categorical = _make_mixed_dataset(seed)
    y = binary if classes == 2 else np.where(binary, 2, X[:, 1].astype(int))
    def fit(enabled):
        return HEROS(iterations=500, pop_size=60, model_iterations=10,
                     model_pop_size=25, random_state=seed, memoize=enabled,
                     verbose=False).fit(X, y, cat_feat_indexes=categorical)
    uncached, cached = fit(False), fit(True)
    def state(h):
        return [(r.standardized_dedup_key(), r.ID, r.birth_iteration, r.numerosity,
                 r.accuracy, r.useful_accuracy, r.useful_coverage, r.fitness,
                 r.ave_match_set_size) for r in h.rule_population.pop_set]
    assert state(uncached) == state(cached)
    assert vars(uncached.rule_pareto) == vars(cached.rule_pareto)
    assert cached.rule_population.cache_hit_count > 0
    for h in [uncached, cached]:
        assert len(h.rule_population.live_index) <= len(h.rule_population.pop_set)
    random.seed(seed)
    left = uncached.predict_proba(X, whole_rule_pop=True)
    random.seed(seed)
    right = cached.predict_proba(X, whole_rule_pop=True)
    np.testing.assert_array_equal(left, right)
